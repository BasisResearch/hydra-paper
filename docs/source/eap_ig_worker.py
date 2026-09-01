"""EAP-IG worker for ``nie_witnesses_overview.ipynb``, one config per subprocess.

This copy carries its own helpers. ``experiments/rafal/nie/eap_ig_worker.py``
is the same worker sharing them with the benchmark sweep.

Attributes the IOI logit difference to each attention head from ``--ig-steps``
forward-backward passes, whatever the pool size. Each head's score is its
clean-to-alternative activation delta dotted with the metric gradient, averaged
over points on a path from the clean run to the alternative one.

``--path`` names what moves along the integration path, since the integrand is
the same either way. ``prompt`` interpolates the token embeddings and leaves the
heads alone, which is Hanna et al.'s EAP-IG. ``patch`` holds the prompt clean
and moves each head toward its alternative value, so the path runs from the
clean run to the all-heads-patched run. That is the intervention NIE is defined
by, which is why only this arm's scores sum to the effect they attribute. Both
start at the clean point, so ``--ig-steps 1`` is plain attribution patching
either way.

Writes a 144-vector in the NIE sign convention to --out (clean minus patched),
prints timings + peak RSS as JSON. One
forward pass past the timed region measures the all-heads-patched logit
difference, which the notebook checks the patch arm's scores sum to.
"""

import argparse
import json
import resource
import sys
import time
from collections.abc import Callable

import torch
from loguru import logger

logger.remove()

from transformers import GPT2LMHeadModel, GPT2TokenizerFast  # type: ignore[attr-defined]

from hydra.datasets.ioi_dataset import make_ioi_dataset
from hydra.utils.device import default_device

MODEL_NAME = "gpt2"
LAYER_HEADS = 12


def peak_rss_gb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KB on Linux
    return raw / 1e9 if sys.platform == "darwin" else raw * 1024 / 1e9


def make_prompts(k_prompts: int):
    tokenizer = GPT2TokenizerFast.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    star, prime = make_ioi_dataset(N=k_prompts, seed=0, tokenizer=tokenizer)
    return tokenizer, star, prime


def logit_diff(target_logits: torch.Tensor) -> torch.Tensor:
    return target_logits[..., 0] - target_logits[..., 1]


def head_scores(products: torch.Tensor) -> torch.Tensor:
    """Sum one layer's ``(pairs, pos, d_model)`` product into a score per head.

    ``c_proj`` reads the concatenated head outputs, so head ``h`` owns columns
    ``h * d_head : (h + 1) * d_head``.
    """
    pairs, pos, _ = products.shape
    return products.view(pairs, pos, LAYER_HEADS, -1).sum(dim=(0, 1, 3))


def run_eap_ig(
    pool_size: int, k_prompts: int, n_pairs: int, ig_steps: int, path: str, device: torch.device
) -> tuple[torch.Tensor, dict[str, float]]:
    tokenizer, star, prime = make_prompts(k_prompts)
    ids_clean, ids_alt = star.toks[:n_pairs].to(device), prime.toks[:n_pairs].to(device)
    io_ids = torch.tensor(star.correct_tokenIDs[:n_pairs], device=device).unsqueeze(1)
    s_ids = torch.tensor(star.incorrect_tokenIDs[:n_pairs], device=device).unsqueeze(1)

    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME, attn_implementation="eager")
    model.eval()
    model.requires_grad_(False)  # activation gradients are all this needs; weight grads would dominate memory
    model.to(device)
    c_projs = [model.transformer.h[layer].attn.c_proj for layer in range(LAYER_HEADS)]

    def total_logit_diff(logits_last: torch.Tensor) -> torch.Tensor:
        target_logits = torch.cat([logits_last.gather(1, io_ids), logits_last.gather(1, s_ids)], dim=-1)
        return logit_diff(target_logits).sum()

    def run(make_hook: Callable[[int], Callable], **inputs):
        handles = [c_proj.register_forward_pre_hook(make_hook(layer)) for layer, c_proj in enumerate(c_projs)]
        try:
            return model(**inputs)
        finally:
            for handle in handles:
                handle.remove()

    caught: dict[int, torch.Tensor] = {}

    def catch(layer: int):
        def hook(module, args):
            caught[layer] = args[0].detach()

        return hook

    start = time.perf_counter()
    with torch.no_grad():
        out_clean = run(catch, input_ids=ids_clean)
        clean_acts = [caught[layer].clone() for layer in range(LAYER_HEADS)]
        run(catch, input_ids=ids_alt)
        deltas = [caught[layer] - clean_acts[layer] for layer in range(LAYER_HEADS)]
        clean_ld = total_logit_diff(out_clean.logits[:, -1]) / n_pairs
        emb_clean = model.transformer.wte(ids_clean)
        emb_delta = model.transformer.wte(ids_alt) - emb_clean
    harvest_s = time.perf_counter() - start

    grads = [torch.zeros_like(delta) for delta in deltas]

    def shift(alpha: float):
        def make_hook(layer: int):
            def hook(module, args):
                return (args[0] + alpha * deltas[layer],)

            return hook

        return make_hook

    def shift_and_catch_grad(alpha: float):
        def make_hook(layer: int):
            def accumulate(grad):
                grads[layer] += grad  # returning a value here would replace the gradient with the running sum

            def hook(module, args):
                x = args[0] + alpha * deltas[layer] if alpha else args[0]
                x.register_hook(accumulate)
                return (x,)

            return hook

        return make_hook

    start = time.perf_counter()
    # Both paths enter through inputs_embeds so that every activation requires
    # grad; detaching one to make it a leaf would cut the layers below it out of
    # the backward pass.
    for step in range(ig_steps):  # alpha runs 0, 1/m, ..., (m-1)/m, so ig_steps=1 is attribution patching
        alpha = step / ig_steps
        on_prompt = path == "prompt"
        embeds = (emb_clean + alpha * emb_delta) if on_prompt else emb_clean.clone()
        out = run(shift_and_catch_grad(0.0 if on_prompt else alpha), inputs_embeds=embeds.requires_grad_(True))
        total_logit_diff(out.logits[:, -1]).backward()
    patch_s = time.perf_counter() - start

    # The endpoint of the patch path. Integrated gradients is exact along
    # the path it integrates, so the patch arm's scores must sum to
    # patched minus clean; that is the check on both the estimator and the
    # gradient plumbing.
    with torch.no_grad():
        out_patched = run(shift(1.0), input_ids=ids_clean)
        patched_ld = total_logit_diff(out_patched.logits[:, -1]) / n_pairs

    scale = ig_steps * n_pairs
    grid = torch.cat([head_scores(deltas[layer] * grads[layer] / scale) for layer in range(LAYER_HEADS)])
    # The dot product estimates patched minus clean; NIE runs the other way.
    return -grid[:pool_size], {
        "harvest_s": harvest_s,
        "patch_s": patch_s,
        "clean_logit_diff": float(clean_ld),
        "all_patched_logit_diff": float(patched_ld),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pool-size", type=int, default=144)
    p.add_argument("--k-prompts", type=int, default=100)
    p.add_argument("--n-pairs", type=int, default=0, help="prompt pairs to attribute over; 0 means all of them")
    p.add_argument("--ig-steps", type=int, default=5, help="1 is attribution patching")
    p.add_argument("--path", choices=["prompt", "patch"], default="prompt")
    p.add_argument("--device", default=None, help="cpu/cuda; default is cuda when the machine has one")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    device = torch.device(args.device) if args.device else default_device()
    n_pairs = args.k_prompts if args.n_pairs == 0 else args.n_pairs
    grid, timings = run_eap_ig(args.pool_size, args.k_prompts, n_pairs, args.ig_steps, args.path, device)

    torch.save(grid.cpu(), args.out)
    print(
        json.dumps(
            {
                "framework": "eap-ig",
                "source_notebook": "docs/source/nie_witnesses_overview.ipynb",
                "device": str(device),
                "pool_size": args.pool_size,
                "ig_steps": args.ig_steps,
                "path": args.path,
                "batch_size": n_pairs,
                "forward_passes": 2 + args.ig_steps,
                "backward_passes": args.ig_steps,
                "harvest_s": timings["harvest_s"],
                "patch_s": timings["patch_s"],
                "time_s": timings["harvest_s"] + timings["patch_s"],
                "clean_logit_diff": timings["clean_logit_diff"],
                "all_patched_logit_diff": timings["all_patched_logit_diff"],
                "peak_rss_gb": peak_rss_gb(),
                "n_covered": int((~grid.isnan()).sum().item()),
                "out": args.out,
            }
        )
    )


if __name__ == "__main__":
    main()
