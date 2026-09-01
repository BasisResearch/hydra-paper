"""A weight-free PCI over ToyLM for the hydra.estimands tests. Two distinct
target tokens, so a logit-diff metric has something to difference."""

import pytest
import torch

from hydra.models.toy import ToyLM, ToyTokenizer
from hydra.pci import PCI

NAMES = ["alice", "bob", "carol", "dave", "erin", "frank"]
C_PROJ = "transformer.blocks.0.attn.c_proj"
HEADS = [f"{C_PROJ}:in:head0", f"{C_PROJ}:in:head1"]


def _toy_prompt_pairs(n: int) -> tuple[list[str], list[str]]:
    """Fixed-length paired toy sentences, so nothing needs padding."""
    i_s, i_n = [], []
    for i in range(n):
        a, b, c = NAMES[i % len(NAMES)], NAMES[(i + 1) % len(NAMES)], NAMES[(i + 2) % len(NAMES)]
        i_s.append(f"{a} gave the ball to {b}")
        i_n.append(f"{a} gave the ball to {c}")
    return i_s, i_n


def build_toy_pci(
    *, n_pairs: int = 6, candidates: list[str] = HEADS, candidate_k: int = 1, witness_k: int = 2, **kwargs
) -> PCI:
    """ToyLM's weights come off the ambient RNG, so this seeds it and puts it
    back: a test that picks its own seed for pyro downstream still gets the
    same model here. ``kwargs`` reaches PCI directly, for ``seed`` and
    ``witnesses``.

    When ``witnesses=[]`` is passed, witness sampling is disabled and
    ``witness_k`` is ignored (PCI requires ``witness_k=None`` in that case)."""
    rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    torch.manual_seed(0)  # seeds every device, hence the cuda state above
    try:
        i_s, i_n = _toy_prompt_pairs(n_pairs)
        tokenizer = ToyTokenizer(i_s + i_n)
        witnesses = kwargs.get("witnesses", None)
        witness_args: dict = (
            {}
            if isinstance(witnesses, list) and len(witnesses) == 0
            else {"witness_k": witness_k, "witness_mode": "drop"}
        )
        return PCI(
            ToyLM(vocab_size=tokenizer.vocab_size),
            tokenizer,
            i_s=i_s,
            i_n=i_n,
            candidates=list(candidates),
            target_tokens=[["ball", "gave"]] * n_pairs,
            candidate_k=candidate_k,
            logits_site="lm_head:out:posEND",
            **witness_args,
            **kwargs,
        )
    finally:
        torch.set_rng_state(rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state(cuda_rng_state)


@pytest.fixture(scope="module")
def toy_pci() -> PCI:
    return build_toy_pci(seed=0)
