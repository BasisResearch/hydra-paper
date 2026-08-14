"""Small GPT-2-shaped toy models for demonstrating head-level interventions.

Rich enough to exercise the head-splitting path (fused qkv + contiguous layouts,
the ``:in``/``:out`` trap, MLP gating, downstream propagation) yet tiny enough to
run on CPU in seconds — no downloaded weights.  Importing this module registers
:class:`ToyAttention` in the head-geometry registry (:mod:`hydra.utils.heads`).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from hydra.utils.heads import ArchSpec, ProjRole, register_arch, register_base_site, register_rank_agnostic

__all__ = ["ToyAttention", "ToyMLP", "ToyGPTBlock", "ToyGPT", "ToyTokenizer", "ToyLM"]


class ToyAttention(nn.Module):
    """Minimal multi-head attention exposing head geometry for the registry.

    ``c_attn`` fuses q/k/v (head-separable on ``:out``, ``qkv`` layout); the
    input to ``c_proj`` is the concatenated per-head context (head-separable on
    ``:in``, contiguous).  ``c_proj``'s *output* mixes heads and is deliberately
    not head-separable — the ``:in``/``:out`` trap the registry must respect.

    Written **rank-agnostically** (negative-dim reshapes/transposes only) so it
    survives a ChiRho counterfactual world dim prepended mid-stack — the same
    treatment real GPT-2/Llama attention needs but does not have out of the box.
    """

    def __init__(self, embed_dim: int = 32, num_heads: int = 4) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.c_attn = nn.Linear(embed_dim, 3 * embed_dim)
        self.c_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = x.shape[-1]
        q, k, v = self.c_attn(x).split(e, dim=-1)

        def to_heads(u: torch.Tensor) -> torch.Tensor:
            # (..., T, E) -> (..., H, T, d), preserving arbitrary leading dims.
            return u.reshape(u.shape[:-1] + (self.num_heads, self.head_dim)).transpose(-3, -2)

        q, k, v = to_heads(q), to_heads(k), to_heads(v)
        attn = torch.softmax(q @ k.transpose(-1, -2) / self.head_dim**0.5, dim=-1)
        ctx = (attn @ v).transpose(-3, -2)  # (..., T, H, d)
        ctx = ctx.reshape(ctx.shape[:-2] + (e,))  # concat heads → c_proj input
        return self.c_proj(ctx)


class ToyMLP(nn.Module):
    """A two-layer MLP; ``c_proj`` here shares a name with attention's but has
    no head structure — its owning class is absent from the registry, so it is
    left whole (the gating that stops phantom head-splits)."""

    def __init__(self, embed_dim: int = 32, hidden: int = 64) -> None:
        super().__init__()
        self.c_fc = nn.Linear(embed_dim, hidden)
        self.c_proj = nn.Linear(hidden, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(torch.relu(self.c_fc(x)))


class ToyGPTBlock(nn.Module):
    """Pre-norm transformer block: residual attention then residual MLP."""

    def __init__(self, embed_dim: int = 32, num_heads: int = 4, mlp_hidden: int = 64) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(embed_dim)
        self.attn = ToyAttention(embed_dim, num_heads)
        self.ln_2 = nn.LayerNorm(embed_dim)
        self.mlp = ToyMLP(embed_dim, mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class ToyGPT(nn.Module):
    """A small GPT-2-shaped stack: fused qkv, residual stream, multiple blocks.

    Blocks are addressable as ``blocks.{i}.attn.c_attn`` / ``blocks.{i}.attn.c_proj``.
    """

    def __init__(self, embed_dim: int = 32, num_heads: int = 4, num_layers: int = 3, mlp_hidden: int = 64) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(ToyGPTBlock(embed_dim, num_heads, mlp_hidden) for _ in range(num_layers))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


# Register the toy attention geometry the same way GPT-2/Llama are registered in
# hydra.utils.heads — keyed by the attention module's class name.
register_arch(
    "ToyAttention",
    ArchSpec(
        n_heads=lambda m: m.num_heads,
        n_kv_heads=lambda m: m.num_heads,
        head_dim=lambda m: m.head_dim,
        projections={
            "c_attn": ProjRole(side="out", layout="qkv", heads="q"),
            "c_proj": ProjRole(side="in", layout="contiguous", heads="q"),
        },
    ),
)

# See hydra.utils.heads.register_base_site: blocks.0's :in hook is ToyGPT's
# raw input x, its only source of context.
register_base_site("ToyGPT", "blocks.0:in")


class ToyTokenizer:
    """Whitespace-split tokenizer over a vocabulary fixed from a training
    corpus -- one id per distinct word, no subword splitting. Deliberately
    "identity"-simple: just enough of the HuggingFace tokenizer contract
    (callable with padding, ``pad_token``, ``convert_tokens_to_ids``,
    ``decode``) for :class:`~hydra.samplers.prompts.PromptEncoder` and
    :class:`~hydra.samplers.llm.LLMSampler` to work against :class:`ToyLM`,
    with no real tokenization logic to get in the way of exercising the
    pipeline itself.

    :param corpus: Every string :class:`ToyLM` will ever be asked to encode --
        fixes the vocabulary once, up front, the same way a real tokenizer's
        vocabulary is fixed at training time.
    """

    def __init__(self, corpus: Sequence[str]) -> None:
        self.pad_token = "<pad>"
        seen: dict[str, None] = {self.pad_token: None}
        for text in corpus:
            for word in text.split():
                seen.setdefault(word, None)
        self._id_to_token = list(seen)
        self._token_to_id = {tok: i for i, tok in enumerate(self._id_to_token)}

    @property
    def pad_token_id(self) -> int:
        return self._token_to_id[self.pad_token]

    @property
    def vocab_size(self) -> int:
        return len(self._id_to_token)

    def __call__(
        self, texts: Sequence[str], padding: bool = True, return_tensors: str = "pt"
    ) -> dict[str, torch.Tensor]:
        rows = [[self._token_to_id[w] for w in text.split()] for text in texts]
        length = max(len(row) for row in rows)
        input_ids = torch.full((len(rows), length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), length), dtype=torch.long)
        for i, row in enumerate(rows):
            input_ids[i, : len(row)] = torch.tensor(row, dtype=torch.long)
            attention_mask[i, : len(row)] = 1
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def convert_tokens_to_ids(self, tokens: Sequence[str]) -> list[int]:
        return [self._token_to_id[t] for t in tokens]

    def decode(self, ids: Sequence[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return " ".join(self._id_to_token[i] for i in ids)


class ToyLM(nn.Module):
    """:class:`ToyGPT` plus an embedding and an LM head, so it accepts
    ``(input_ids, attention_mask)`` like a real HuggingFace causal LM --
    the interface :class:`~hydra.samplers.prompts.PromptEncoder` and
    :class:`~hydra.samplers.llm.LLMSampler` require, and
    :class:`~hydra.pci.PCI` builds on. Bidirectional attention, no causal
    masking, ``attention_mask`` unused (:class:`ToyAttention` never
    references it): a plumbing fixture for exercising the tokenize -> harvest
    -> intervene -> read-logits pipeline weight-free, not a real language
    model.

    Blocks are addressable as ``transformer.blocks.{i}.attn.c_proj`` -- the
    ``transformer.`` prefix mirrors ``GPT2LMHeadModel``'s naming, so the same
    site-name grammar (and the same ``"lm_head:out"`` logits site) works for
    both.
    """

    def __init__(
        self, vocab_size: int, embed_dim: int = 32, num_heads: int = 4, num_layers: int = 2, mlp_hidden: int = 64
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.transformer = ToyGPT(
            embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers, mlp_hidden=mlp_hidden
        )
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.lm_head(self.transformer(self.embed(input_ids)))


# nn.Embedding/nn.Linear broadcast arbitrary leading dims for free, and
# ToyAttention is already written rank-agnostically (see its own docstring) --
# unlike real GPT-2/Llama, ToyLM needs no patching at all under a ChiRho world
# dimension. Registered explicitly (a no-op) rather than left unregistered, so
# PCI's rank-agnostic step stays required-and-authoritative for every model
# instead of silently skippable.
register_rank_agnostic("ToyLM", lambda m: m)

# See hydra.utils.heads.register_base_site: transformer.blocks.0's :in hook is
# the point every upstream embedding contribution has already merged into.
register_base_site("ToyLM", "transformer.blocks.0:in")
