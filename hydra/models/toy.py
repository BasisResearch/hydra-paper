"""Small GPT-2-shaped toy models for demonstrating head-level interventions.

Rich enough to exercise the head-splitting path (fused qkv + contiguous layouts,
the ``:in``/``:out`` trap, MLP gating, downstream propagation) yet tiny enough to
run on CPU in seconds — no downloaded weights.  Importing this module registers
:class:`ToyAttention` in the head-geometry registry (:mod:`hydra.utils.heads`).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from hydra.utils.heads import ArchSpec, ProjRole, register_arch

__all__ = ["ToyAttention", "ToyMLP", "ToyGPTBlock", "ToyGPT"]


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
