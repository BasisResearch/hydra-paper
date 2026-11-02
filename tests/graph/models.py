import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D


class SequentialModel(nn.Module):
    """Three leaf modules in a strict chain: layer_a -> layer_b -> layer_c."""

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.layer_b = nn.Linear(4, 4)
        self.layer_c = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_c(self.layer_b(self.layer_a(x)))


class IdentityChainModel(nn.Module):
    """layer_a -> dropout1 -> dropout2 -> layer_b.

    In eval mode both dropouts return layer_a's output tensor object, grad_fn included.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.dropout1 = nn.Dropout(0.5)
        self.dropout2 = nn.Dropout(0.3)
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer_a(x)
        h = self.dropout1(h)
        h = self.dropout2(h)
        return self.layer_b(h)


class _InPlaceReLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu_(x)


class InPlaceReluModel(nn.Module):
    """relu mutates and returns its input tensor in place, with a new grad_fn.

    It must not be taken for an identity pass-through although `output is input` holds.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.relu = _InPlaceReLU()
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer_a(x)
        h = self.relu(h)
        return self.layer_b(h)


class GatedBranchModel(nn.Module):
    """Llama/Gemma2's gated MLP: down_proj(gate_proj(x) * up_proj(x)).

    gate_proj and up_proj each consume x. Neither depends on the other, although
    Python calls gate_proj first.
    """

    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(4, 4)
        self.up_proj = nn.Linear(4, 4)
        self.down_proj = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.gate_proj(x) * self.up_proj(x))


class NeverFiredLeafModel(nn.Module):
    """layer_a -> layer_b, with `unused` registered but never called.

    GPT-2's attn_dropout behaves the same way under sdpa attention.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.unused = nn.Linear(4, 4)
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_b(self.layer_a(x))


class _NoGradLeaf(nn.Module):
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2


class UntracedLeafModel(nn.Module):
    """layer_a feeds no_grad_leaf and layer_b; no_grad_leaf's output is unused.

    Like Llama/Gemma2's rotary_emb, no_grad_leaf's forward is @torch.no_grad()
    but its input is traced. Its ancestors are found exactly through that input;
    its descendants can only be approximated by firing order.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.no_grad_leaf = _NoGradLeaf()
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer_a(x)
        _ = self.no_grad_leaf(h)
        return self.layer_b(h)


class _NoGradLeafKeyword(nn.Module):
    @torch.no_grad()
    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h * 2


class UntracedLeafKeywordModel(nn.Module):
    """UntracedLeafModel with the untraced leaf's input passed by keyword.

    Forward hooks see only positional args unless registered with
    with_kwargs=True, and the leaf must still get its ancestors.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.no_grad_leaf = _NoGradLeafKeyword()
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer_a(x)
        _ = self.no_grad_leaf(h=h)
        return self.layer_b(h)


class _DisconnectedLeaf(nn.Module):
    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * 2


class DisconnectedLeafModel(nn.Module):
    """layer_a -> layer_b, plus `disconnected`, a leaf fired on a fresh tensor with no grad history.

    Its correct ancestor set is empty.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.disconnected = _DisconnectedLeaf()
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer_a(x)
        _ = self.disconnected(torch.zeros(4))
        return self.layer_b(h)


class _UnsupportedOutputLeaf(nn.Module):
    def forward(self, x: torch.Tensor) -> dict:
        return {"not": "a tensor"}


class UnsupportedLeafOutputModel(nn.Module):
    """A leaf returning a type with no extractable tensor, for _extract_primary_tensor's TypeError."""

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.bad = _UnsupportedOutputLeaf()

    def forward(self, x: torch.Tensor) -> dict:
        return self.bad(self.layer_a(x))


class NoTensorOutputModel(nn.Module):
    """The top-level forward returns no tensor, for build_causal_graph's "no tensor found" TypeError.

    layer_a still fires, so the per-leaf _extract_primary_tensor check passes.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> dict:
        self.layer_a(x)
        return {"no": "tensor here"}


class ConvFirstLeafModel(nn.Module):
    """First leaf is a Conv1D, for _infer_example_input's Conv1D branch."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = Conv1D(4, 4)  # nf=4 (out), nx=4 (in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class UnrecognizedFirstLeafModel(nn.Module):
    """First leaf is none of nn.Embedding, nn.Linear, Conv1D or nn.LayerNorm, so _infer_example_input raises."""

    def __init__(self) -> None:
        super().__init__()
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x)


class UnvalidatedWidthModel(nn.Module):
    """A leaf that is neither nn.Linear nor Conv1D.

    _module_width does not recognize it, so explicit head geometry on it is trusted unchecked.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.LayerNorm(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)
