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
    """layer_a -> dropout1 -> dropout2 -> layer_b, with both dropouts as
    literal no-ops (eval mode): their outputs are the exact same tensor
    object -- and so the exact same grad_fn -- as layer_a's output.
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
    """relu is a leaf whose forward mutates and returns its input tensor
    object in-place, but performs a real computation (a new grad_fn) -- must
    not be mistaken for an identity pass-through despite `output is input`
    holding true.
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
    """Mirrors Llama/Gemma2's gated MLP: down_proj(gate_proj(x) * up_proj(x)).

    gate_proj and up_proj both consume x directly and independently; neither
    depends on the other's output, even though Python calls gate_proj first.
    """

    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(4, 4)
        self.up_proj = nn.Linear(4, 4)
        self.down_proj = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.gate_proj(x) * self.up_proj(x))


class NeverFiredLeafModel(nn.Module):
    """layer_a -> layer_b, with `unused` registered but never called in
    forward() -- a leaf whose hook never fires (mirrors GPT-2's
    attn_dropout under the default sdpa attention path, which reads only
    its dropout probability as a float and never calls the module).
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
    """layer_a -> no_grad_leaf (fired but @torch.no_grad(), output unused
    downstream) -> layer_b (consumes layer_a's output directly, not
    no_grad_leaf's). Mirrors Llama/Gemma2's rotary_emb: a leaf whose own
    forward is decorated @torch.no_grad() but whose input is a real,
    traced tensor -- its ancestors should still be found precisely via
    that input, while its descendants (nothing downstream actually
    consumes its output here) can only be approximated by firing order.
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
    """Same shape as UntracedLeafModel, but the untraced leaf's real input is
    passed by keyword rather than positionally -- forward hooks only see
    positional args in `inputs` unless registered with with_kwargs=True, so a
    keyword-only call must not silently lose the leaf's ancestors.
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
    """layer_a -> layer_b, plus `disconnected`: a leaf that fires on a
    fresh tensor with no grad history at all (not derived from layer_a),
    so it has no discoverable ancestors through any mechanism -- correctly
    zero ancestors, not a gap.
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
    """A leaf whose forward returns a type build_causal_graph can't extract
    a tensor from -- locks in _extract_primary_tensor's TypeError path.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.bad = _UnsupportedOutputLeaf()

    def forward(self, x: torch.Tensor) -> dict:
        return self.bad(self.layer_a(x))


class NoTensorOutputModel(nn.Module):
    """The top-level forward returns something with no tensor anywhere in
    it -- locks in build_causal_graph's own "no tensor found" TypeError,
    distinct from _extract_primary_tensor's per-leaf version (layer_a still
    fires normally; it's just not part of the returned value).
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> dict:
        self.layer_a(x)
        return {"no": "tensor here"}


class ConvFirstLeafModel(nn.Module):
    """First leaf is a Conv1D -- locks in _infer_example_input's Conv1D branch."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = Conv1D(4, 4)  # nf=4 (out), nx=4 (in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class UnrecognizedFirstLeafModel(nn.Module):
    """First leaf is neither nn.Embedding, nn.Linear, Conv1D, nor
    nn.LayerNorm -- locks in _infer_example_input's ValueError when no
    dummy input can be inferred.
    """

    def __init__(self) -> None:
        super().__init__()
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x)


class UnvalidatedWidthModel(nn.Module):
    """A leaf that is neither nn.Linear nor Conv1D -- locks in
    _module_width's designed skip-not-raise behavior: explicit head geometry
    on a site whose module type it doesn't recognize is trusted as given,
    not checked against the module's real shape.
    """

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.LayerNorm(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)
