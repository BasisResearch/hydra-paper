import torch
import torch.nn as nn

# The toy models live in the package for the docs notebooks; re-exported here.
from hydra.models.toy import ToyAttention, ToyGPT, ToyGPTBlock, ToyMLP  # noqa: F401


class TwoLayerModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_b(self.layer_a(x))


class ReusedCellModel(nn.Module):
    """One module called twice per forward, so hooking ``cell`` emits one site name twice."""

    def __init__(self) -> None:
        super().__init__()
        self.cell = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cell(self.cell(x))


class FakeUnsafeModel(nn.Module):
    """Two layers with an ``.item()`` between them, which fails under ``FakeTensorMode``.

    The probe caches ``layer_a``'s ``event_dim`` and never reaches ``layer_b``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer_a(x)
        _ = h.sum().item()  # fake-unsafe: kills the probe under FakeTensorMode
        return self.layer_b(h)
