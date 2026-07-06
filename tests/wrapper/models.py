import torch
import torch.nn as nn


class TwoLayerModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer_b(self.layer_a(x))


class ReusedCellModel(nn.Module):
    """A single module object invoked twice in one forward pass.

    Stands in for weight-tied *module* objects and recurrent/loop reuse: hooking
    ``cell`` makes it emit the same sample-site name twice per pass.
    """

    def __init__(self) -> None:
        super().__init__()
        self.cell = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cell(self.cell(x))


class FakeUnsafeModel(nn.Module):
    """Two hooked layers plus a data-dependent op that breaks the FakeTensor probe.

    ``.item()`` has no value under ``FakeTensorMode``, so the probe raises and is
    skipped — exercising the lazy ``event_dim`` fallback path.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer_a(x)
        _ = h.sum().item()  # fake-unsafe: kills the probe under FakeTensorMode
        return self.layer_b(h)
