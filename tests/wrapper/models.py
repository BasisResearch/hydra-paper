import torch
import torch.nn as nn

# Toy GPT-2-shaped models (and their registry entry) live in the package so the
# docs notebooks can import them too; re-exported here for the test suite.
from hydra.models.toy import ToyAttention, ToyGPT, ToyGPTBlock, ToyMLP  # noqa: F401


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
    """Two hooked layers with a data-dependent op between them.

    ``.item()`` has no value under ``FakeTensorMode``, so the probe fails after
    ``layer_a`` — ``layer_b`` is never reached and its ``event_dim`` is not cached.
    ``layer_a`` fires before the unsafe op, so its cache entry is populated.
    """

    def __init__(self) -> None:
        super().__init__()
        self.layer_a = nn.Linear(4, 4)
        self.layer_b = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.layer_a(x)
        _ = h.sum().item()  # fake-unsafe: kills the probe under FakeTensorMode
        return self.layer_b(h)
