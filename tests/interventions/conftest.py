import pytest
import torch

# ``model``/``x`` come from tests/conftest.py, shared with tests/wrapper/.


@pytest.fixture
def x_3d() -> torch.Tensor:
    torch.manual_seed(2)
    return torch.randn(2, 3, 4)  # (batch, seq, hidden)
