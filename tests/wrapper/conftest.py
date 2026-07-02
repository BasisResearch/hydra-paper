import pytest
import torch

from tests.wrapper.models import TwoLayerModel


@pytest.fixture
def model() -> TwoLayerModel:
    torch.manual_seed(0)
    return TwoLayerModel()


@pytest.fixture
def x() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(2, 4)
