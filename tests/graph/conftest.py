import pytest
import torch
from pyro.poutine.trace_struct import Trace


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


@pytest.fixture
def x() -> torch.Tensor:
    return torch.randn(2, 4)


def trace_value(trace: Trace, site: str) -> torch.Tensor:
    """A traced site's value, narrowed from pyro's ``Optional[Tensor]`` for mypy."""
    value = trace.nodes[site]["value"]
    assert value is not None
    return value
