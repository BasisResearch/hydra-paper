"""Which device to run on, resolved once."""

import torch


def default_device() -> torch.device:
    """cuda when the machine has it, then mps, then cpu.

    A step is dense matmuls over ``(n_worlds + 1) * n_pairs`` rows, worth 10x to
    40x here on cuda depending on how much of the run is harvest; mps has no
    equivalent measurement yet but is still strictly better than cpu on a box
    with neither. Workers and notebooks resolve through this, so a box with no
    card runs the same code.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
