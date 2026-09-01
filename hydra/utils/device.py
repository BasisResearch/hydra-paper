"""Device selection, shared by workers and notebooks."""

import torch


def default_device() -> torch.device:
    """cuda when the machine has it, then mps, then cpu.

    A step is dense matmuls over ``(n_worlds + 1) * n_pairs`` rows, which ran
    10x to 40x faster on cuda than on cpu here, depending on how much of the
    run went into harvest. mps is untimed.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
