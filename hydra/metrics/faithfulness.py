"""Faithfulness of a circuit, and the two areas under the faithfulness curve from Mueller et al. (2025).

For a circuit ``C`` drawn from a computation graph ``N``,

    f(C) = [m(C) - m(0)] / [m(N) - m(0)]

``m(C)`` is the score of the model with every component outside ``C``
ablated, ``m(0)`` the score with all components ablated and ``m(N)`` the
score with none ablated. The ratio is invariant to an affine rescaling of
``m``, and any consistent logit difference can serve as ``m``.

Evaluating ``f`` over a ladder of circuit sizes gives a curve. The area under
the curve is the circuit performance ratio (CPR, higher is better), and the
area between the curve and 1 is the circuit-model distance (CMD, 0 is best).
"""

from collections.abc import Sequence

import torch

__all__ = ["K_PROPORTIONS", "circuit_performance_ratio", "circuit_model_distance"]

# Evaluation ladder of Mueller et al. (2025): ten log-spaced shares of the graph.
K_PROPORTIONS: tuple[float, ...] = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)


def _trapezoid(height: torch.Tensor, k_proportions: Sequence[float]) -> float:
    x = torch.tensor(list(k_proportions), dtype=height.dtype)
    if height.ndim != 1 or height.shape[0] != x.shape[0]:
        raise ValueError(f"curve must be 1D with one entry per proportion ({x.shape[0]}), got {tuple(height.shape)}")
    return float((0.5 * (height[:-1] + height[1:]) * (x[1:] - x[:-1])).sum())


def circuit_performance_ratio(curve: torch.Tensor, k_proportions: Sequence[float] = K_PROPORTIONS) -> float:
    """Area under the faithfulness curve, by the trapezoidal rule.

    :param curve: ``f`` at each proportion, in the same order.
    :param k_proportions: Shares of the graph the curve was measured at.
    """
    return _trapezoid(curve, k_proportions)


def circuit_model_distance(curve: torch.Tensor, k_proportions: Sequence[float] = K_PROPORTIONS) -> float:
    """Area between the faithfulness curve and 1, by the trapezoidal rule.

    Overshoot and shortfall count equally.

    :param curve: ``f`` at each proportion, in the same order.
    :param k_proportions: Shares of the graph the curve was measured at.
    """
    return _trapezoid((1.0 - curve).abs(), k_proportions)
