# HUMAN-REFACTORED-AND-APPROVED rfl-urbaniak 4f7a269d: future changes need to be made in small steps, and each needs to be approved by a human
"""Draw random ``k``-subsets of candidates as 0/1 masks that carry gradients.

With these masks, the choice of which heads, positions or activations to
patch becomes a gradient problem. For example, to patch 3 of 12 heads,
``logits`` holds one score per head, shape ``(12,)``. ``head_sites`` names the
12 heads, and ``clean[site]`` and ``alternative[site]`` are a head's
activation on the clean and the alternative input::

    mask = soft_topk("heads", logits, k=3)  # shape (12,): three 1s, nine 0s
    for i, site in enumerate(head_sites):
        # mask[i] == 1 takes the alternative activation, 0 keeps the clean one
        patched[site] = mask[i] * alternative[site] + (1 - mask[i]) * clean[site]

Exactly 3 heads take the alternative activation. Gradients of a loss on the
patched model reach ``logits``, so SGD can learn which heads to pick.

Sites
-----
====================  =============  =========================================
site                  kind           value
====================  =============  =========================================
``{name}_noise``      sample         Gumbel(0, 1) noise; the only sample site
``{name}_scores``     deterministic  ``logits + noise``
``{name}_relaxed``    deterministic  the relaxed mask: a continuous
                                     approximation of the 0/1 mask, summing
                                     to ``k``
``{name}``            deterministic  the returned 0/1 mask, with ``k`` ones
====================  =============  =========================================

An intervention on a site changes the sites below it in the table. On
``{name}_relaxed`` it changes only the gradient of ``{name}``.
"""

from __future__ import annotations

from collections.abc import Iterator

import pyro
import pyro.distributions as dist
import torch

__all__ = ["relaxed_topk", "relaxed_topk_prefix", "soft_topk", "soft_topk_varying"]


def relaxed_topk(scores: torch.Tensor, k: int, tau: float) -> torch.Tensor:
    """Return a soft top-``k`` mask over the last axis of ``scores``.

    The mask sums to ``k``. Its values are near 1 on the ``k`` highest scores and
    near 0 elsewhere, and it is differentiable in ``scores``. It is the
    successive-softmax relaxation of Xie & Ermon (2019), *Reparameterizable
    Subset Sampling via Continuous Relaxations*. ``C`` is the number of
    candidates. With a large ``tau`` every value approaches ``k / C``, and with a
    small ``tau`` the gradients are noisy. :func:`soft_topk` lists values that work.

    :param scores: ``(..., C)`` scores; a higher score gets a larger mask value.
    :param k: Number of entries to pick, ``0 <= k <= C``.
    :param tau: Softmax temperature, positive.
    :returns: ``(..., C)``, non-negative, summing to ``k`` on the last axis.
    """
    _validate(scores, tau)
    _validate_k(scores, k)
    approx_mask = torch.zeros_like(scores)  # the top-0 mask, returned when k == 0
    for approx_mask in _approx_topk_masks(scores, k, tau):
        pass  # keep only the last one, the top-k approximation
    return approx_mask


def relaxed_topk_prefix(scores: torch.Tensor, k: int, tau: float) -> torch.Tensor:
    """Return the :func:`relaxed_topk` mask for every ``j`` from 0 to ``k``.

    It costs as much as one :func:`relaxed_topk` call with this ``k``.

    :param scores: ``(..., C)`` scores; a higher score gets a larger mask value.
    :param k: Largest number of entries to pick, ``0 <= k <= C``.
    :param tau: Softmax temperature, positive.
    :returns: ``(..., k + 1, C)``. Entry ``j`` on the new axis is the top-``j``
        mask, and entry 0 is all zeros.
    """
    _validate(scores, tau)
    _validate_k(scores, k)
    return torch.stack([torch.zeros_like(scores), *_approx_topk_masks(scores, k, tau)], dim=-2)


def _approx_topk_masks(scores: torch.Tensor, k: int, tau: float) -> Iterator[torch.Tensor]:
    """Return approximations of the top-1, top-2, ..., top-``k`` masks of ``scores``.

    The top-``j`` mask has a 1 at the positions of the ``j`` largest scores and
    a 0 elsewhere. For ``scores = [3, 1, 0]`` the top-2 mask is ``[1, 1, 0]``.
    Small changes to ``scores`` do not change the mask, so its gradient with
    respect to ``scores`` is zero, and training cannot learn ``scores``.

    For the same scores, one approximation of the top-2 mask is
    ``[1.00, 0.88, 0.12]``. In each approximation the values are between 0 and
    1 and add up to ``j``. Every value changes a little when ``scores`` change
    a little, so the gradient with respect to ``scores`` is not zero.

    The method is the relaxed top-``k`` of Xie & Ermon (2019), *Reparameterizable Subset
    Sampling via Continuous Relaxations*, IJCAI. It takes ``k`` steps, one for
    each mask from top-1 to top-``k``. Each step takes a softmax of the scores and
    adds it to ``approx_mask``, the current approximation. The softmax 
    puts most of its weight on the largest score, so it picks about one position.
    Repeating the same softmax would pick the same position every time.

    So that the next step picks a different position, each step ends by
    lowering every score by ``-log(1 - w)``, where ``w`` is the weight that
    position just got. A position with weight near 1 is lowered a lot. A
    position with weight near 0 is barely lowered. With ``scores = [3, 1, 0]``
    and ``tau = 0.5``, step 1 gives position 0 weight 0.98, which lowers its
    score from 3 to -0.9. Position 1 now has the largest score, 0.98, 
    so step 2 picks it. ``shift`` is the total amount each score 
    has been lowered so far, stored
    as a negative number.

    ``approx_mask`` and ``shift`` start at 0. Each step:

    1. sets ``weights = softmax((scores + shift) / tau)``. The weights sum to 1,
       and the largest one is at the largest value of ``scores + shift``;
    2. adds ``weights`` to ``approx_mask`` and returns ``approx_mask``;
    3. adds ``log(1 - weights)`` to ``shift``. A position whose weight was near 1
       gets a large negative shift, so later steps give it weight near 0 and
       give the most weight to the next-largest score.

    Both steps for ``scores = [3, 1, 0]`` and ``k = 2``, at two values of
    ``tau``. Each row is one step. The last column is the exact mask that
    ``approx_mask`` approximates::

        tau  step  scores + shift        weights             approx_mask         exact mask
        0.5  1     [ 3.00, 1.00,  0.00]  [0.98, 0.02, 0.00]  [0.98, 0.02, 0.00]  [1, 0, 0]
        0.5  2     [-0.89, 0.98,  0.00]  [0.02, 0.86, 0.12]  [1.00, 0.88, 0.12]  [1, 1, 0]
        5    1     [ 3.00, 1.00,  0.00]  [0.45, 0.30, 0.25]  [0.45, 0.30, 0.25]  [1, 0, 0]
        5    2     [ 2.40, 0.64, -0.28]  [0.44, 0.31, 0.26]  [0.89, 0.61, 0.50]  [1, 1, 0]

    With ``tau = 0.5``, ``approx_mask`` is close to the exact mask. With
    ``tau = 5`` it is not.

    :param scores: Tensor whose last axis holds the ``C`` scores. Each earlier
        axis is a batch axis, and each batch element gets its own masks.
    :param k: Number of approximations to return, ``0 <= k <= C``.
    :param tau: Positive number that divides the scores before the softmax. A
        smaller ``tau`` gives values closer to 0 and 1, and gradients that are
        near zero except close to ties between scores.
    """
    shift = torch.zeros_like(scores)
    approx_mask = torch.zeros_like(scores)
    for _ in range(k):
        weights = torch.softmax((scores + shift) / tau, dim=-1)
        approx_mask = approx_mask + weights
        yield approx_mask
        # clamp_min keeps the log finite where a weight reaches 1, and zeroes
        # the gradient there.
        shift = shift + (1 - weights).clamp_min(torch.finfo(scores.dtype).eps).log()


def soft_topk(name: str, logits: torch.Tensor, k: int, *, tau: float = 0.5) -> torch.Tensor:
    """Sample ``k`` of the ``C`` candidates on the last axis of ``logits`` as a 0/1 mask with a gradient.

    The function adds Gumbel noise to ``logits`` and takes the ``k`` highest.
    This draws ``k`` candidates without replacement, each in turn with
    probability proportional to ``exp(logits)`` among those left (Kool et al.,
    2019). The returned mask has the 0/1 values of that top ``k`` and the
    gradient of :func:`relaxed_topk` on the same scores (a straight-through
    estimator). The module docstring lists the sites it emits.

    Leading dims of ``logits`` are batch dims; put them in a ``pyro.plate``. To
    draw ``B`` masks, expand ``logits`` of shape ``(C,)`` inside a plate. Pyro
    rejects two sites with the same name in one trace, so a second call with
    the same ``name`` fails::

        with pyro.plate("draws", B):
            m = soft_topk("heads", logits.expand(B, C), k)

    Use ``tau`` from 0.5 to 0.7. For a loss that is a sum of one term per
    candidate, ``tau`` up to 3 also works. Below 0.3 the gradients are noisy.

    :param name: Prefix of the site names.
    :param logits: ``(..., C)`` unnormalized log-weights of the candidates.
        Pass a ``pyro.param`` to learn them.
    :param k: Number of candidates to pick, ``0 <= k <= C``.
    :param tau: Temperature of the relaxation, positive.
    :returns: ``(..., C)`` 0/1 mask with ``k`` ones, differentiable in ``logits``.
    :raises ValueError: If ``logits`` is 0-dim, ``k`` is out of range, or ``tau``
        is not positive.
    """
    _validate(logits, tau)
    _validate_k(logits, k)
    scores = _sample_scores(name, logits)
    relaxed = pyro.deterministic(f"{name}_relaxed", relaxed_topk(scores, k, tau), event_dim=1)
    # Hard 0/1 mask with ones at the k highest-scoring candidates.
    k_hot = torch.zeros_like(relaxed).scatter_(-1, scores.topk(k, dim=-1).indices, 1.0)
    return _straight_through(name, k_hot, relaxed)


def soft_topk_varying(name: str, logits: torch.Tensor, k: torch.Tensor, *, tau: float = 0.5) -> torch.Tensor:
    """:func:`soft_topk` with a different ``k`` for each row of ``logits``.

    Each row of ``logits`` is one independent draw, and row ``i`` samples
    ``k[i]`` candidates. For example, ``k = torch.tensor([1, 3])`` picks one
    candidate in row 0 and three in row 1. :class:`~hydra.samplers.witnesses.WitnessSampler`
    uses this when ``fractions`` is set: each world pins a share of its own
    eligible witnesses, so worlds with more eligible witnesses get a larger
    ``k``.

    The steps are those of :func:`soft_topk`, done per row:

    1. :func:`_sample_scores` adds Gumbel noise to ``logits``.
    2. :func:`relaxed_topk_prefix` computes the approximate top-``j`` mask for
       every ``j`` from 0 to the largest ``k``. Each row takes the one for its
       own ``k[i]``. This costs one :func:`relaxed_topk` call at the largest
       ``k``.
    3. The exact mask marks the ``k[i]`` largest scores of row ``i``.
       ``torch.topk`` takes one ``k`` for all rows, so the code ranks the
       scores of each row instead, with rank 0 for the largest, and marks the
       positions with rank below ``k[i]``. For scores ``[0.2, 1.5, -0.3, 0.9]``
       the ranks are ``[2, 0, 3, 1]``, and ``k = 3`` gives the mask
       ``[1, 1, 0, 1]``.
    4. :func:`_straight_through` returns the exact mask with the gradient of
       the approximation from step 2.

    The function records the same Pyro sites as :func:`soft_topk`.

    :param name: Prefix of the site names.
    :param logits: Tensor whose last axis holds one logit per candidate, ``C``
        candidates in all. Each earlier axis is a batch axis, and each batch
        element is one row.
    :param k: Integer tensor with one entry per row, so its shape is the shape
        of ``logits`` without the last axis. Each entry is in ``[0, C]``.
    :param tau: Positive number that divides the scores before each softmax in
        :func:`relaxed_topk_prefix`.
    :returns: Tensor with the shape of ``logits``. Row ``i`` is a 0/1 mask with
        ``k[i]`` ones, and its gradient with respect to ``logits`` is that of
        the approximation.
    :raises ValueError: If ``k`` is not an integer tensor of that shape, is out
        of range, or if ``tau`` is not positive.
    """
    _validate(logits, tau)
    n_candidates = logits.shape[-1]
    if not torch.is_tensor(k) or k.dtype.is_floating_point or k.dtype.is_complex:
        raise ValueError(f"k must be an integer tensor, got {k!r}.")
    if tuple(k.shape) != tuple(logits.shape[:-1]):
        raise ValueError(f"k must have logits' batch shape {tuple(logits.shape[:-1])}, got {tuple(k.shape)}.")
    if int(k.min()) < 0 or int(k.max()) > n_candidates:
        raise ValueError(f"every k must lie in [0, {n_candidates}], got [{int(k.min())}, {int(k.max())}].")

    scores = _sample_scores(name, logits)
    prefix = relaxed_topk_prefix(scores, int(k.max()), tau)  # (..., k_max + 1, C)
    index = k.long().reshape(*k.shape, 1, 1).expand(*k.shape, 1, n_candidates)
    relaxed = pyro.deterministic(f"{name}_relaxed", prefix.gather(-2, index).squeeze(-2), event_dim=1)
    # torch.topk takes one k for all rows; rank 0 is the highest score.
    rank = scores.argsort(dim=-1, descending=True).argsort(dim=-1)
    k_hot = (rank < k.unsqueeze(-1)).to(relaxed.dtype)
    return _straight_through(name, k_hot, relaxed)


def _sample_scores(name: str, logits: torch.Tensor) -> torch.Tensor:
    """Add random noise to ``logits`` and return the sum, the scores whose ``k`` largest
      are the sampled candidates.

    Without noise, the ``k`` largest logits would pick the same candidates
    every time. The noise makes the pick random, while candidates with larger
    logits are still picked more often.

    The noise is one independent draw from the Gumbel(0, 1) distribution per
    logit, computed as ``-log(-log(u))`` with ``u`` uniform on ``(0, 1)``.
    Gumbel noise is used because of the following theorem.

    **Theorem (Gumbel-top-k).** Let ``l_1, ..., l_C`` be logits and
    ``g_1, ..., g_C`` independent Gumbel(0, 1) draws. List the candidates in
    decreasing order of ``l_i + g_i`` and keep the first ``k``. This list has
    exactly the same distribution as the following procedure. Draw one
    candidate, picking ``i`` with probability ``exp(l_i) / sum_j exp(l_j)``.
    Remove it, and draw the next one the same way from the candidates left,
    with the sum over those candidates only. Stop after ``k`` draws. Kool,
    van Hoof & Welling (2019), *Stochastic Beams and Where to Find
    Them*, ICML.

    In plain terms: adding Gumbel noise to the logits and taking the ``k``
    largest is a way to sample ``k`` different candidates, where candidates
    with larger logits are more likely to be picked.

    This matters for training. In the procedure, the logits decide the
    probabilities of each draw, and there is no gradient through a random
    draw. In the theorem, the randomness is all in the noise, which does not
    depend on the logits. Once the noise is drawn, the scores
    ``logits + noise`` are a plain sum, and their gradient with respect to
    ``logits`` is 1. Picking the ``k`` largest scores still has zero gradient.
    :func:`soft_topk` takes its gradient from :func:`relaxed_topk` on these
    same scores.

    For ``logits = log([0.6, 0.3, 0.1])``, ``exp(logits)`` is
    ``[0.6, 0.3, 0.1]``. The procedure:

    - picks candidate 0 first with probability 0.6;
    - after picking 0, picks candidate 1 with probability
      ``0.3 / (0.3 + 0.1) = 0.75`` and candidate 2 with probability
      ``0.1 / (0.3 + 0.1) = 0.25``.

    Example with ``logits = log([0.6, 0.3, 0.1])``. One draw of noise,
    ``[0.36, 1.33, -0.89]``, gives scores ``[-0.16, 0.13, -3.19]``. The largest
    is at position 1, so this draw picks candidate 1. Over many draws::

        largest score at position:   0      1      2
        frequency:                   0.60   0.30   0.10

        two largest at positions:    {0, 1}  {0, 2}  {1, 2}
        frequency:                   0.71    0.22    0.08

    The function records the noise in the Pyro trace as the sample site
    ``{name}_noise``, and the scores as the deterministic site
    ``{name}_scores``. Conditioning on ``{name}_noise`` fixes which candidates
    are drawn.

    :param name: Prefix of the site names.
    :param logits: Tensor whose last axis holds one logit per candidate.
    """
    # to_event(1) makes the candidate axis the event dim, so plates and ChiRho
    # see one draw per batch element.
    noise = pyro.sample(
        f"{name}_noise",
        dist.Gumbel(torch.zeros_like(logits), torch.ones_like(logits)).to_event(1),
    )
    return pyro.deterministic(f"{name}_scores", logits + noise, event_dim=1)


def _straight_through(name: str, k_hot: torch.Tensor, relaxed: torch.Tensor) -> torch.Tensor:
    """Return a tensor equal to ``k_hot`` whose gradient is the gradient of ``relaxed``.

    ``k_hot`` is the exact 0/1 mask of the ``k`` picked candidates, and
    ``relaxed`` is its approximation from :func:`relaxed_topk` or
    :func:`relaxed_topk_prefix`. Neither one
    works alone:

    - ``k_hot`` picks real candidates, but its gradient is zero, so training
      cannot learn the logits through it;
    - ``relaxed`` has a nonzero gradient, but its values are fractions. With
      ``relaxed = [1.00, 0.88, 0.12]``, patching would take 88% of one
      candidate's alternative activation and 12% of another's. The loss would
      then be measured on a mixture of activations, which a real 0/1 pick
      never produces.

    The straight-through estimator uses each one where it works. The forward
    pass uses ``k_hot``, so the loss is measured on a real pick. The backward
    pass uses the gradient of ``relaxed``, as if ``relaxed`` had been used.
    The code computes ``k_hot + (relaxed - relaxed.detach())``. The bracket is
    0, so the value is ``k_hot``. ``k_hot`` and ``relaxed.detach()`` have no
    gradient, so the gradient is that of ``relaxed``. In the example the
    returned value is ``[1, 1, 0]``, and its gradient is the gradient of
    ``[1.00, 0.88, 0.12]``.

    This gradient is an approximation. It is the gradient of the loss at
    ``relaxed``, used for a loss measured at ``k_hot``. The method is from
    Bengio, Léonard & Courville (2013), *Estimating or Propagating Gradients
    Through Stochastic Neurons for Conditional Computation*. Jang, Gu & Poole
    (2017), *Categorical Reparameterization with Gumbel-Softmax*, ICLR,
    combine it with Gumbel noise as this module does.

    The result is recorded in the Pyro trace as the deterministic site
    ``{name}``.
    """
    return pyro.deterministic(name, k_hot + (relaxed - relaxed.detach()), event_dim=1)


def _validate(scores: torch.Tensor, tau: float) -> None:
    """Raise ``ValueError`` if ``scores`` has no candidate axis or ``tau`` is not positive."""
    if scores.ndim == 0:
        raise ValueError("scores/logits need a candidate axis; got a 0-dim tensor.")
    if not tau > 0:
        raise ValueError(f"tau must be positive, got {tau!r}.")


def _validate_k(scores: torch.Tensor, k: int) -> None:
    """Raise ``ValueError`` unless ``k`` is an int in ``[0, C]``."""
    n_candidates = scores.shape[-1]
    if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= n_candidates:
        raise ValueError(f"k must be an int in [0, {n_candidates}] (the candidate-axis size), got {k!r}.")
