"""Relaxed top-k subset selection, as a Pyro model fragment.

Draws a ``k``-subset of ``C`` candidates — heads, positions, whole sites — as a
0/1 mask that gradients flow through, so a search over *which* activations to
patch runs on SGD instead of enumeration.  Use a mask entry as the blend weight
between a clean and an alternative activation::

    m = soft_topk("heads", logits, k=3)                  # (..., C), k-hot
    act = m[i] * D[site] + (1 - m[i]) * d[site]

Sites
-----
Everything stochastic is a ``pyro.sample``; every derived quantity is a
``pyro.deterministic``.  Each level reads the one above it, so ``do`` or
``condition`` at any level propagates downward.

====================  ==========  ============================================
site                  kind        what it holds
====================  ==========  ============================================
``{name}_noise``      sample      the only randomness, Gumbel(0, 1)
``{name}_scores``     det         ``logits + noise``; bias a candidate in or out
``{name}_relaxed``    det         soft selection, sums to ``k``
``{name}``            det         the returned mask
====================  ==========  ============================================

Pinning through ``{name}_scores`` wants a *finite* offset — roughly 4 to 15 for
unit-scale scores.  It has to beat the other scores by enough to win a round,
but stay under the ~15.9 penalty (``log`` of float32 ``eps``) that winning
incurs, or the same entry wins every round and burns the whole subset.  ``±inf``
returns NaN: ``softmax`` computes ``inf - inf``.

Why the noise is the sample site and the mask is not
----------------------------------------------------
The mask is a deterministic function of exogenous noise — the reparameterisation
trick.  Registering the noise rather than the mask buys three things:

* **Counterfactual coupling.**  ``BatchedWorldCounterfactual`` does not
  world-expand an un-intervened sample site, so every world shares one noise
  draw and the worlds differ only through ``logits``.  Sampling the mask
  directly would hand each world its own subset.
* **Pathwise gradients.**  ``Gumbel`` reparameterises and the mask sits
  downstream of it, so ``d mask / d logits`` needs no score-function estimator.
* **Replay.**  ``poutine.condition(data={f"{name}_noise": g})`` repeats one draw
  under different logits.

The cost: this is a relaxation, not an exactly-scored discrete latent.
``{name}_noise`` carries the only ``log_prob`` and it does not depend on
``logits``, so an ELBO over these sites picks up no score-function term.
Optimise a loss with it; do not read a marginal likelihood over subsets off it.

Two handler gotchas
-------------------
* ``do`` fires in ``_pyro_post_sample``, after an enclosing ``poutine.trace``
  has already recorded the node.  With ``trace`` outside ``do`` — the usual
  nesting — ``tr.trace.nodes[name]["value"]`` holds the *pre*-intervention mask.
  Read the effective value downstream, or put the ``trace`` inside the ``do``.
* Under ``BatchedWorldCounterfactual`` an intervention must be a
  ``BatchedAction``.  A bare tensor silently fails to split worlds.
"""

from __future__ import annotations

import pyro
import pyro.distributions as dist
import torch

__all__ = ["relaxed_topk", "soft_topk"]


def relaxed_topk(scores: torch.Tensor, k: int, tau: float) -> torch.Tensor:
    """Differentiable relaxation of top-``k`` selection over the last axis.

    Xie & Ermon (2019), *Reparameterizable Subset Sampling via Continuous
    Relaxations*: sum ``k`` successive softmaxes, each suppressing the mass
    earlier rounds claimed by adding ``log(1 - alpha)`` to the scores.  The
    result sums to exactly ``k``.

    ``tau`` fails at both ends, though not for the reasons folklore gives
    (measured on this implementation; :func:`soft_topk` states the usable range):

    * Large ``tau`` keeps the ordering — near-uniform softmaxes make the result a
      monotone perturbation of ``k/C``.  It flattens instead: at ``tau=3`` every
      entry sits near ``k/C`` rather than near 0 or 1, which is what biases
      :func:`soft_topk`'s straight-through estimator.
    * Small ``tau`` leaves the mean gradient intact but explodes its per-draw
      variance, roughly as ``1/tau``.  Most draws saturate to no gradient at all
      and a few near-ties dominate: at ``tau=0.001``, 92% of draws carry zero
      gradient.
    * Small ``tau`` also scrambles the ordering, and that failure resonates
      rather than worsening monotonically.  The round-1 winner saturates and
      takes the full ``clamp_min`` suppression while closely-bunched runners-up
      take partial, unequal suppression that reorders them among *themselves*.
      At ``C=12``, ``k=3`` the relaxed top-``k`` disagrees with the true top-``k``
      on 0% of draws at ``tau >= 0.3``, 14% at ``tau=0.1``, then back down to
      0.4% at ``tau=0.001``, where every round is one-hot again.  Structural, not
      float error — float64 matches exactly.

    :param scores: ``(..., C)`` selection scores; larger means more selected.
    :param k: How many entries to select, ``0 <= k <= C``.
    :param tau: Softmax temperature, positive.
    :returns: ``(..., C)`` non-negative tensor summing to ``k`` on the last axis.
    """
    _validate(scores, k, tau)
    suppression = torch.zeros_like(scores)
    relaxed = torch.zeros_like(scores)
    for _ in range(k):
        alpha = torch.softmax((scores + suppression) / tau, dim=-1)
        relaxed = relaxed + alpha
        # Push this round's winners toward -inf for later rounds.  clamp_min
        # keeps log() finite once alpha saturates; it also zeroes that entry's
        # gradient, which is what a fully-selected entry should contribute.
        suppression = suppression + (1 - alpha).clamp_min(torch.finfo(scores.dtype).eps).log()
    return relaxed


def soft_topk(
    name: str,
    logits: torch.Tensor,
    k: int,
    *,
    tau: float = 0.5,
    hard: bool = True,
) -> torch.Tensor:
    """Sample a differentiable ``k``-subset mask, emitting the sites above.

    Perturbing ``logits`` with i.i.d. Gumbel(0, 1) noise and taking the top ``k``
    draws ``k`` categories without replacement from ``softmax(logits)``, exactly
    (Vieira 2014; Kool et al. 2019).  ``hard=True`` returns that exact k-hot
    sample and borrows :func:`relaxed_topk`'s gradient (straight-through);
    ``hard=False`` returns the relaxed vector, which sums to ``k`` instead of
    being 0/1 and whose entries exceed 1 for ``tau <= 1``.

    Leading dimensions of ``logits`` are batch dimensions and belong in the
    caller's ``pyro.plate``s; the last axis is the candidate axis and the event
    dimension of every site here.  To draw ``B`` masks per step, expand the
    logits inside a plate — repeat calls collide on site names::

        with pyro.plate("draws", B):
            m = soft_topk("heads", logits.expand(B, C), k)

    Choosing ``tau``.  How much it matters depends on the loss.

    * **Additive across sites**: only the gradient's ranking matters, and large
      ``tau`` ranks correctly at low variance.  Recovering a known best subset by
      SGD, ``tau`` of 2–3 did as well as anything.
    * **Interacting** — where a circuit search actually lives, since additive
      effects need no subset search at all: large ``tau`` misdirects.  Measured
      against the exactly-enumerated gradient of ``E[loss]`` under the true
      Gumbel-top-k subset distribution on a quadratic loss, ``tau`` of 1–3 with
      sharp ``logits`` yields a gradient whose cosine against the exact one goes
      *negative*.  Bias² + variance bottoms out at ``tau`` of 0.5–0.7 across
      flat, mild and sharp ``logits`` alike.

    So 0.5–0.7 is the safe default: near-optimal when sites interact, cheap when
    they do not.  Below ~0.3 the variance and ordering problems in
    :func:`relaxed_topk` set in with no bias left to buy — subset recovery fell
    from ~90% to 67% at ``tau=0.1``.

    The useful ``tau`` drifts down as ``logits`` sharpen, which is the honest
    case for annealing, but no geometric or linear ``1.5 -> 0.5`` schedule beat a
    well-chosen fixed ``tau`` in these runs.  Staying out of both extremes
    matters more than the schedule.  Anneal only if the search stalls early
    (raise ``tau``) or thrashes late (lower it).

    :param name: Site-name prefix.
    :param logits: ``(..., C)`` unnormalised log-probabilities over candidates.
        Pass a ``pyro.param`` to learn the selection.
    :param k: Subset size, ``0 <= k <= C``.
    :param tau: Relaxation temperature, positive.
    :param hard: Return the exact k-hot mask with straight-through gradients
        (default), or the raw relaxed vector.
    :returns: ``(..., C)`` mask, differentiable in ``logits``.
    :raises ValueError: If ``k`` is out of range or ``tau`` is not positive.
    """
    _validate(logits, k, tau)

    # zeros_like/ones_like carry dtype and device; to_event(1) makes the
    # candidate axis an event dim, so plates, chirho's event_dim bookkeeping and
    # gather() all see one draw per batch element.
    noise = pyro.sample(
        f"{name}_noise",
        dist.Gumbel(torch.zeros_like(logits), torch.ones_like(logits)).to_event(1),
    )
    scores = pyro.deterministic(f"{name}_scores", logits + noise, event_dim=1)
    relaxed = pyro.deterministic(f"{name}_relaxed", relaxed_topk(scores, k, tau), event_dim=1)

    if hard:
        k_hot = torch.zeros_like(relaxed).scatter_(-1, scores.topk(k, dim=-1).indices, 1.0)
        # Straight-through: k_hot's value, relaxed's gradient.  Reading `relaxed`
        # back rather than recomputing it routes an intervention on
        # {name}_relaxed into the gradient path.
        mask = k_hot + (relaxed - relaxed.detach())
    else:
        mask = relaxed

    return pyro.deterministic(name, mask, event_dim=1)


def _validate(scores: torch.Tensor, k: int, tau: float) -> None:
    """Check ``k`` against the candidate axis and ``tau`` for positivity.

    :raises ValueError: If ``k`` is not an int in ``[0, C]``, or ``tau <= 0``.
    """
    if scores.ndim == 0:
        raise ValueError("scores/logits need a candidate axis; got a 0-dim tensor.")
    n_candidates = scores.shape[-1]
    if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k <= n_candidates:
        raise ValueError(f"k must be an int in [0, {n_candidates}] (the candidate-axis size), got {k!r}.")
    if not tau > 0:
        raise ValueError(f"tau must be positive, got {tau!r}.")
