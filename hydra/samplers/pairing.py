"""Pi, the partner-matching kernel, as a sampler wrapping one
CausalCandidateSampler -- mirroring how WitnessSampler wraps one too.

The general Pi(.|(C,T),i) kernel in the ICLR draft's Section 2: given a base
draw that put candidate i on trial, produce a partner draw to compare it
against. WISE's own rule (workshop paper, eq. 8) draws the partner from
Gamma_k(.|i not in C u T) independently of the base draw -- "the match is on
size alone: C2 need share no members with C1" -- implemented faithfully as
IndependentPartner, the default and the kernel this codebase actually tests
and builds against. SharedNoisePartner is a second PartnerKernel, not from
the paper: the common-random-numbers variant this refactor's shared-noise
design motivates, replaying the base draw's noise instead of drawing fresh --
built and tested, but not wired in as the default while WISE is what's being
proven out. Routing both through one PartnerKernel protocol is what makes
picking between them, or adding a third (an Owen-sampling Pi, say, once
Gamma's cardinality profile is made pluggable) a caller choice rather than a
rewrite.

PairedCandidateSampler is built the way WitnessSampler is: against a fixed
pool/cardinality (here, sharing an existing CausalCandidateSampler's logits
directly, since both halves of every pair train the same parameter junta
does) with its matching rule -- Pi -- pre-specified at construction, not
re-chosen per call. Its methods decompose the way
WitnessSampler.sample(candidate_mask) takes the candidate sampler's output as
input: :meth:`~PairedCandidateSampler.sample_base` draws that output (a base
mask, biased toward including each row's own candidate) and also returns the
Gumbel noise that produced it, since Pi's common-random-numbers construction
needs the noise itself to replay, not just the resulting mask (unlike a
witness's reachability test, which only needs the mask values).
:meth:`~PairedCandidateSampler.sample_from` is the counterpart step: given
that output (mask and noise, from this sampler's own sample_base or reused
from elsewhere), produce Pi's partner. :meth:`~PairedCandidateSampler.sample`
just chains the two for the common case of drawing both halves fresh.

Both concrete PartnerKernels replay soft_topk's own supported mechanism
("Replay: poutine.condition(data={f'{name}_noise': g}) repeats one draw under
different logits") or decline to, and both apply the bias additively on top
of each row's own candidate's logit rather than replacing it, so gradient
reaches that logit exactly as it does for every other site:
d(logits[candidate] + noise + offset)/d(logits[candidate]) = 1 regardless of
offset. What the offset buys is a strong skew toward the labeled outcome, not
a guarantee -- an extreme draw of some other site's noise can still overturn
it, exactly as soft_topk's own pinning guidance describes. Downstream code
must read the realized mask, not assume the bias succeeded; a rare miss is
ordinary sampling noise, not a correctness bug.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Protocol

import pyro
import pyro.poutine as poutine
import torch
import torch.nn.functional as F

from hydra.samplers.candidates import CausalCandidateSampler
from hydra.samplers.soft import soft_topk

__all__ = ["PartnerKernel", "SharedNoisePartner", "IndependentPartner", "PairedCandidateSampler"]


def _row_offsets(sampler: CausalCandidateSampler, candidates: Sequence[str], bias: float) -> torch.Tensor:
    """``(len(candidates), C)``: row ``i`` is ``bias`` at ``candidates[i]``'s
    column, zero elsewhere. One vectorized one-hot call, no loop over rows'
    tensor data (building the small Python index list itself is not the kind
    of per-element loop this avoids -- the loop that matters, over the
    ``draws``/candidate batch, never happens)."""
    indices = torch.tensor([sampler.candidate_names.index(c) for c in candidates], device=sampler.logits.device)
    return bias * F.one_hot(indices, num_classes=len(sampler.candidate_names)).to(sampler.logits.dtype)


class PartnerKernel(Protocol):
    """Pi: produce the partner half of a batch of pairs, given the base
    draw's output.

    A kernel that wants the common-random-numbers variance reduction replays
    ``base_noise`` (:class:`SharedNoisePartner` does); one that doesn't want
    it, or is comparing against not wanting it, draws fresh noise instead
    (:class:`IndependentPartner` does). Both are valid instances of the same
    protocol, which is what makes the choice a caller-supplied argument
    rather than a fork in :class:`PairedCandidateSampler`.

    Called from inside an active ``pyro.plate`` over ``draws``; an
    implementation must not open a second plate of its own
    (:class:`IndependentPartner` calls ``soft_topk`` directly for this
    reason) or its batch dimension doubles up.
    """

    def __call__(
        self,
        sampler: CausalCandidateSampler,
        *,
        candidates: Sequence[str],
        base_noise: torch.Tensor,
        draws: int,
    ) -> dict[str, torch.Tensor]:
        """
        :param sampler: Same pool/cardinality/logits the base draw used.
        :param candidates: The sites the base draw included, one per row;
            this kernel excludes each row's own candidate (or otherwise
            treats it as the complementary case).
        :param base_noise: The base draw's realized Gumbel noise, shape
            ``(len(candidates), draws, len(sampler.candidate_names))``. A
            kernel is free to ignore this.
        :param draws: Pairs per candidate, matching the base draw's own.
        :return: ``{candidate_name: (len(candidates), draws) tensor}``, the
            same ``{0., 1.}``-valued, straight-through-gradient contract as
            :meth:`~hydra.samplers.candidates.CausalCandidateSampler.sample`.
        """
        ...


@dataclasses.dataclass(frozen=True)
class SharedNoisePartner:
    """The common-random-numbers variance-reduction kernel: replay the base
    draw's exact Gumbel noise with each row's own candidate biased down
    instead of up. Every other site's noise is identical to the base draw's,
    so the two masks correlate on everything but that row's candidate, and
    their difference carries less variance than an independent pair's would.

    This is *not* the workshop paper's own Pi -- eq. 8 there draws the
    partner from ``Gamma_k(. | i not in C u T)`` independently, stating
    explicitly that "the match is on size alone: C2 need share no members
    with C1." :class:`IndependentPartner` is that construction, faithfully.
    This kernel is the natural extension the newer shared-noise math this
    refactor is built around motivates, offered as an alternative Pi rather
    than a replacement for the paper's own.

    :param bias: Additive score offset, subtracted from each row's own
        candidate's logit. ``soft_topk``'s own guidance (roughly 4-15 for
        unit-scale scores) applies here for the same reason it does to the
        base draw's own bias: too small barely skews the draw, too large
        saturates the softmax toward vanishing gradient for every *other*
        site's competition.
    """

    bias: float = 8.0

    def __call__(
        self,
        sampler: CausalCandidateSampler,
        *,
        candidates: Sequence[str],
        base_noise: torch.Tensor,
        draws: int,
    ) -> dict[str, torch.Tensor]:
        offsets = _row_offsets(sampler, candidates, self.bias).unsqueeze(1)  # (rows, 1, C)
        logits = sampler.logits.expand(len(candidates), draws, -1) - offsets
        name = f"{sampler.name}_pi_shared_excluded"
        with poutine.condition(data={f"{name}_noise": base_noise}):
            excluded = soft_topk(name, logits, sampler.k, tau=sampler.tau, hard=True)
        return {site: excluded[..., i] for i, site in enumerate(sampler.candidate_names)}


@dataclasses.dataclass(frozen=True)
class IndependentPartner:
    """The workshop paper's own Pi (eq. 8): draws
    ``Gamma_k(. | i not in C u T)`` independently of the base draw -- each
    row's own candidate biased down, everything else drawn fresh, with no
    required overlap between the two halves ("C2 need share no members with
    C1"). Ignores ``base_noise`` entirely.

    Also serves as the no-sharing baseline against
    :class:`SharedNoisePartner`: "does the shared draw actually reduce
    variance" is a comparison between two :class:`PartnerKernel` instances
    rather than a rewrite.

    :param bias: Same role as :class:`SharedNoisePartner`'s.
    """

    bias: float = 8.0

    def __call__(
        self,
        sampler: CausalCandidateSampler,
        *,
        candidates: Sequence[str],
        base_noise: torch.Tensor,
        draws: int,
    ) -> dict[str, torch.Tensor]:
        offsets = _row_offsets(sampler, candidates, self.bias).unsqueeze(1)  # (rows, 1, C)
        logits = sampler.logits.expand(len(candidates), draws, -1) - offsets
        excluded = soft_topk(f"{sampler.name}_pi_independent_excluded", logits, sampler.k, tau=sampler.tau, hard=True)
        return {site: excluded[..., i] for i, site in enumerate(sampler.candidate_names)}


def _check_candidates(sampler: CausalCandidateSampler, candidates: Sequence[str]) -> None:
    if not candidates:
        raise ValueError("candidates must be non-empty")
    unknown = [c for c in candidates if c not in sampler.candidate_names]
    if unknown:
        raise ValueError(f"candidates must be members of the sampler's pool, got unknown entries {unknown}")


class PairedCandidateSampler(pyro.nn.PyroModule):
    """Pi, pre-specified at construction, wrapping one
    :class:`~hydra.samplers.candidates.CausalCandidateSampler`.

    Not a :class:`~pyro.nn.PyroModule` for its own parameters -- it holds
    none, ``bias`` and ``partner`` are plain config -- but for the same
    reason :class:`~hydra.samplers.witnesses.WitnessSampler` is: so that
    ``cand_sampler``'s parameters stay reachable through whatever module tree
    this gets attached to.

    :param cand_sampler: The sampler this pairs against. ``cand_sampler.logits``
        is what both halves of every pair train; this class never constructs
        its own logits.
    :param partner: The :class:`PartnerKernel` this instance always uses;
        :class:`IndependentPartner` (the workshop paper's own WISE Pi, eq. 8)
        by default. :class:`SharedNoisePartner` and any future kernel (an
        Owen-sampling Pi, say) plug into the same slot with no change here.
    :param bias: The base draw's own additive score offset (``+bias`` on
        each row's own candidate). Independent of whatever bias ``partner``
        applies to its own half.
    """

    def __init__(
        self,
        cand_sampler: CausalCandidateSampler,
        partner: PartnerKernel | None = None,
        *,
        bias: float = 8.0,
    ) -> None:
        super().__init__()
        self.cand_sampler = cand_sampler
        self.partner: PartnerKernel = partner if partner is not None else IndependentPartner()
        self.bias = bias

    def sample_base(self, draws: int, candidates: Sequence[str]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        r"""Draw the base half -- :math:`\Gamma_k(\cdot \mid i \in \mathbf C)`
        per row -- and capture the Gumbel noise that produced it, for
        :meth:`sample_from` (this instance's own, or a caller reusing it
        directly) to replay.

        :param draws: Pairs per candidate, ``draws >= 1``.
        :param candidates: The sites to put on trial, one row each. Every
            entry must be in ``cand_sampler.candidate_names``.
        :raises ValueError: if ``candidates`` is empty, any entry is not in
            the pool, or ``draws < 1``.
        :return: ``(base_masks, base_noise)``. ``base_masks`` is
            ``{candidate_name: (len(candidates), draws) tensor}``.
            ``base_noise`` has shape ``(len(candidates), draws,
            len(cand_sampler.candidate_names))``, ready to pass to
            :meth:`sample_from`.
        """
        _check_candidates(self.cand_sampler, candidates)
        if draws < 1:
            raise ValueError(f"draws must be at least 1, got {draws}")

        rows = len(candidates)
        offsets = _row_offsets(self.cand_sampler, candidates, self.bias).unsqueeze(1)  # (rows, 1, C)
        base_logits = self.cand_sampler.logits.expand(rows, draws, -1) + offsets
        name = f"{self.cand_sampler.name}_pi_base_included"
        with pyro.plate(f"{self.cand_sampler.name}_pi_draws", draws):
            with poutine.trace() as tr:
                included = soft_topk(name, base_logits, self.cand_sampler.k, tau=self.cand_sampler.tau, hard=True)
        base_noise = tr.trace.nodes[f"{name}_noise"]["value"]
        assert isinstance(base_noise, torch.Tensor)  # soft_topk's noise site is always a Gumbel draw

        base_masks = {site: included[..., i] for i, site in enumerate(self.cand_sampler.candidate_names)}
        return base_masks, base_noise

    def sample_from(self, base_noise: torch.Tensor, draws: int, candidates: Sequence[str]) -> dict[str, torch.Tensor]:
        """Given a base draw's output -- specifically the noise
        :meth:`sample_base` returns alongside its mask -- produce ``self.partner``'s
        half. The base mask itself isn't needed here: everything ``partner``
        needs to reconstruct or correlate against that draw is in the noise
        plus ``candidates``.

        :param base_noise: From :meth:`sample_base` (this instance's or
            another draw using the same ``cand_sampler``/``candidates``/``draws``
            shape).
        :param draws: Must match the shape ``base_noise`` was drawn at.
        :param candidates: Must match what produced ``base_noise``.
        :raises ValueError: if ``candidates`` is empty, any entry is not in
            the pool, or ``draws < 1``.
        :return: ``{candidate_name: (len(candidates), draws) tensor}``.
        """
        _check_candidates(self.cand_sampler, candidates)
        if draws < 1:
            raise ValueError(f"draws must be at least 1, got {draws}")
        with pyro.plate(f"{self.cand_sampler.name}_pi_draws", draws):
            return self.partner(self.cand_sampler, candidates=candidates, base_noise=base_noise, draws=draws)

    def sample(self, draws: int, candidates: Sequence[str]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Both halves, drawn fresh: :meth:`sample_base` then
        :meth:`sample_from` on its own output, under one shared ``pyro.plate``.

        :param draws: Pairs per candidate, ``draws >= 1``.
        :param candidates: The sites to put on trial, one row each.
        :raises ValueError: if ``candidates`` is empty, any entry is not in
            the pool, or ``draws < 1``.
        :return: ``(included, excluded)``, each ``{candidate_name:
            (len(candidates), draws) tensor}`` in
            ``cand_sampler.candidate_names`` order. Row ``i`` of every
            tensor is ``candidates[i]``'s pair.
        """
        _check_candidates(self.cand_sampler, candidates)
        if draws < 1:
            raise ValueError(f"draws must be at least 1, got {draws}")

        rows = len(candidates)
        offsets = _row_offsets(self.cand_sampler, candidates, self.bias).unsqueeze(1)  # (rows, 1, C)
        base_logits = self.cand_sampler.logits.expand(rows, draws, -1) + offsets
        name = f"{self.cand_sampler.name}_pi_base_included"
        with pyro.plate(f"{self.cand_sampler.name}_pi_draws", draws):
            with poutine.trace() as tr:
                included = soft_topk(name, base_logits, self.cand_sampler.k, tau=self.cand_sampler.tau, hard=True)
            base_noise = tr.trace.nodes[f"{name}_noise"]["value"]
            assert isinstance(base_noise, torch.Tensor)  # soft_topk's noise site is always a Gumbel draw
            excluded_masks = self.partner(self.cand_sampler, candidates=candidates, base_noise=base_noise, draws=draws)

        included_masks = {site: included[..., i] for i, site in enumerate(self.cand_sampler.candidate_names)}
        return included_masks, excluded_masks
