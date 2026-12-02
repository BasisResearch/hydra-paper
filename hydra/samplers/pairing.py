r"""Partner kernels :math:`\Pi` and a sampler of paired candidate draws.

For each candidate ``i``, :class:`PairedCandidateSampler` draws a base mask
biased to include ``i`` and a partner mask biased to exclude it, both of size
``k`` from one :class:`~hydra.samplers.candidates.CausalCandidateSampler`. A
:class:`PartnerKernel` draws the partner. The default,
:class:`IndependentPartner`, draws it independently of the base draw from
:math:`\Gamma_k(\cdot \mid i \notin C \cup T)` (the WISE partner
distribution). The two masks have the same size and need not share members.
:class:`SharedNoisePartner` replays the Gumbel noise of the base draw (common
random numbers).

Both halves shift the logit of ``i`` by an additive bias, up for the base and
down for the partner. The bias does not change the gradient with respect to
``logits[i]``. It makes the intended outcome likely, but an extreme noise draw
at another site can override it, and code downstream must read the realized
mask.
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
    """``(len(candidates), C)``: ``bias`` in row ``i`` at the column of ``candidates[i]``, zero elsewhere."""
    indices = torch.tensor([sampler.candidate_names.index(c) for c in candidates], device=sampler.logits.device)
    return bias * F.one_hot(indices, num_classes=len(sampler.candidate_names)).to(sampler.logits.dtype)


class PartnerKernel(Protocol):
    r"""Protocol for :math:`\Pi`: draw the partner half of a batch of pairs from the output of the base draw.

    :class:`SharedNoisePartner` replays ``base_noise``, and
    :class:`IndependentPartner` draws fresh noise.

    Callers invoke a kernel inside an active ``pyro.plate`` over ``draws``. A
    kernel must not open a plate of its own, or the batch dimension doubles.
    """

    def __call__(
        self,
        sampler: CausalCandidateSampler,
        *,
        candidates: Sequence[str],
        base_noise: torch.Tensor,
        draws: int,
    ) -> dict[str, torch.Tensor]:
        """Draw the partner masks.

        :param sampler: The sampler of the base draw.
        :param candidates: One site per row, included in the base draw. The kernel
            biases it out of the partner draw.
        :param base_noise: Gumbel noise of the base draw, shape
            ``(len(candidates), draws, len(sampler.candidate_names))``. A kernel may
            ignore it.
        :param draws: Pairs per candidate, as in the base draw.
        :return: ``{candidate_name: (len(candidates), draws) tensor}``, with
            ``{0., 1.}`` values and straight-through gradients, as from
            :meth:`~hydra.samplers.candidates.CausalCandidateSampler.sample`.
        """
        ...


@dataclasses.dataclass(frozen=True)
class SharedNoisePartner:
    """Partner kernel that replays the Gumbel noise of the base draw, with each row's candidate biased down.

    Every other site gets the same noise as in the base draw. The two masks are
    correlated everywhere except at the row's candidate, and their difference has
    lower variance than that of an independent pair. This is a common-random-numbers
    variant; the WISE partner is :class:`IndependentPartner`.

    :param bias: Amount subtracted from the logit of each row's candidate.
        Roughly 4-15 suits unit-scale logits. A small bias barely changes the
        draw; a large one saturates the softmax and shrinks the gradients of the
        other sites.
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
            excluded = soft_topk(name, logits, sampler.k, tau=sampler.tau)
        return {site: excluded[..., i] for i, site in enumerate(sampler.candidate_names)}


@dataclasses.dataclass(frozen=True)
class IndependentPartner:
    r"""Partner kernel that draws fresh noise, with each row's candidate biased down.

    It draws the WISE partner :math:`\Gamma_k(\cdot \mid i \notin C \cup T)`
    independently of the base draw. The two halves need not share members.
    It ignores ``base_noise`` and serves as the baseline for
    :class:`SharedNoisePartner`.

    :param bias: As for :class:`SharedNoisePartner`.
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
        excluded = soft_topk(f"{sampler.name}_pi_independent_excluded", logits, sampler.k, tau=sampler.tau)
        return {site: excluded[..., i] for i, site in enumerate(sampler.candidate_names)}


def _check_candidates(sampler: CausalCandidateSampler, candidates: Sequence[str]) -> None:
    if not candidates:
        raise ValueError("candidates must be non-empty")
    unknown = [c for c in candidates if c not in sampler.candidate_names]
    if unknown:
        raise ValueError(f"candidates must be members of the sampler's pool, got unknown entries {unknown}")


class PairedCandidateSampler(pyro.nn.PyroModule):
    r"""Draw paired candidate masks from one :class:`~hydra.samplers.candidates.CausalCandidateSampler`.

    The partner kernel :math:`\Pi` is fixed at construction. The class has no
    parameters of its own; it subclasses :class:`~pyro.nn.PyroModule` to keep the
    parameters of ``cand_sampler`` reachable from any module tree it joins.

    :param cand_sampler: Sampler whose ``logits`` both halves of every pair use.
    :param partner: :class:`PartnerKernel` for the partner half. Defaults to
        :class:`IndependentPartner`.
    :param bias: Amount added to the logit of each row's candidate in the base
        draw. Independent of the bias of ``partner``.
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
        r"""Draw the base half, :math:`\Gamma_k(\cdot \mid i \in \mathbf C)` per row, with its Gumbel noise.

        :param draws: Pairs per candidate, ``draws >= 1``.
        :param candidates: The sites to put on trial, one row each. Every
            entry must be in ``cand_sampler.candidate_names``.
        :raises ValueError: if ``candidates`` is empty, any entry is not in
            the pool, or ``draws < 1``.
        :return: ``(base_masks, base_noise)``. ``base_masks`` is
            ``{candidate_name: (len(candidates), draws) tensor}``.
            ``base_noise`` has shape ``(len(candidates), draws,
            len(cand_sampler.candidate_names))`` and goes to :meth:`sample_from`.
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
                included = soft_topk(name, base_logits, self.cand_sampler.k, tau=self.cand_sampler.tau)
        base_noise = tr.trace.nodes[f"{name}_noise"]["value"]
        assert isinstance(base_noise, torch.Tensor)  # soft_topk's noise site is always a Gumbel draw

        base_masks = {site: included[..., i] for i, site in enumerate(self.cand_sampler.candidate_names)}
        return base_masks, base_noise

    def sample_from(self, base_noise: torch.Tensor, draws: int, candidates: Sequence[str]) -> dict[str, torch.Tensor]:
        """Draw the partner half with ``self.partner``, given the noise of a base draw.

        :param base_noise: From :meth:`sample_base`, with the same
            ``cand_sampler``, ``candidates`` and ``draws``.
        :param draws: As in the base draw.
        :param candidates: As in the base draw.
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
        """Draw a base half and its partner under one ``pyro.plate``, as :meth:`sample_base` and :meth:`sample_from` do.

        :param draws: Pairs per candidate, ``draws >= 1``.
        :param candidates: The sites to put on trial, one row each.
        :raises ValueError: if ``candidates`` is empty, any entry is not in
            the pool, or ``draws < 1``.
        :return: ``(included, excluded)``, each ``{candidate_name:
            (len(candidates), draws) tensor}`` in
            ``cand_sampler.candidate_names`` order. Row ``i`` of every
            tensor is the pair for ``candidates[i]``.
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
                included = soft_topk(name, base_logits, self.cand_sampler.k, tau=self.cand_sampler.tau)
            base_noise = tr.trace.nodes[f"{name}_noise"]["value"]
            assert isinstance(base_noise, torch.Tensor)  # soft_topk's noise site is always a Gumbel draw
            excluded_masks = self.partner(self.cand_sampler, candidates=candidates, base_noise=base_noise, draws=draws)

        included_masks = {site: included[..., i] for i, site in enumerate(self.cand_sampler.candidate_names)}
        return included_masks, excluded_masks
