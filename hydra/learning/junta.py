"""Cardinality-annealed junta discovery on top of :class:`~hydra.pci.PCI`.

Most of GPT-2's 144 attention heads do nothing for any given task. A few carry
the effect. That few is the *junta*, and this module goes looking for it.

The search starts broad and narrows. It switches on many heads at once, watches
how much the objective moves, and learns one inclusion logit per head. Then it
lowers ``k``, the number of heads switched on together, and learns again. Heads
that stop earning their place fall away.

``k`` moves in steps. It holds one value long enough to learn something, then
moves to the next. The sequence of values is the ladder. One value is a
rung. The training done on a rung is a stage. So
``k_ladder=(32, 19, 10, 5, 3)`` runs five stages and ends with a junta of 3.
Every default narrows. A caller who wants to know what the narrowing
contributes can pass a flat or rising ladder instead.
"""

import contextlib
import dataclasses
import random
from collections.abc import Callable, Sequence
from typing import Literal

import torch
from loguru import logger
from pyro.optim.clipped_adam import ClippedAdam

from hydra.pci import PCI
from hydra.utils.io import SampleResult

E_MIN = 20  # evaluations a stage needs before its transition trigger means anything
MIN_STAGE_STEPS = 3  # shortest stage the trigger can read at all: its first step has no overlap
MIN_STAGES = 3
MAX_STAGES = 6  # past this, stages are too short to trigger and all end on the timeout
CLEAN_FRAC = 1.0  # fraction of epochs that are score-driven; 1.0 while regrowth stays deferred
OVERLAP_WINDOW = 10  # smallest top-n the stability signal is measured on


RngState = tuple[torch.Tensor, list[torch.Tensor] | None, torch.Tensor | None]


def _read_rng_state() -> RngState:
    """Torch's CPU state, plus every CUDA device's if CUDA is already up, plus
    mps's if the machine has it.

    Reading CUDA state on an uninitialized context would start one, so a
    CPU-only run pays nothing for that branch. mps has no equivalent
    initialized/uninitialized distinction to check.
    """
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    return torch.random.get_rng_state(), cuda, mps


def _write_rng_state(state: RngState) -> None:
    cpu, cuda, mps = state
    torch.random.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    if mps is not None:
        torch.mps.set_rng_state(mps)


def _seeded_rng_state(seed: int) -> RngState:
    """A fresh stream at ``seed``, taken without disturbing the ambient one."""
    outer = _read_rng_state()
    try:
        torch.manual_seed(seed)
        return _read_rng_state()
    finally:
        _write_rng_state(outer)


def _snapshot(t: torch.Tensor) -> torch.Tensor:
    """Store a tensor without storing what produced it.

    ``logits.grad`` is overwritten next step, and indicators carry a
    straight-through gradient, so a stored reference would pin its whole graph.
    A run stores two hundred of these.
    """
    return t.detach().cpu().clone()


def _leave_one_out(mask: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Remove a uniformly chosen active member per row, retaining the mask's gradient.

    The discrete removal choice is stopped-gradient. Like the parent top-k
    sampler, this is a straight-through surrogate, not an unbiased gradient
    of the discrete expected objective. The *value* is an unbiased estimate
    of the mean marginal contribution within each sampled set.
    """
    removed = torch.multinomial(mask.detach().cpu(), 1, generator=generator).squeeze(-1).to(mask.device)
    if bool(mask.detach().sum(dim=-1).eq(1).all()):
        # The empty set is constant, including at inactive mask entries whose
        # straight-through gradients would otherwise leak into the partner.
        return torch.zeros_like(mask), removed
    gate = torch.ones_like(mask).scatter(1, removed[:, None], 0.0)
    return mask * gate, removed


@dataclasses.dataclass(frozen=True, eq=False)
class StepRecord:
    """What one step did.

    A run is ~200 steps and fails quietly in two ways, by collapsing every draw
    onto one candidate or by never drawing most of them, so these fields are
    what makes either visible. The per-candidate ones all run over
    ``pci.candidates`` in order.
    """

    step_index: int
    stage_index: int
    k: int
    loss: float
    objective_mean: float
    logit_grad_norm: float
    set_overlap: float  # Jaccard against the previous step's top-k; nan on the first
    separation_margin: float  # k-th to (k+1)-th logit gap, over the active set's spread
    selection_mask: torch.Tensor  # (n_subsets, n_candidates), 1 where the candidate was active
    subset_score: torch.Tensor  # (n_subsets,) the raw measurement; everything else here derives from it
    objective: torch.Tensor  # (n_candidates,) mean over the subsets it was in, nan if none
    selection_log_prob: torch.Tensor  # (n_candidates,) after the update
    logit_grad: torch.Tensor  # (n_candidates,) before the update
    # Set on the one record a stage ended on, None elsewhere. Not derivable
    # from step counts: the last stage runs to the budget however it ended, a
    # stage earned on its ceiling step looks like a timeout, and a manual
    # advance leaves no trace in the counts at all.
    stage_end_reason: Literal["earned", "ceiling", "budget", "manual"] | None = None
    # (n_subsets, n_witnesses), 1 where that witness was pinned to its clean
    # value in that subset's world. A run conditions on this draw, so a score
    # read without it is an average over witness sets rather than the effect it
    # looks like. Columns run over `witness_names`; both are empty for a pci
    # built with `witnesses=[]`.
    witness_mask: torch.Tensor = dataclasses.field(default_factory=lambda: torch.zeros(0, 0))
    witness_names: tuple[str, ...] = ()
    # LOO diagnostics, per subset. `objective` remains a set-conditional
    # attribution; only rows that removed i directly measure i's LOO effect.
    # Plain defaults also let old pickles without these fields read as None.
    loo_removed: torch.Tensor | None = None
    included_score: torch.Tensor | None = None
    excluded_score: torch.Tensor | None = None

    @property
    def draws(self) -> torch.Tensor:
        """How many of this step's subsets each candidate appeared in.

        The denominator behind :attr:`objective`. One draw and six look alike
        without it."""
        return self.selection_mask.sum(dim=0)

    @property
    def pinned(self) -> torch.Tensor:
        """``(n_subsets,)`` witnesses pinned in each of this step's worlds.

        Under ``witness_mode="keep"`` this is ``witness_k`` wherever the world
        had that many eligible, and lower where it did not."""
        return self.witness_mask.sum(dim=-1)


@dataclasses.dataclass(frozen=True, eq=False)
class JuntaTrace:
    """Records stacked on a time axis, so a candidate's history is a column.

    Built from records once the run is done, so the data has one owner and a
    37-step run gives a 37-row trace.
    """

    step_index: torch.Tensor  # (n_steps,)
    stage_index: torch.Tensor
    k: torch.Tensor
    loss: torch.Tensor
    objective_mean: torch.Tensor
    logit_grad_norm: torch.Tensor
    set_overlap: torch.Tensor  # the transition trigger's stability signal
    separation_margin: torch.Tensor  # its separation signal
    selection_mask: torch.Tensor  # (n_steps, n_subsets, n_candidates)
    subset_score: torch.Tensor  # (n_steps, n_subsets)
    objective: torch.Tensor  # (n_steps, n_candidates)
    selection_log_prob: torch.Tensor
    logit_grad: torch.Tensor
    stage_end_reason: tuple[str | None, ...]  # strings do not stack into a tensor
    witness_mask: torch.Tensor  # (n_steps, n_subsets, n_witnesses)
    witness_names: tuple[str, ...]  # the column key for witness_mask
    loo_removed: torch.Tensor | None = None  # (n_steps, n_subsets), candidate indices
    included_score: torch.Tensor | None = None
    excluded_score: torch.Tensor | None = None

    @property
    def pinned(self) -> torch.Tensor:
        """``(n_steps, n_subsets)`` witnesses pinned in each world."""
        return self.witness_mask.sum(dim=-1)

    @property
    def draws(self) -> torch.Tensor:
        """``(n_steps, n_candidates)``. Cumulative-sum it for evidence per
        candidate so far."""
        return self.selection_mask.sum(dim=1)

    @property
    def coverage(self) -> torch.Tensor:
        """``(n_steps,)`` candidates drawn at least once by each step.

        The context for every ranking metric. Candidates nothing has drawn keep
        their starting logit, so they are tied with each other and any ordering
        among them comes from how the sort breaks ties."""
        return (self.draws.cumsum(0) > 0).sum(dim=1)

    @classmethod
    def from_records(cls, records: Sequence[StepRecord]) -> "JuntaTrace":
        if not records:
            raise ValueError("no records to stack")
        scalars = (
            "step_index",
            "stage_index",
            "k",
            "loss",
            "objective_mean",
            "logit_grad_norm",
            "set_overlap",
            "separation_margin",
        )
        vectors = (
            "selection_mask",
            "subset_score",
            "objective",
            "selection_log_prob",
            "logit_grad",
            "witness_mask",
        )
        names = {r.witness_names for r in records}
        if len(names) > 1:
            raise ValueError(f"records disagree on witness_names: {sorted(names)}")
        diagnostics: dict[str, torch.Tensor | None] = {}
        for name in ("loo_removed", "included_score", "excluded_score"):
            values = [getattr(r, name, None) for r in records]
            present = [v for v in values if v is not None]
            if present and len(present) != len(records):
                raise ValueError(f"records mix missing and present {name}")
            diagnostics[name] = torch.stack(present) if present else None
        return cls(
            **{name: torch.tensor([getattr(r, name) for r in records]) for name in scalars},
            **{name: torch.stack([getattr(r, name) for r in records]) for name in vectors},
            stage_end_reason=tuple(r.stage_end_reason for r in records),
            witness_names=names.pop(),
            loo_removed=diagnostics["loo_removed"],
            included_score=diagnostics["included_score"],
            excluded_score=diagnostics["excluded_score"],
        )


@dataclasses.dataclass(frozen=True)
class MeasurementStage:
    """Settings for a last rung that measures instead of training.

    Handed to :class:`JuntaLearner` as ``measurement``. It engages only when
    the ladder's last rung is 1; every other rung, and every run on a ladder
    that ends higher, trains exactly as it does without it.

    In that stage the covered set is the top-``M`` candidates by logit at
    stage entry, with ``M = S * T / min_draws`` for ``S`` subsets per step and
    ``T`` steps left (capped at the pool), so every covered candidate is scored
    on ``min_draws`` (or one more) steps' prompts. Each step draws ``S`` covered
    candidates flat, in balanced cycles, scores each as a single-candidate
    world with the run's own objective, and sets its logit to the running mean
    of its scores. No gradient runs, and once the stage has started no draw
    depends on the logits, so the draws cannot collapse. Uncovered candidates
    keep their pre-stage logit. The trained logit is then the ranking: a
    covered candidate's logit is its measured effect in the objective's units.

    ``min_draws`` is the one constant. Four puts the standard error of a
    measurement at half the gap between adjacent ranks 10 to 30 on
    Qwen3-1.7B; agreement with the exhaustive single-head grid stops
    improving past that.

    ``min_snr`` guards the stage against a task whose per-candidate effects
    sit inside its draw noise. The spread of the covered candidates' measured
    means over the standard error of one mean is 1 under noise alone; it read
    1.4 on GPT-2 arithmetic, where the stage's ordering was noise, and 7 to 28
    on every cell where the stage reproduced the grid. Below the threshold the
    covered logits go back to their pre-stage values and the run says so.
    """

    min_draws: int = 4
    min_snr: float = 3.0

    def __post_init__(self) -> None:
        if self.min_draws < 2:
            raise ValueError(f"min_draws ({self.min_draws}) must be at least 2: one draw carries no noise estimate")
        if self.min_snr < 0:
            raise ValueError(f"min_snr ({self.min_snr}) must be non-negative")


@dataclasses.dataclass(frozen=True, eq=False)
class MeasurementReport:
    """What the measurement stage did. Set on the learner once :meth:`JuntaLearner.fit` returns."""

    covered: torch.Tensor  # (M,) candidate indices, the top-M by logit at stage entry
    logits_at_entry: torch.Tensor  # (n_candidates,) before the stage touched them
    draws: torch.Tensor  # (n_candidates,) steps each candidate was measured in
    snr: float  # spread of the measured means over one mean's standard error
    reverted: bool  # snr fell below the threshold and the covered logits were restored


class JuntaLearner:
    """Trains ``pci``'s per-candidate inclusion logits, annealing ``k`` down the
    ladder.

    ``objective`` scores whatever ``pci.sample(..., base=base)`` returns for
    the configured ``base`` (a single :class:`~hydra.utils.io.SampleResult`
    for ``"factual"``/``"alternative"``, or a ``(factual, alternative)`` pair
    for ``"both"``), one number per candidate subset, and is maximized.
    What it measures is the caller's business.
    """

    def __init__(
        self,
        pci: PCI,
        objective: Callable[[SampleResult | tuple[SampleResult, SampleResult]], torch.Tensor],
        *,
        total_steps: int,
        k_ladder: Sequence[int],
        candidate_subsets_per_step: int = 8,
        prompts_per_step: int = 10,
        subset_chunk_size: int | None = None,
        witness_k: int | None = None,
        witness_k_ladder: Sequence[int] | None = None,
        witness_mode: Literal["drop", "keep"] | None = None,
        witness_gamma: Literal["uniform", "learned"] | Sequence[str] = "uniform",
        clip_norm: float = 10.0,
        seed: int | None = None,
        base: Literal["factual", "alternative", "both"] = "factual",
        measurement: MeasurementStage | None = None,
        contrast: Literal["set", "loo"] = "set",
    ) -> None:
        """:param base: Forwarded to each step's ``pci.sample(..., base=base)``.
            ``"factual"`` (the default) hands ``objective`` a single
            :class:`~hydra.utils.io.SampleResult`, as every existing caller
            expects. ``"both"`` hands it the ``(factual, alternative)`` pair
            ``pci.sample`` returns for that base, drawn from one shared forward
            pass, so an objective that combines both directions (e.g. NIE+PIE)
            can unpack it itself; ``objective`` decides how.
        :param total_steps: The step budget ``T``. The stage count derives
            from it, so changing it leaves the curriculum calibrated.
        :param k_ladder: Cardinalities to visit, in the order they are visited.
            Consecutive duplicates are dropped. The first rung must equal
            ``pci``'s ``k``, which is fixed at its construction. Descending
            rungs are the shape every default produces. Flat and ascending
            ladders run too, and :mod:`hydra.evaluation.nie_witness` uses both
            as controls on what the annealing contributes.
        :param candidate_subsets_per_step: How many candidate subsets each step
            draws, each a set of ``k`` sites (``PCI``'s ``n_worlds``). Prefer
            8-16 with more steps over a large value with few.
        :param prompts_per_step: ``(i_s, i_n)`` pairs scored each step, shared
            by every subset in it. Sharing is deliberate: scoring subsets on
            common prompts keeps prompt variance out of the comparison.
            Successive steps take successive slices of one shuffled pass through
            the harvested pool, so over a pass every pair is scored equally
            often; drawing each step's pairs independently would leave some
            unseen and repeat others, which lands unevenly on a pool whose
            per-pair error is itself uneven.
        :param subset_chunk_size: How many of the step's subsets to score
            before running ``backward()`` on them. ``None`` (the default)
            scores them all at once. This number sets peak memory, independent
            of ``candidate_subsets_per_step``, so it lets a step be wider than
            the device can hold in one graph: the gradient
            accumulates into the same logits either way, and the update at the
            end of the step is the one the unchunked version would have made.
            The cost is wall clock, roughly linear in the chunk count.
        :param witness_k: How many witnesses each world pins, read as
            :class:`~hydra.samplers.witnesses.WitnessSampler`'s ``k`` under
            ``witness_mode``. ``None`` keeps whatever ``pci`` was built with.
            The pool itself stays a ``PCI`` argument: it decides which sites
            ``harvest()`` records, so moving it means harvesting again.
        :param witness_k_ladder: One witness cardinality per candidate rung,
            applied as the stages advance. ``None`` holds ``witness_k`` for the
            whole run.

            Falling rungs are the shape that measures well, against the
            falling candidate ladder: hold nearly everything eligible while the
            candidate sets are wide, and less once they are narrow. Rising
            rungs read plausibly (screen coarsely first, resolve concealment
            among the finalists later) and lose. Starting a rising ladder at 0
            loses badly, because the widest stage is also the longest and it
            then trains on unwitnessed NIE, which is the weakest signal
            available.

            None of these reliably beats a single fixed cardinality on a
            30-step run, so use this to control the schedule and expect no
            free gain from it. On IOI over five seeds, falling rungs gave a
            cast mean rank of 27.0 against 32.0 for a fixed half-pool, inside
            the paired spread, with a steadier count of known heads recovered.

            Each rung is clamped to the witness pool, so the last rung may be
            given the pool size to pin whatever a world reaches.
        :param witness_mode: ``"drop"`` or ``"keep"``, as on the sampler.
            ``None`` keeps ``pci``'s.
        :param witness_gamma: Which distribution over witness sets a run draws
            from. ``"uniform"`` leaves the witness logits at their starting
            value and out of the optimizer, so every eligible set of the right
            size is equally likely. ``"learned"`` puts them in the same
            optimizer as the candidate logits, at the same rate: pinning is the
            high-logit end, so ascent moves toward pinning whatever raises the
            objective. A sequence of site names is a point mass on that set,
            written as a finite offset on those logits and left frozen; it
            needs ``witness_mode="keep"`` and takes ``witness_k`` from the
            sequence's length unless told otherwise. Everything outside the
            sequence stops being reachable, so a world pins that set and
            nothing else; a world reaching only part of it pins that part, and
            :attr:`StepRecord.witness_mask` says which.

            ``"learned"`` trains whatever ``pci``'s sampler exposes through
            ``witness_parameters()``, so a
            :class:`~hydra.samplers.witnesses.ConditionalWitnessSampler` trains
            its embeddings through the same argument that trains a plain
            sampler's one vector.
        :param clip_norm: Bound on each gradient element, applied by
            :class:`~pyro.optim.clipped_adam.ClippedAdam` before the update.
            The name comes from pyro; the operation is an element-wise clamp to
            ``[-clip_norm, clip_norm]``, so it bounds no vector norm.
            :attr:`StepRecord.logit_grad` is captured before the clamp, which is
            the distribution to calibrate this against.
        :param seed: Fixes the whole run: the prompt schedule, and the stream
            the Gumbel noise behind each subset draw comes off. Two learners
            built with one seed and stepped the same number of times see the
            same prompts and draw the same subsets, which lets two
            configurations be compared on one shared set of draws, not on the
            difference between two separately drawn ones. The stream is the
            learner's own, so whatever else the caller draws from the ambient
            RNG neither perturbs a run nor is perturbed by one.
        :param measurement: Run the last rung as a :class:`MeasurementStage`
            when that rung is 1. ``None`` trains every rung. A ladder ending
            above 1 has no single-candidate stage to measure in, so the
            request is logged and the run trains as if it were ``None``. The
            stage needs ``min_draws`` steps at the least, and the last rung is
            guaranteed only :attr:`stage_ceiling`, so a budget too small for
            that is rejected here. So is a one-rung ladder: the covered set is
            the top of the logits at stage entry, and nothing has ranked them.
            :attr:`measurement_report` says afterwards what the stage did.
        :param contrast: ``"set"`` maximizes the supplied set objective as
            before. ``"loo"`` maximizes its difference against the same set
            with one uniformly sampled member removed, on identical prompts
            and witnesses. This estimates E[mean_i(F(C,T)-F(C-i,T))], weighting
            sites by their inclusion probabilities rather than uniformly.
            Both evaluations carry gradients, except the constant empty
            partner at k=1. Removal uses a separate RNG and a stopped-gradient
            choice; the resulting straight-through gradient is biased.
            LOO cannot be combined with a measurement stage.
        """
        if contrast not in ("set", "loo"):
            raise ValueError(f"contrast must be 'set' or 'loo', got {contrast!r}")
        if contrast == "loo" and measurement is not None:
            raise ValueError("LOO contrast cannot be combined with a measurement stage")
        k_ladder = _dedupe(k_ladder)
        fitted = fit_ladder_to_budget(k_ladder, total_steps)
        if fitted != k_ladder:
            logger.warning(
                "k_ladder {} needs {} steps to give every rung the {} it takes to read a transition; "
                "at total_steps={} it runs as {}",
                k_ladder,
                len(k_ladder) * MIN_STAGE_STEPS,
                MIN_STAGE_STEPS,
                total_steps,
                fitted,
            )
        k_ladder = fitted
        check_config(pci, total_steps, k_ladder)
        n_pairs = pci.llm_sampler.n_pairs
        if not 1 <= prompts_per_step <= n_pairs:
            raise ValueError(f"prompts_per_step ({prompts_per_step}) must be between 1 and n_pairs ({n_pairs})")
        if subset_chunk_size is not None and not 1 <= subset_chunk_size <= candidate_subsets_per_step:
            raise ValueError(
                f"subset_chunk_size ({subset_chunk_size}) must be between 1 and "
                f"candidate_subsets_per_step ({candidate_subsets_per_step})"
            )
        self.pci = pci
        self.objective = objective
        self.base = base
        self.contrast = contrast
        self.total_steps = total_steps
        self.candidate_subsets_per_step = candidate_subsets_per_step
        self.prompts_per_step = prompts_per_step
        self.subset_chunk_size = subset_chunk_size or candidate_subsets_per_step
        self.seed = seed
        self._k_ladder = k_ladder
        self._stage = 0
        self._step = 0
        self._previous_support: list[int] | None = None
        self._pair_rng = torch.Generator()
        # A fresh Generator's default seed is a constant, so seed=None would
        # otherwise repeat one prompt order across runs. The fallback comes from
        # `random`, since drawing from torch would leave construction visible in
        # the ambient RNG.
        resolved_seed = seed if seed is not None else random.getrandbits(63)
        self._pair_rng.manual_seed(resolved_seed)
        # Offset so the subsets do not run off the same stream as the prompts.
        self._subset_rng = _seeded_rng_state(resolved_seed + 1)
        self._pair_schedule: list[int] = []
        self.measurement = measurement
        self.measurement_report: MeasurementReport | None = None
        self._measured: list[torch.Tensor] = []  # one (n_candidates,) row per measurement step, nan where undrawn
        self._covered: torch.Tensor | None = None
        self._logits_at_entry: torch.Tensor | None = None
        self._draws: torch.Tensor | None = None
        self._draw_queue = torch.empty(0, dtype=torch.long)
        self._draw_rng = torch.Generator().manual_seed(resolved_seed + 2)
        self._loo_rng = torch.Generator().manual_seed(resolved_seed + 3)
        if measurement is not None:
            if k_ladder[-1] != 1:
                logger.warning(
                    "a measurement stage was requested, but the ladder {} ends at k={}: every rung trains",
                    k_ladder,
                    k_ladder[-1],
                )
            elif len(k_ladder) < 2:
                raise ValueError(
                    "the measurement stage covers the top candidates by logit, which a one-rung ladder never ranks"
                )
            elif total_steps // len(k_ladder) < measurement.min_draws:
                raise ValueError(
                    f"the last rung is guaranteed {total_steps // len(k_ladder)} steps; the measurement stage "
                    f"needs at least min_draws={measurement.min_draws} to draw every covered candidate that often"
                )
        beta_1, beta_2 = derive_betas(total_steps)
        self._witness_k_ladder = self._resolve_witness_ladder(witness_k_ladder)
        self.optimizer = ClippedAdam(
            [self.logits, *self._configure_witnesses(witness_k, witness_mode, witness_gamma)],
            lr=derive_lr(total_steps),
            betas=(beta_1, beta_2),
            clip_norm=clip_norm,
        )
        # After _configure_witnesses, which sets the sampler from witness_k:
        # the ladder's first rung is what stage 0 actually runs at.
        self._apply_witness_rung()

    @classmethod
    def annealed(
        cls,
        pci: PCI,
        objective: Callable[[SampleResult | tuple[SampleResult, SampleResult]], torch.Tensor],
        *,
        total_steps: int,
        k_init: int,
        k_final: int,
        candidate_subsets_per_step: int = 8,
        prompts_per_step: int = 10,
        subset_chunk_size: int | None = None,
        witness_k: int | None = None,
        witness_k_ladder: Sequence[int] | None = None,
        witness_mode: Literal["drop", "keep"] | None = None,
        witness_gamma: Literal["uniform", "learned"] | Sequence[str] = "uniform",
        clip_norm: float = 10.0,
        seed: int | None = None,
        base: Literal["factual", "alternative", "both"] = "factual",
        measurement: MeasurementStage | None = None,
    ) -> "JuntaLearner":
        """Derive the ladder from its endpoints and the step budget, then build.

        The stage count and the decay shape both come from ``total_steps``. To
        choose the shape yourself, pass ``k_ladder`` to :class:`JuntaLearner`.
        """
        return cls(
            pci,
            objective,
            total_steps=total_steps,
            k_ladder=derive_k_ladder(k_init, k_final, derive_n_stages(total_steps)),
            candidate_subsets_per_step=candidate_subsets_per_step,
            prompts_per_step=prompts_per_step,
            subset_chunk_size=subset_chunk_size,
            witness_k=witness_k,
            witness_k_ladder=witness_k_ladder,
            witness_mode=witness_mode,
            witness_gamma=witness_gamma,
            clip_norm=clip_norm,
            seed=seed,
            base=base,
            measurement=measurement,
        )

    @property
    def k_ladder(self) -> tuple[int, ...]:
        """The whole schedule. Stages advance by moving :attr:`stage`, so this
        never changes."""
        return self._k_ladder

    @property
    def n_stages(self) -> int:
        return len(self._k_ladder)

    @property
    def stage(self) -> int:
        return self._stage

    @property
    def k(self) -> int:
        """Cardinality of the current stage."""
        return self._k_ladder[self._stage]

    @property
    def stage_ceiling(self) -> int:
        """Most steps a stage may run before it advances regardless.

        A stage that settles earlier ends earlier, and the last rung absorbs
        whatever the earlier ones left behind.
        """
        return self.total_steps // self.n_stages

    @property
    def candidates(self) -> list[str]:
        return list(self.pci.candidates)

    @property
    def witnesses(self) -> list[str]:
        """``pci``'s witness pool as pyro site names, the column key for
        :attr:`StepRecord.witness_mask`. Empty when ``pci`` has no witnesses.

        Parallel to ``pci.witness_sampler.witness_names``, which indexes that
        sampler's logits: ``PCI`` builds one from the other in order."""
        return list(self.pci.query.witnesses)

    @property
    def witness_k_ladder(self) -> tuple[int, ...] | None:
        """Witness cardinality per candidate rung, or None for a fixed one."""
        return self._witness_k_ladder

    def _resolve_witness_ladder(self, ladder: Sequence[int] | None) -> tuple[int, ...] | None:
        """Check the ladder against the candidate ladder and clamp to the pool."""
        if ladder is None:
            return None
        ladder = tuple(ladder)
        if self.pci.witness_sampler is None:
            raise ValueError("pci was built with witnesses=[]; there is no cardinality to anneal")
        if len(ladder) != self.n_stages:
            raise ValueError(
                f"witness_k_ladder needs one rung per candidate rung: "
                f"got {len(ladder)} against k_ladder {self._k_ladder}"
            )
        if any(rung < 0 for rung in ladder):
            raise ValueError(f"witness_k_ladder rungs must be non-negative, got {ladder}")
        pool = len(self.pci.witness_sampler.witness_names)
        clamped = tuple(min(rung, pool) for rung in ladder)
        if clamped != ladder:
            logger.warning("witness_k_ladder {} clamped to the {}-site witness pool as {}", ladder, pool, clamped)
        return clamped

    def _apply_witness_rung(self) -> None:
        sampler = self.pci.witness_sampler
        if self._witness_k_ladder is not None and sampler is not None:
            sampler.k = self._witness_k_ladder[self._stage]

    def _configure_witnesses(
        self,
        witness_k: int | None,
        witness_mode: Literal["drop", "keep"] | None,
        witness_gamma: Literal["uniform", "learned"] | Sequence[str],
    ) -> list[torch.nn.Parameter]:
        """Apply the witness settings to ``pci``'s sampler, and return the
        parameters the optimizer should train alongside the candidate
        logits."""
        fixed = None if isinstance(witness_gamma, str) else list(witness_gamma)
        if fixed is None and witness_gamma not in ("uniform", "learned"):
            raise ValueError(
                f"witness_gamma must be 'uniform', 'learned' or a sequence of witness names, got {witness_gamma!r}"
            )

        sampler = self.pci.witness_sampler
        if sampler is None:
            if witness_k is not None or witness_mode is not None or witness_gamma != "uniform":
                raise ValueError(
                    "pci was built with witnesses=[] and has no witness pool to configure; "
                    "pass a pool to PCI to use witness_k/witness_mode/witness_gamma"
                )
            return []

        if witness_mode is not None:
            sampler.mode = witness_mode
        if fixed is not None:
            if sampler.mode != "keep":
                raise ValueError(f"a fixed witness_gamma needs witness_mode='keep', got {sampler.mode!r}")
            witness_k = len(fixed) if witness_k is None else witness_k
        if witness_k is not None:
            if not 0 <= witness_k <= len(sampler.witness_names):
                raise ValueError(
                    f"witness_k must satisfy 0 <= witness_k <= {len(sampler.witness_names)}, got {witness_k}"
                )
            sampler.k = witness_k

        if fixed is not None:
            unknown = sorted(set(fixed) - set(self.witnesses))
            if unknown:
                raise ValueError(f"witness_gamma names sites outside pci's witness pool: {unknown}")
            # This fixes the set through reachability: a logit offset large
            # enough to win every Gumbel round is also large enough to hit
            # soft_topk's suppression ceiling, and it leaves a tail of draws
            # that pin something else. An unreachable witness is never
            # eligible, so the set is exact.
            keep = torch.zeros_like(sampler.downstream_indicator[0])
            keep[[self.witnesses.index(name) for name in fixed]] = True
            sampler.downstream_indicator &= keep

        if witness_gamma != "learned":
            return []
        if sampler.k == 0:
            logger.warning(
                "witness_gamma='learned' with witness_k=0: no world pins anything, so the witness "
                "parameters have no path to the objective and the run trains the candidate logits alone"
            )
        return sampler.witness_parameters()

    @property
    def logits(self) -> torch.nn.Parameter:
        """``pci``'s causal candidate inclusion logits"""
        return self.pci.cand_sampler.logits

    def support(self, k: int | None = None) -> list[str]:
        """The ``k`` candidates with the highest inclusion logits, best first.

        Logits are continuous. The junta is a set. This is the readout between
        them. ``k`` defaults to the current stage's cardinality, giving the set
        the sampler draws from now.
        """
        names = self.candidates
        k = self.k if k is None else k
        if not 1 <= k <= len(names):
            raise ValueError(f"k ({k}) out of range for {len(names)} candidates")
        return [names[i] for i in torch.topk(self.logits.detach(), k).indices.tolist()]

    def _next_pairs(self) -> list[int]:
        """The next ``prompts_per_step`` pairs off a shuffled pass through the
        pool, refilled with a fresh permutation once the pass runs out.

        A step straddles two passes when the pool does not divide evenly, which
        keeps every pair's count equal within a pass, so no remainder is
        stranded. A straddle must not hand back the same pair twice, though:
        :class:`~hydra.utils.io.SampleResult` rejects a world whose row repeats
        an index, and a run that hits one dies mid-training. So a pair already
        in this step is stepped over and left where it is, to be taken by the
        next one. Coverage is unaffected: nothing is dropped, only deferred.

        This never fired until a task arrived whose pool did not divide evenly:
        IOI, SVA and induction all yield 70 train pairs against a step of 10,
        while arithmetic's modal-length filter left 55.

        :raises ValueError: if the pool is smaller than one step, so distinct
            pairs cannot be drawn at all.
        """
        n_pairs = self.pci.llm_sampler.n_pairs
        if n_pairs < self.prompts_per_step:
            raise ValueError(
                f"prompts_per_step ({self.prompts_per_step}) exceeds the harvested pool ({n_pairs}), "
                "so a step cannot draw distinct pairs"
            )
        taken: list[int] = []
        while len(taken) < self.prompts_per_step:
            if not self._pair_schedule:
                self._pair_schedule.extend(torch.randperm(n_pairs, generator=self._pair_rng).tolist())
            position = next((i for i, pair in enumerate(self._pair_schedule) if pair not in taken), None)
            if position is None:  # every pair left in this pass is already in this step
                self._pair_schedule.extend(torch.randperm(n_pairs, generator=self._pair_rng).tolist())
                continue
            taken.append(self._pair_schedule.pop(position))
        return taken

    @contextlib.contextmanager
    def _own_rng(self):
        """Draw on the learner's stream, then leave the ambient one as found.

        The advanced state is what gets stored back, so successive steps draw
        successive subsets. Restoring the entry state instead would pin every
        step to one draw, which is the failure ``reseed=False`` exists to avoid.
        """
        outer = _read_rng_state()
        _write_rng_state(self._subset_rng)
        try:
            yield
        finally:
            self._subset_rng = _read_rng_state()
            _write_rng_state(outer)

    def step(self) -> StepRecord:
        """Draw subsets, score them, and move the logits once.

        ``reseed=False`` because ``pci``'s seed would otherwise redraw the same
        subsets every step, and the run would learn from one draw repeated.
        :attr:`_subset_rng` carries the stream forward instead, so the draws
        differ step to step and repeat run to run.

        Every chunk scores the same pairs, so which subset a chunk landed in
        never enters the comparison between them.
        """
        pairs = self._next_pairs()
        self.optimizer.zero_grad(set_to_none=True)

        chunk_masks: list[torch.Tensor] = []
        chunk_scores: list[torch.Tensor] = []
        chunk_witness: list[torch.Tensor] = []
        chunk_removed: list[torch.Tensor] = []
        chunk_included: list[torch.Tensor] = []
        chunk_excluded: list[torch.Tensor] = []
        witnesses = self.witnesses
        drawn = 0
        while drawn < self.candidate_subsets_per_step:
            n_worlds = min(self.subset_chunk_size, self.candidate_subsets_per_step - drawn)
            with self._own_rng():
                result = self.pci.sample(
                    n_worlds=n_worlds,
                    world_batch_size=n_worlds,
                    pair_indices=pairs,
                    base=self.base,
                    reseed=False,
                    enable_grad=True,
                )
            scores = self.objective(result)
            bookkept = result[0] if isinstance(result, tuple) else result
            if self.contrast == "loo":
                mask = torch.stack([bookkept.candidate_indicators[name] for name in self.candidates], dim=-1)
                partner_mask, removed = _leave_one_out(mask, self._loo_rng)
                with self._own_rng():
                    partner = self.pci.sample(
                        n_worlds=n_worlds,
                        pair_indices=pairs,
                        base=self.base,
                        reseed=False,
                        enable_grad=self.k > 1,
                        candidate_masks={name: partner_mask[:, i] for i, name in enumerate(self.candidates)},
                        witness_masks=bookkept.witness_indicators,
                    )
                excluded = self.objective(partner)
                chunk_removed.append(_snapshot(removed))
                chunk_included.append(_snapshot(scores))
                chunk_excluded.append(_snapshot(excluded))
                scores = scores - excluded
            # Summed and divided by the whole step's count, so the chunks add
            # up to the mean over every subset at any mix of chunk sizes.
            (-scores.sum() / self.candidate_subsets_per_step).backward()
            # base="both" hands the objective a (factual, alternative) pair;
            # both halves share one draw's masks, so either indexes the same
            # indicators/witnesses for this step's bookkeeping.
            chunk_masks.append(
                _snapshot(torch.stack([bookkept.candidate_indicators[name] for name in self.candidates], dim=-1))
            )
            chunk_scores.append(_snapshot(scores))
            chunk_witness.append(
                _snapshot(torch.stack([bookkept.witness_indicators[name] for name in witnesses], dim=-1))
                if witnesses
                else torch.zeros(n_worlds, 0)
            )
            drawn += n_worlds

        logit_grad = _snapshot(self.logits.grad) if self.logits.grad is not None else torch.zeros_like(self.logits)
        self.optimizer.step()
        self._step += 1

        # Overlap on at least 10, whatever k is. At k=1 a one-element set makes
        # Jaccard binary, which reports whether the leader moved and nothing
        # about whether the ranking has settled.
        window = max(self.k, min(OVERLAP_WINDOW, len(self.candidates)))
        current_support = torch.topk(self.logits.detach(), window).indices.tolist()
        set_overlap = jaccard_overlap(current_support, self._previous_support)
        self._previous_support = current_support

        selection_mask = torch.cat(chunk_masks)
        subset_score = torch.cat(chunk_scores)
        return StepRecord(
            step_index=self._step,
            stage_index=self._stage,
            k=self.k,
            loss=-subset_score.mean().item(),
            objective_mean=subset_score.mean().item(),
            logit_grad_norm=logit_grad.norm().item(),
            set_overlap=set_overlap,
            separation_margin=separation_margin(self.logits.detach(), self.k),
            selection_mask=selection_mask,
            subset_score=subset_score,
            objective=self._attribute(selection_mask, subset_score),
            selection_log_prob=_snapshot(torch.log_softmax(self.logits, dim=-1)),
            logit_grad=logit_grad,
            witness_mask=torch.cat(chunk_witness),
            witness_names=tuple(witnesses),
            loo_removed=torch.cat(chunk_removed) if chunk_removed else None,
            included_score=torch.cat(chunk_included) if chunk_included else None,
            excluded_score=torch.cat(chunk_excluded) if chunk_excluded else None,
        )

    def advance_stage(self, reason: str = "manual") -> int | None:
        """Move to the next rung. Returns the new ``k``, or None at the end of
        the ladder."""
        if self._stage + 1 >= self.n_stages:
            return None
        self._stage += 1
        self.pci.cand_sampler.k = self.k
        self._apply_witness_rung()
        # Jaccard across the boundary would compare sets of different size and
        # read as instability, so the next step starts fresh.
        self._previous_support = None
        return self.k

    @property
    def measuring(self) -> bool:
        """Whether the current stage is the measurement stage: the last rung,
        at k=1, on a run that asked for one."""
        return self.measurement is not None and self._stage == self.n_stages - 1 and self.k == 1

    def _enter_measurement(self, measurement: MeasurementStage) -> None:
        """Cover as many candidates as the steps left can each measure ``min_draws`` times."""
        logits = self.logits.detach()
        remaining = self.total_steps - self._step
        coverage = min(len(self.candidates), self.candidate_subsets_per_step * remaining // measurement.min_draws)
        self._logits_at_entry = logits.clone()
        self._covered = logits.topk(coverage).indices.cpu()
        self._draws = torch.zeros_like(logits)
        logger.info(
            "measurement stage: {} steps of {} single-candidate worlds cover the top {} of {} candidates",
            remaining,
            self.candidate_subsets_per_step,
            coverage,
            len(self.candidates),
        )

    def _next_pick(self, n_worlds: int) -> torch.Tensor:
        """``(n_worlds,)`` covered indices off a queue of permutations of the
        covered set, so every covered candidate's draw count is the floor or
        the ceiling of the stage's mean. A candidate already in this step's
        pick goes to the back of the cycle that refills the queue, so a cycle
        boundary inside a step repeats nothing it does not have to. The
        constructor's ceiling check keeps the covered set at least a step wide,
        so the loop refills at most once per call; a second pass would only
        run for a covered set smaller than a step."""
        assert self._covered is not None
        pick = self._draw_queue[:n_worlds]
        self._draw_queue = self._draw_queue[n_worlds:]
        while pick.numel() < n_worlds:
            cycle = self._covered[torch.randperm(self._covered.numel(), generator=self._draw_rng)]
            repeated = torch.isin(cycle, pick)
            cycle = torch.cat([cycle[~repeated], cycle[repeated]])
            need = n_worlds - pick.numel()
            pick = torch.cat([pick, cycle[:need]])
            self._draw_queue = cycle[need:]
        return pick

    def measure_step(self) -> StepRecord:
        """One measurement step: score ``candidate_subsets_per_step`` covered
        candidates alone, on this step's prompts, and fold each score into its
        candidate's running mean.

        Recorded like a training step so the trace keeps one row per step:
        ``objective`` holds this step's measurements, ``logit_grad`` is zero
        because nothing was backpropagated, and ``selection_log_prob`` reads the
        logits after the means moved. A candidate drawn twice in one step (only
        when the covered set is smaller than a step) scores the same prompts
        twice and counts once.
        """
        if self.measurement is None or not self.measuring:
            raise ValueError("measure_step runs on the last rung at k=1 of a learner built with a MeasurementStage")
        if self._covered is None:
            self._enter_measurement(self.measurement)
        assert self._draws is not None
        pairs = self._next_pairs()
        names = self.candidates
        witnesses = self.witnesses
        n_worlds = self.candidate_subsets_per_step
        pick = self._next_pick(n_worlds)
        mask = torch.zeros(n_worlds, len(names))
        mask[torch.arange(n_worlds), pick] = 1.0
        masks = {name: mask[:, i] for i, name in enumerate(names)}
        with self._own_rng(), torch.no_grad():
            result = self.pci.sample(
                n_worlds=n_worlds,
                world_batch_size=self.subset_chunk_size,
                pair_indices=pairs,
                base=self.base,
                reseed=False,
                enable_grad=False,
                candidate_masks=masks,
            )
            scores = self.objective(result)
        bookkept = result[0] if isinstance(result, tuple) else result
        selection_mask = _snapshot(torch.stack([bookkept.candidate_indicators[name] for name in names], dim=-1))
        subset_score = _snapshot(scores)
        measured = self._attribute(selection_mask, subset_score)
        drawn = measured.isnan().logical_not().to(self.logits.device)
        with torch.no_grad():
            self._draws[drawn] += 1
            self.logits[drawn] += (measured.to(self.logits)[drawn] - self.logits[drawn]) / self._draws[drawn]
        self._measured.append(measured)
        self._step += 1

        window = max(self.k, min(OVERLAP_WINDOW, len(names)))
        current_support = torch.topk(self.logits.detach(), window).indices.tolist()
        set_overlap = jaccard_overlap(current_support, self._previous_support)
        self._previous_support = current_support
        return StepRecord(
            step_index=self._step,
            stage_index=self._stage,
            k=self.k,
            loss=-subset_score.mean().item(),
            objective_mean=subset_score.mean().item(),
            logit_grad_norm=0.0,
            set_overlap=set_overlap,
            separation_margin=separation_margin(self.logits.detach(), self.k),
            selection_mask=selection_mask,
            subset_score=subset_score,
            objective=measured,
            selection_log_prob=_snapshot(torch.log_softmax(self.logits, dim=-1)),
            logit_grad=torch.zeros(len(names)),
            witness_mask=_snapshot(torch.stack([bookkept.witness_indicators[name] for name in witnesses], dim=-1))
            if witnesses
            else torch.zeros(n_worlds, 0),
            witness_names=tuple(witnesses),
        )

    def signal_to_noise(self) -> float:
        """Spread of the measured means over the standard error of one mean.

        The standard error is the pooled within-candidate sd of the stage's
        measurements (over candidates measured twice or more) divided by the
        square root of the median draw count. Draw noise alone gives 1, and the
        stage can only order candidates whose gaps exceed the standard error,
        so a ranking needs the spread well above it. ``nan`` before the stage
        has measured anything twice.
        """
        if not self._measured:
            return float("nan")
        measured = torch.stack(self._measured).double()
        n = measured.isnan().logical_not().sum(dim=0)
        mean = measured.nanmean(dim=0)
        multi, drawn = n >= 2, n >= 1
        if not multi.any() or drawn.sum() < 2:
            return float("nan")
        pooled_var = ((measured - mean) ** 2).nansum(dim=0)[multi].sum() / (n[multi] - 1).sum()
        standard_error = (pooled_var / n[drawn].double().median()).sqrt()
        return float(mean[drawn].std() / standard_error.clamp_min(1e-12))

    def _finish_measurement(self, records: Sequence[StepRecord]) -> StepRecord:
        """Apply the guard, write the report, and hand back the last record
        with every field that reads the logits re-read after the guard, so
        that ``trace.selection_log_prob[-1]`` is the ranking either way.

        The guard fails closed: an undefined ratio (too few candidates
        measured, or a nan score) reverts, since ``nan`` compares false
        against everything and the stage then has no evidence to stand on.
        """
        assert self.measurement is not None and self._covered is not None
        assert self._logits_at_entry is not None and self._draws is not None
        snr = self.signal_to_noise()
        reverted = not snr >= self.measurement.min_snr
        if reverted:
            logger.warning(
                "measurement stage: the measured means spread {:.1f} standard errors, under {}; "
                "the {} covered candidates keep their pre-stage logits",
                snr,
                self.measurement.min_snr,
                self._covered.numel(),
            )
            covered = self._covered.to(self.logits.device)
            with torch.no_grad():
                self.logits[covered] = self._logits_at_entry[covered]
        self.measurement_report = MeasurementReport(
            covered=self._covered,
            logits_at_entry=_snapshot(self._logits_at_entry),
            draws=_snapshot(self._draws),
            snr=snr,
            reverted=reverted,
        )
        last = records[-1]
        logits = self.logits.detach()
        window = max(self.k, min(OVERLAP_WINDOW, len(self.candidates)))
        previous = (
            torch.topk(records[-2].selection_log_prob, window).indices.tolist()
            if len(records) > 1 and records[-2].stage_index == last.stage_index
            else None
        )
        return dataclasses.replace(
            last,
            set_overlap=jaccard_overlap(torch.topk(logits, window).indices.tolist(), previous),
            separation_margin=separation_margin(logits, self.k),
            selection_log_prob=_snapshot(torch.log_softmax(self.logits, dim=-1)),
        )

    def fit(self) -> list[StepRecord]:
        """Run the whole budget, advancing when a stage settles.

        The last rung is never asked whether it has settled: it runs until the
        budget is gone, which is what absorbs the slack the earlier stages left.
        On a run with a :class:`MeasurementStage` and a ladder ending at 1, that
        rung measures instead of training (:meth:`measure_step`), and the guard
        is applied once the budget is gone.
        """
        records: list[StepRecord] = []
        while self._step < self.total_steps:
            if self.measuring:
                records.append(self.measure_step())
                continue
            record = self.step()
            if self._stage + 1 < self.n_stages:
                current = [r for r in records if r.stage_index == self._stage] + [record]
                verdict = stage_should_end(current, ceiling=self.stage_ceiling)
                if verdict is not None:
                    record = dataclasses.replace(record, stage_end_reason=verdict)
                    self.advance_stage(verdict)
            records.append(record)
        if records and records[-1].stage_end_reason is None:
            records[-1] = dataclasses.replace(records[-1], stage_end_reason="budget")
        if self._measured and records:
            records[-1] = self._finish_measurement(records)
        return records

    @staticmethod
    def _attribute(selection_mask: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Spread each subset's score over the candidates in it, then average.

        A subset scores as a set, so above ``k=1`` its number is shared by all
        ``k`` members and nothing here can say which one earned it. That is what
        set-valued NIE is for. The 0/0 on an undrawn candidate is left as nan on
        purpose, to keep it out of any mean taken downstream.
        """
        return (selection_mask.T @ scores) / selection_mask.sum(dim=0)


def derive_n_stages(total_steps: int) -> int:
    """How many cardinalities the curriculum visits, given the step budget.

    A stage needs ~``E_MIN`` evaluations before its transition trigger means
    anything, which caps the count at a fixed budget.

    ``MIN_STAGE_STEPS`` is the harder bound and the one small budgets hit. Below
    it a stage ends on its ceiling before an overlap has been measured, so the
    floor of ``MIN_STAGES`` would hand back a curriculum whose transitions can
    never fire: at ``total_steps=7`` it asked for three stages of two steps
    each. What the budget can afford wins over what the floor asks for.
    """
    affordable = total_steps // MIN_STAGE_STEPS
    wanted = max(MIN_STAGES, round(CLEAN_FRAC * total_steps / E_MIN))
    return max(2, min(MAX_STAGES, wanted, affordable))


def fit_ladder_to_budget(k_ladder: Sequence[int], total_steps: int) -> tuple[int, ...]:
    """Thin ``k_ladder`` until every stage can run ``MIN_STAGE_STEPS`` steps.

    A ladder longer than the budget supports runs as a fixed schedule: each
    rung ends on its ceiling on the step it starts, and the logits never learn
    anything at any ``k``. Both endpoints survive the
    thinning, so the run still starts as broad and ends as narrow as asked.
    """
    affordable = max(1, total_steps // MIN_STAGE_STEPS)
    if len(k_ladder) <= affordable:
        return tuple(k_ladder)
    if affordable == 1:
        # The survivor has to be the first rung: ``k`` is fixed when ``PCI`` is
        # built, and only :meth:`JuntaLearner.advance_stage` may move it.
        return (k_ladder[0],)
    last = len(k_ladder) - 1
    return _dedupe([k_ladder[round(i * last / (affordable - 1))] for i in range(affordable)])


def stage_should_end(
    records: Sequence[StepRecord],
    *,
    ceiling: int,
    overlap_threshold: float = 0.9,
    oscillation_tolerance: float = 0.1,
) -> Literal["earned", "ceiling"] | None:
    """Whether the stage these records belong to is done, and why.

    Pure, so calibrating the thresholds means replaying recorded runs rather
    than training anything. Pass only the current stage's records.

    A stage is earned when its top-k set has settled and the winners are still
    pulling away: the overlap EMA clears ``overlap_threshold``, no single recent
    step dips more than ``oscillation_tolerance`` below it, and the separation
    margin is no smaller than it was at the start of the same span. The dip
    guard is what stops an oscillation from passing by averaging out, since
    [1.0, 0.6, 1.0, 0.6] and [0.9, 0.9, 0.9, 0.9] have the same mean and only
    one of them is settled. The margin condition is what stops a set that has
    merely gone dormant from reading as resolved.
    """
    if not records:
        return None
    if _has_earned(records, ceiling, overlap_threshold, oscillation_tolerance):
        return "earned"
    return "ceiling" if len(records) >= ceiling else None


def _has_earned(
    records: Sequence[StepRecord], ceiling: int, overlap_threshold: float, oscillation_tolerance: float
) -> bool:
    """The three conditions, read on a window proportional to the stage.

    ``alpha`` is capped at 1 so a short stage degrades to reading its last
    overlap, with no divisor smaller than the memory it asks for. Asked before
    the ceiling, so a stage that settles on the same step its budget runs out is
    recorded as having settled.
    """
    alpha = min(1.0, 3 / max(1, ceiling))  # EMA memory about a third of a stage
    span = max(2, round(1 / alpha))
    overlaps = [r.set_overlap for r in records if r.set_overlap == r.set_overlap]
    if len(overlaps) < span:
        return False

    ema = overlaps[0]
    for value in overlaps[1:]:
        ema = alpha * value + (1 - alpha) * ema
    if ema < overlap_threshold or min(overlaps[-span:]) < overlap_threshold - oscillation_tolerance:
        return False

    margins = [r.separation_margin for r in records[-span:]]
    return not any(m != m for m in margins) and margins[-1] >= margins[0]


def jaccard_overlap(current: Sequence[int], previous: Sequence[int] | None) -> float:
    """Overlap of two top-k index sets, 1.0 when identical.

    The stage-transition trigger's stability signal. ``nan`` when there is no
    previous set, which keeps the first step out of any mean taken over it.
    """
    if previous is None:
        return float("nan")
    a, b = set(current), set(previous)
    return len(a & b) / len(a | b)


def separation_margin(logits: torch.Tensor, k: int, top_fraction: float = 0.2) -> float:
    """How far the k-th candidate stands above the (k+1)-th, on the scale of
    the active set's spread.

    Normalized by a spread because logits are defined only up to an additive
    constant: a divisor that moved with a uniform shift would report a
    different margin for identical behavior. ``nan`` while the logits are still
    flat, since no separation exists to measure.
    """
    if k >= logits.numel():
        return float("nan")
    ordered = logits.sort(descending=True).values
    top = ordered[: max(1, round(top_fraction * ordered.numel()))]
    spread = (top.median() - ordered.median()).item()
    if spread <= 0:
        return float("nan")
    return (ordered[k - 1] - ordered[k]).item() / spread


def derive_lr(total_steps: int, target_displacement: float = 3.0) -> float:
    """Learning rate that lets a logit travel about ``target_displacement`` over
    the whole run.

    Adam's update is scale-invariant, so a candidate drawn at every step moves
    about ``lr`` per step and ``total_steps * lr`` in all. Bounding that keeps
    the softmax off its rails: a spread of 3 separates candidates by a factor of
    about 20 in probability while leaving every one of them reachable.

    An earlier version divided by ``sqrt(mean(k/n))`` to compensate rarely drawn
    candidates for their missing gradients. That compensation cannot work. At
    ``k=1`` over 144 candidates it would need a rate 12 times larger, and the
    winner, drawn nearly every step once it starts winning, then travels 12
    times too far and saturates the softmax within a few steps. Measured on a
    25-step run: 21 logits of travel against a target of 3, all draws collapsed
    onto one candidate by step 11, and 117 candidates never sampled at all.
    Rare candidates need to be drawn, which is the sampler's job.
    """
    return target_displacement / total_steps


def derive_betas(total_steps: int) -> tuple[float, float]:
    """Adam's momentum terms as fractions of the run.

    ``beta_1`` coasts for at most 2.5% of the run, so momentum cannot carry a
    logit through a whole stage. ``beta_2`` resolves its bias correction inside
    the first 15%.
    """
    coast = 0.025 * total_steps
    return coast / (1 + coast), 0.05 ** (1 / (0.15 * total_steps))


def _dedupe(rungs: Sequence[int]) -> tuple[int, ...]:
    out: list[int] = []
    for k in rungs:
        if not out or k != out[-1]:
            out.append(k)
    return tuple(out)


def derive_k_ladder(k_init: int, k_final: int, n_stages: int, exponent: int = 2) -> tuple[int, ...]:
    """The ladder: ``k`` decaying from ``k_init`` to ``k_final`` as a power of
    the stage index, one rung per stage.

    The index is the stage, so a stage can run long or short while the shape of
    the decay stays put.

    Rounding flattens the tail, more so at higher exponents, so consecutive
    duplicates get dropped and the ladder can come back shorter than
    ``n_stages``. At ``k_init=32, k_final=3, n_stages=5``, exponent 3 gives
    ``(32, 15, 7, 3, 3)``. That last stage would change nothing, so it goes,
    leaving four.

    Count stages with ``len()`` on the result, never from the ``n_stages`` you
    asked for. ``E = T/S`` sets both the stage ceiling and the EMA alpha, and a
    stale ``S`` puts both quietly out of calibration.
    """
    if not 1 <= k_final <= k_init:
        raise ValueError(f"need 1 <= k_final ({k_final}) <= k_init ({k_init})")
    if n_stages < 2:
        raise ValueError(f"n_stages ({n_stages}) must be at least 2")
    span = k_init - k_final
    return _dedupe([k_final + round(span * (1 - s / (n_stages - 1)) ** exponent) for s in range(n_stages)])


def check_config(pci: PCI, total_steps: int, k_ladder: Sequence[int]) -> None:
    """Raise if this configuration cannot run. Free of side effects, so a
    caller can vet a config before building anything."""
    if total_steps < 1:
        raise ValueError(f"total_steps ({total_steps}) must be positive")
    if not k_ladder:
        raise ValueError("k_ladder is empty")
    if pci.cand_sampler.k != k_ladder[0]:
        raise ValueError(
            f"pci was built with k={pci.cand_sampler.k} but the ladder starts at {k_ladder[0]}; "
            f"k is fixed at PCI construction, so it must agree with the first rung"
        )
    pool = len(pci.candidates)
    if not all(1 <= k <= pool for k in k_ladder):
        raise ValueError(f"every rung must satisfy 1 <= k <= {pool}, got {tuple(k_ladder)}")
    if len(k_ladder) < MIN_STAGES:
        logger.warning(
            "k_ladder has {} stages ({}), under the floor of {}. E = T/S is calibrated off this "
            "length, not the requested one",
            len(k_ladder),
            tuple(k_ladder),
            MIN_STAGES,
        )
