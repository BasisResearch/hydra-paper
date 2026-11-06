# HUMAN-REFACTORED-AND-APPROVED rfl-urbaniak d085a522: future changes need to be made in small steps, and each needs to be approved by a human
"""Learn the junta, the few candidate sites that play crucial role in a task,

:class:`JuntaLearner` trains one inclusion logit per candidate of a
:class:`~hydra.pci.PCI`. Each step draws worlds that patch ``k`` candidates
each, scores them with the caller's objective, and raises the logits of
candidates in high-scoring worlds.
"""

import contextlib
import dataclasses
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import torch
from loguru import logger
from pyro.optim.clipped_adam import ClippedAdam

from hydra.pci import PCI
from hydra.utils.io import SampleResult

E_MIN = 20  # target steps per stage
MIN_STAGE_STEPS = 3  # minimum steps per stage
MIN_STAGES = 3  # minimum number of stages
MAX_STAGES = 6  # maximum number of stages
TARGET_DISPLACEMENT = 3.0  # most a candidate logit moves over a run
OVERLAP_WINDOW = 10
# set_overlap compares the top max(k, OVERLAP_WINDOW) candidates of consecutive steps


@dataclasses.dataclass(frozen=True, eq=False)
class StepRecord:
    """Record of one :meth:`JuntaLearner.step` or :meth:`JuntaLearner.measure_step`.

    Per-candidate fields run over ``pci.candidates`` in order.
    :attr:`JuntaTrace.draws` and :attr:`JuntaTrace.coverage` show the two common failures: every world
    drawing the same candidate, and candidates never drawn.
    """

    step_index: int
    stage_index: int
    k: int
    loss: float
    objective_mean: float
    logit_grad_norm: float
    set_overlap: float  # jaccard_overlap of the top candidates with the previous step's; nan on a stage's first step
    separation_margin: float  # see separation_margin()
    selection_mask: torch.Tensor  # (n_subsets, n_candidates), 1 where the world patched the candidate
    subset_score: torch.Tensor  # (n_subsets,) objective of each world
    objective: torch.Tensor  # (n_candidates,) mean subset_score over the worlds that patched it, nan if none
    selection_log_prob: torch.Tensor  # (n_candidates,) log-softmax of the logits after the update
    logit_grad: torch.Tensor  # (n_candidates,) gradient of the logits, before clipping and the update
    # Why the stage ended, on the stage's last record, None on the others.
    # Step counts cannot tell "earned" on the ceiling step from "ceiling", and
    # do not show a manual advance.
    stage_end_reason: Literal["earned", "ceiling", "budget", "manual"] | None = None
    # (n_subsets, n_witnesses), 1 where the world held the witness at its
    # unpatched value. subset_score depends on this draw. Columns run over
    # witness_names. Both are empty when pci has no witnesses.
    witness_mask: torch.Tensor = dataclasses.field(default_factory=lambda: torch.zeros(0, 0))
    witness_names: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True, eq=False)
class JuntaTrace:
    """The fields of :class:`StepRecord` list, stacked along a leading step axis.

    Build it with :meth:`from_records`. Column ``j`` of a per-candidate field
    is candidate ``j``'s history.
    """

    step_index: torch.Tensor  # (n_steps,)
    stage_index: torch.Tensor
    k: torch.Tensor
    loss: torch.Tensor
    objective_mean: torch.Tensor
    logit_grad_norm: torch.Tensor
    set_overlap: torch.Tensor
    separation_margin: torch.Tensor
    selection_mask: torch.Tensor  # (n_steps, n_subsets, n_candidates)
    subset_score: torch.Tensor  # (n_steps, n_subsets)
    objective: torch.Tensor  # (n_steps, n_candidates)
    selection_log_prob: torch.Tensor
    logit_grad: torch.Tensor
    stage_end_reason: tuple[str | None, ...]  # a tuple, since strings do not stack
    witness_mask: torch.Tensor  # (n_steps, n_subsets, n_witnesses)
    witness_names: tuple[str, ...]  # column names of witness_mask

    @property
    def draws(self) -> torch.Tensor:
        """For each step and each candidate, how many of the step's worlds patched it.

        One row per step and one column per candidate, in ``pci.candidates``
        order. A step whose worlds patch ``{h0, h2}``, ``{h1, h2}`` and
        ``{h0, h2}`` has the row ``[2, 1, 3, 0]`` for ``h0..h3``.
        ``draws.cumsum(0)`` gives the totals up to each step.

        Needed for coverage in learning and for plots.
        """
        return self.selection_mask.sum(dim=1)

    @property
    def coverage(self) -> torch.Tensor:
        """For each step, the number of candidates patched at least once up to and including that step.

        With :attr:`draws` rows ``[2, 1, 3, 0]`` and ``[0, 2, 0, 1]``, coverage is
        ``[3, 4]``.

        A candidate never patched keeps its initial logit of 0. Its place in a
        ranking of the logits is arbitrary.
        """
        return (self.draws.cumsum(0) > 0).sum(dim=1)

    @classmethod
    def from_records(cls, records: Sequence[StepRecord]) -> "JuntaTrace":
        """Stack ``records`` into a trace.

        :raises ValueError: If ``records`` is empty or disagrees on
            ``witness_names``.
        """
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
        return cls(
            **{name: torch.tensor([getattr(r, name) for r in records]) for name in scalars},
            **{name: torch.stack([getattr(r, name) for r in records]) for name in vectors},
            stage_end_reason=tuple(r.stage_end_reason for r in records),
            witness_names=names.pop(),
        )


@dataclasses.dataclass(frozen=True)
class MeasurementStage:
    """Settings for a last stage that scores top candidates one
    at a time and does no training.

    Pass it to :class:`JuntaLearner` as ``measurement``. It applies only when
    the ladder's last rung is 1.

    In this  optional stage every world patches a single candidate,
    and the learner scores it with the objective with no training.
    Each candidate's logit becomes the mean of its scores.

    Example: with 8 worlds per step, 10 steps left and ``min_draws = 4``,
    the stage has 80 worlds. That is enough to score 20 candidates 4 times
    each, so it takes the top 20 candidates by logit, the *covered* set.
    Each step scores 8 of them, cycling through all 20. A candidate scored
    0.3, 0.5, 0.4 and 0.6 ends with logit 0.45. Candidates ranked 21st and
    lower keep their order from before the stage, and the learner shifts
    their logits to 1 below the lowest covered logit, so they rank last.

    In general the covered set has ``S * T // min_draws`` candidates, at
    most the whole pool, where ``S`` is ``candidate_subsets_per_step`` and
    ``T`` the number of steps left.

    At the end the learner checks whether the covered candidates' mean
    scores differ by more than noise, with
    :meth:`JuntaLearner.signal_to_noise`. Noise alone gives about 1. Below
    ``min_signal_to_noise`` the covered candidates get back their logits from
    before the stage, and the learner logs a warning.

    :param min_draws: Scores per covered candidate, at least 2. On Qwen3-1.7B,
        more than 4 did not improve agreement with scoring every head alone.
    :param min_signal_to_noise: Smallest :meth:`JuntaLearner.signal_to_noise` at which the
        learner keeps the measured logits, non-negative.
    """

    min_draws: int = 4
    min_signal_to_noise: float = 3.0

    def __post_init__(self) -> None:
        # Check the settings when the stage is built, not at the end of a run.
        # signal_to_noise needs two scores per candidate to estimate noise, and
        # a negative min_signal_to_noise would keep every measurement.
        if self.min_draws < 2:
            raise ValueError(f"min_draws ({self.min_draws}) must be at least 2: one draw carries no noise estimate")
        if self.min_signal_to_noise < 0:
            raise ValueError(f"min_signal_to_noise ({self.min_signal_to_noise}) must be non-negative")


@dataclasses.dataclass(frozen=True, eq=False)
class MeasurementReport:
    """Summary of the measurement stage, set as :attr:`JuntaLearner.measurement_report` by :meth:`JuntaLearner.fit`."""

    covered: torch.Tensor  # (M,) indices of the covered candidates
    logits_at_entry: torch.Tensor  # (n_candidates,) logits before the stage
    draws: torch.Tensor  # (n_candidates,) number of steps that scored each candidate
    snr: float  # JuntaLearner.signal_to_noise() at the end of the stage
    reverted: bool  # snr was below min_signal_to_noise, so the learner restored the covered logits


class JuntaLearner:
    """Train ``pci``'s candidate logits while lowering ``k`` along a ladder.

    Each :meth:`step` draws ``candidate_subsets_per_step`` worlds, each
    patching ``k`` candidates, scores them on shared prompts with
    ``objective``, and takes one gradient step that raises the mean score.
    :meth:`fit` runs steps until ``total_steps``, moving to the next rung when
    :func:`stage_should_end` ends a stage. :meth:`support` returns the top
    candidates.

    ``objective`` takes what ``pci.sample(..., base=base)`` returns: one
    :class:`~hydra.utils.io.SampleResult` for ``base="factual"`` or
    ``"alternative"``, and a ``(factual, alternative)`` pair for ``"both"``.
    It returns one score per world. The learner maximizes the mean score.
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
        fixed_witnesses: Sequence[str] | None = None,
        clip_norm: float = 10.0,
        seed: int | None = None,
        base: Literal["factual", "alternative", "both"] = "factual",
        measurement: MeasurementStage | None = None,
    ) -> None:
        """
        :param pci: Model and samplers.
        :param objective: Takes the output of ``pci.sample`` and returns one
            score per world, shape ``(n_worlds,)``. The output is a
            :class:`~hydra.utils.io.SampleResult`, or a ``(factual,
            alternative)`` pair if ``base="both"``. The learner raises the
            logits of candidates in high-scoring worlds. Example, the natural
            indirect effect on the first target token, averaged over prompts::

        :param total_steps: Steps in the run; has impact on the learning rate,
            Adam's  betas and :attr:`stage_ceiling`.
        :param k_ladder: Values of ``k``, in order. Will be subjected to
            some deduplication and minimality checks.
        :param candidate_subsets_per_step: Worlds per step, each patching ``k``
            candidates. Has impact on batch size, stochasticity, and memory usage.
        :param prompts_per_step: Prompt pairs per step, between 1 and ``pci``'s
            pair count. All worlds in a step use the same pairs, so differences
            between worlds are not prompt noise. Steps take consecutive slices
            of a shuffled pass through the pairs, so each pass scores every pair
            once.
        :param subset_chunk_size: Worlds scored per backward pass. ``None``
            scores all of a step's worlds at once. Smaller values lower peak
            memory and take longer. The update is the same either way.
        :param witness_k: Witnesses held per world, the witness sampler's
            ``k``. ``None`` keeps ``pci``'s. ``PCI`` sets the witness pool.
        :param witness_k_ladder: One ``witness_k`` per rung of ``k_ladder``.
            The learner clamps each to the pool size. ``None`` keeps ``witness_k`` for the
            whole run. Decreasing ladders, holding more witnesses while ``k``
            is large, did best in tests, but no ladder reliably beat a fixed
            ``witness_k``.
        :param witness_mode: ``"drop"`` or ``"keep"``, as in
            :class:`~hydra.samplers.witnesses.WitnessSampler`. ``None`` keeps
            ``pci``'s.
        :param fixed_witnesses: used in edge  cases or benchmarking where manual
            selection is needed.
        :param clip_norm: :class:`~pyro.optim.clipped_adam.ClippedAdam` clamps
            each gradient element to ``[-clip_norm, clip_norm]`` before the
            update. The clamp is per element. :attr:`StepRecord.logit_grad` records the
            gradient before clamping.
        :param seed: Seed for the prompt order.
        :param base: Which prompts each world runs on:

            - ``"factual"``: the factual prompts, with the patched candidates
              set to their values from the alternative prompts. For the
              natural indirect effect. ``objective`` gets one
              :class:`~hydra.utils.io.SampleResult`.
            - ``"alternative"``: the alternative prompts, with the patched
              candidates set to their factual values. For the pure indirect
              effect. ``objective`` gets one result.
            - ``"both"``: both runs, with the same patched candidates in each
              world. ``objective`` gets a ``(factual, alternative)`` pair, for
              an objective that combines the two effects.
        :param measurement: Run the last rung as a :class:`MeasurementStage`.
            When the last rung is not 1, the learner ignores it and logs a
            warning.
        :raises ValueError: If ``total_steps`` is below 1, ``k_ladder`` is empty
            or does not start at ``pci``'s ``k``, a rung is outside
            ``[1, len(pci.candidates)]``, ``prompts_per_step`` or
            ``subset_chunk_size`` is out of range, the witness arguments do
            not fit ``pci``, or ``measurement`` comes with a one-rung ladder or
            with :attr:`stage_ceiling` below ``min_draws``.
        """
        if total_steps < 1:
            raise ValueError(f"total_steps ({total_steps}) must be positive")
        k_ladder = _dedupe(k_ladder)  # (16, 12, 12, 8, 4, 1) becomes (16, 12, 8, 4, 1)
        # Each rung needs MIN_STAGE_STEPS steps, so total_steps=12 fits 4 rungs.
        # The 5-rung ladder (16, 12, 8, 4, 1) loses k=8 and runs as (16, 12, 4, 1).
        fitted = fit_ladder_to_budget(k_ladder, total_steps)
        if fitted != k_ladder:
            logger.warning(
                "k_ladder {} needs at least {} steps ({} per rung); total_steps={} fits {} rungs, so it runs as {}",
                k_ladder,
                len(k_ladder) * MIN_STAGE_STEPS,
                MIN_STAGE_STEPS,
                total_steps,
                len(fitted),
                fitted,
            )
        k_ladder = fitted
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
        # torch.Generator() starts from a fixed seed, so seed=None needs a random
        # one. It comes from `random`, which leaves torch's global RNG untouched.
        resolved_seed = seed if seed is not None else random.getrandbits(63)
        self._pair_rng.manual_seed(resolved_seed)
        # Offsets give worlds, measurement picks and removals their own streams.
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
        self._witness_k_ladder = self._resolve_witness_ladder(witness_k_ladder)
        # Set the witness sampler's mode and k, and restrict it to fixed_witnesses if given.
        self._configure_witnesses(witness_k, witness_mode, fixed_witnesses)
        # Adam moves each logit by about lr per step, so over the run a logit
        # moves at most TARGET_DISPLACEMENT. beta_1 averages the gradient over
        # about 2.5% of the run, shorter than a stage. beta_2 ** (0.15 *
        # total_steps) = 0.05, so its bias correction fades after 15% of the run.
        averaging_steps = 0.025 * total_steps
        self.optimizer = ClippedAdam(
            [self.logits],
            lr=TARGET_DISPLACEMENT / total_steps,
            betas=(averaging_steps / (1 + averaging_steps), 0.05 ** (1 / (0.15 * total_steps))),
            clip_norm=clip_norm,
        )
        # After _configure_witnesses, so the first witness rung overrides witness_k.
        self._enter_stage()

    @property
    def k_ladder(self) -> tuple[int, ...]:
        """The ladder after deduplication and thinning. :attr:`stage` indexes it."""
        return self._k_ladder

    @property
    def n_stages(self) -> int:
        return len(self._k_ladder)

    @property
    def stage(self) -> int:
        return self._stage

    @property
    def k(self) -> int:
        """``k`` of the current stage."""
        return self._k_ladder[self._stage]

    @property
    def stage_ceiling(self) -> int:
        """Most steps a stage runs before it ends regardless, ``total_steps // n_stages``.

        The last stage runs until ``total_steps``.
        """
        return self.total_steps // self.n_stages

    @property
    def candidates(self) -> list[str]:
        return list(self.pci.candidates)

    @property
    def witnesses(self) -> list[str]:
        """Pyro site names of ``pci``'s witness pool, in the order of the witness sampler's logits.

        Column names of :attr:`StepRecord.witness_mask`. Empty when ``pci`` has
        no witnesses.
        """
        return list(self.pci.query.witnesses)

    @property
    def witness_k_ladder(self) -> tuple[int, ...] | None:
        """``witness_k`` for each rung, or ``None`` for a fixed ``witness_k``."""
        return self._witness_k_ladder

    def _resolve_witness_ladder(self, ladder: Sequence[int] | None) -> tuple[int, ...] | None:
        """Check the ``witness_k_ladder`` argument and return it as a tuple, or ``None``.

        ``witness_k_ladder`` sets how many witnesses each world holds, one
        number per stage, the way ``k_ladder`` sets how many candidates each
        world patches. With ``k_ladder = (8, 4, 1)`` and
        ``witness_k_ladder = (20, 10, 5)``, the first stage patches 8
        candidates and holds 20 witnesses per world, the second 4 and 10, the
        last 1 and 5.

        A number larger than the witness pool is lowered to the pool size,
        with a warning: with a pool of 12, ``(20, 10, 5)`` becomes
        ``(12, 10, 5)``.

        :raises ValueError: If ``pci`` has no witnesses, the ladder's length
            differs from ``k_ladder``'s, or a number is negative.
        """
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

    def _enter_stage(self) -> None:
        """Set the samplers to the current stage: candidate ``k`` from ``k_ladder``,
        and witness ``k`` from ``witness_k_ladder`` if one was given."""
        self.pci.cand_sampler.k = self.k
        if self._witness_k_ladder is not None and self.pci.witness_sampler is not None:
            self.pci.witness_sampler.k = self._witness_k_ladder[self._stage]

    def _configure_witnesses(
        self,
        witness_k: int | None,
        witness_mode: Literal["drop", "keep"] | None,
        fixed_witnesses: Sequence[str] | None,
    ) -> None:
        """Set up ``pci``'s witness sampler from the learner's witness arguments.

        ``witness_mode`` and ``witness_k`` replace the sampler's mode and ``k``
        when given.

        ``fixed_witnesses`` replaces the random choice of witnesses with a set
        list: every world holds the listed witnesses that are eligible in it,
        and no others. With ``fixed_witnesses=["L3.H2", "L5.H0"]``, a world
        that patches ``L4.H1`` holds only ``L5.H0``: ``L3.H2`` comes before
        ``L4.H1``, so it is not eligible there.
        ``witness_k`` then defaults to the list's length. ``None`` leaves the
        sampler drawing ``witness_k`` witnesses at random from the eligible
        ones.

        :raises ValueError: If ``pci`` has no witness pool but witness
            arguments were given, ``fixed_witnesses`` is used without
            ``witness_mode="keep"`` or names sites outside the pool, or
            ``witness_k`` is outside ``[0, pool size]``.
        """
        fixed = None if fixed_witnesses is None else list(fixed_witnesses)
        sampler = self.pci.witness_sampler
        if sampler is None:
            if witness_k is not None or witness_mode is not None or fixed is not None:
                raise ValueError(
                    "pci was built with witnesses=[] and has no witness pool to configure; "
                    "pass a pool to PCI to use witness_k/witness_mode/fixed_witnesses"
                )
            return

        if witness_mode is not None:
            sampler.mode = witness_mode
        if fixed is not None:
            if sampler.mode != "keep":
                raise ValueError(f"fixed_witnesses needs witness_mode='keep', got {sampler.mode!r}")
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
                raise ValueError(f"fixed_witnesses names sites outside pci's witness pool: {unknown}")
            # Make every other witness unreachable, so it is never eligible.
            # Raising the chosen witnesses' logits would still let some draws
            # hold others.
            keep = torch.zeros_like(sampler.downstream_indicator[0])
            keep[[self.witnesses.index(name) for name in fixed]] = True
            sampler.downstream_indicator &= keep

    @property
    def logits(self) -> torch.nn.Parameter:
        """``pci``'s candidate logits, the parameters being trained."""
        return self.pci.cand_sampler.logits

    def support(self, k: int | None = None) -> list[str]:
        """Return the ``k`` candidates with the highest logits, highest first.

        ``k`` defaults to the current stage's.
        """
        names = self.candidates
        k = self.k if k is None else k
        if not 1 <= k <= len(names):
            raise ValueError(f"k ({k}) out of range for {len(names)} candidates")
        return [names[i] for i in torch.topk(self.logits.detach(), k).indices.tolist()]

    def _next_pairs(self) -> list[int]:
        """Return the indices of the prompt pairs for the next step.

        A prompt pair is a factual prompt and its alternative. ``pci`` stores
        ``n_pairs`` of them. The learner goes through them in a shuffled
        order, ``prompts_per_step`` per step, and reshuffles when it has used
        them all. With 10 pairs and ``prompts_per_step=4``, the steps get
        pairs 0-3, 4-7 and 8-9 of the first order, plus 2 pairs from a new
        order for the third step.

        :raises ValueError: If ``pci`` has fewer than ``prompts_per_step`` pairs.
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
        """Run the block on the learner's world-drawing RNG stream, then restore torch's global RNG.

        The learner saves the stream's state after the block, so each step draws new worlds.
        """
        outer = _read_rng_state()
        _write_rng_state(self._subset_rng)
        try:
            yield
        finally:
            self._subset_rng = _read_rng_state()
            _write_rng_state(outer)

    def step(self) -> StepRecord:
        """Draw worlds, score them, update the logits once, and return the step's record."""
        pairs = self._next_pairs()
        self.optimizer.zero_grad(set_to_none=True)

        chunk_masks: list[torch.Tensor] = []
        chunk_scores: list[torch.Tensor] = []
        chunk_witness: list[torch.Tensor] = []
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
            # A (factual, alternative) pair shares masks.
            sampled = result[0] if isinstance(result, tuple) else result
            # The step's loss is negative the mean score over all its worlds. The
            # worlds run in chunks to save memory, and each chunk's backward()
            # adds its gradient to logits.grad. Dividing each chunk's sum by the
            # step's total world count makes the added gradients equal the
            # gradient of that mean. With 8 worlds in chunks of 4, each chunk
            # contributes sum / 8.
            (-scores.sum() / self.candidate_subsets_per_step).backward()
            chunk_masks.append(_snapshot(_stack(sampled.candidate_indicators, self.candidates, n_worlds)))
            chunk_scores.append(_snapshot(scores))
            chunk_witness.append(_snapshot(_stack(sampled.witness_indicators, witnesses, n_worlds)))
            drawn += n_worlds

        logit_grad = _snapshot(self.logits.grad) if self.logits.grad is not None else torch.zeros_like(self.logits)
        self.optimizer.step()
        self._step += 1

        selection_mask = torch.cat(chunk_masks)
        subset_score = torch.cat(chunk_scores)
        return self._record(
            selection_mask=selection_mask,
            subset_score=subset_score,
            objective=self._mean_score_per_candidate(selection_mask, subset_score),
            logit_grad=logit_grad,
            witness_mask=torch.cat(chunk_witness),
        )

    def _overlap_window(self) -> int:
        """Return how many top-ranked candidates ``set_overlap`` compares between steps.

        After each step the learner ranks the candidates by logit and compares
        the top ones with the previous step's top ones in the same stage.
        ``set_overlap`` is the Jaccard overlap of the two sets: 1 if
        they are the same, lower as they differ. :func:`stage_should_end` ends
        a stage early once the overlap stays high and ``separation_margin``
        stops falling, which means the ranking has settled.

        The window is ``max(k, OVERLAP_WINDOW)``, at most the number of
        candidates.
        """
        return max(self.k, min(OVERLAP_WINDOW, len(self.candidates)))

    def _record(
        self,
        *,
        selection_mask: torch.Tensor,
        subset_score: torch.Tensor,
        objective: torch.Tensor,
        logit_grad: torch.Tensor,
        witness_mask: torch.Tensor,
    ) -> StepRecord:
        """Return the record of the step just taken, with the logit fields read
        from the current logits.

        Also stores the current top set for the next step's ``set_overlap``.
        """
        logits = self.logits.detach()
        top = torch.topk(logits, self._overlap_window()).indices.tolist()
        set_overlap = jaccard_overlap(top, self._previous_support)
        self._previous_support = top
        return StepRecord(
            step_index=self._step,
            stage_index=self._stage,
            k=self.k,
            loss=-subset_score.mean().item(),
            objective_mean=subset_score.mean().item(),
            logit_grad_norm=logit_grad.norm().item(),
            set_overlap=set_overlap,
            separation_margin=separation_margin(logits, self.k),
            selection_mask=selection_mask,
            subset_score=subset_score,
            objective=objective,
            selection_log_prob=_snapshot(torch.log_softmax(self.logits, dim=-1)),
            logit_grad=logit_grad,
            witness_mask=witness_mask,
            witness_names=tuple(self.witnesses),
        )

    def advance_stage(self) -> int | None:
        if self._stage + 1 >= self.n_stages:
            return None
        self._stage += 1
        self._enter_stage()
        # Top sets of two stages differ in size, so the new stage starts with no
        # previous set.
        self._previous_support = None
        return self.k

    @property
    def measuring(self) -> bool:
        """Whether the current stage is a measurement stage: the last rung, at ``k = 1``, with ``measurement`` set."""
        return self.measurement is not None and self._stage == self.n_stages - 1 and self.k == 1

    def _enter_measurement(self, measurement: MeasurementStage) -> None:
        """Choose the candidates for the measurement,
        reset their draw counts.

        In the measurement stage each world patches one candidate, and each
        measured candidate needs ``min_draws`` worlds. Example: 10 steps are
        left with 8 worlds each, 80 worlds in all. With ``min_draws=4``,
        that is enough for 20 candidates, so the stage measures the 20 with
        the highest logits.

        The method saves the current logits, so the learner can undo a
        measurement that turns out too noisy (see ``min_signal_to_noise``).
        """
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

    def _candidates_to_measure(self, n_worlds: int) -> torch.Tensor:
        """Return the candidates for the next measurement step, one per world.

        The learner keeps a queue of measured candidates, ``_draw_queue``.
        Each call takes the first ``n_worlds`` from it. When the queue runs
        out, the learner appends a random permutation of all measured
        candidates. Each permutation contains every candidate once.

        Example with measured candidates A, B, C, D, E and 3 worlds per step:

        - The first permutation is D, A, E, B, C. Step 1 gets D, A and E.
        - Step 2 gets B and C, and the queue is empty. The learner draws a
          second permutation and gives step 2 its first element.
        - A step never contains a candidate twice. If the second
          permutation starts with B or C, they move to its end, and step 2
          gets its first other element.
        """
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
        """Run one step of the measurement stage and return its record.

        Each of the step's ``candidate_subsets_per_step`` worlds patches one
        measured candidate, chosen by :meth:`_candidates_to_measure`. The
        step takes no gradient step. It sets each measured candidate's logit
        to the average of all the scores the candidate has had in this
        stage.

        The record has the same fields as a training step's. Its
        ``objective`` holds each candidate's score in this step, ``nan`` for
        candidates this step did not measure. Its ``logit_grad`` is zero.

        :raises ValueError: If the learner is not in a measurement stage.
        """
        if self.measurement is None or not self.measuring:
            raise ValueError("measure_step runs on the last rung at k=1 of a learner built with a MeasurementStage")
        if self._covered is None:
            self._enter_measurement(self.measurement)
        assert self._draws is not None
        pairs = self._next_pairs()
        names = self.candidates
        n_worlds = self.candidate_subsets_per_step
        pick = self._candidates_to_measure(n_worlds)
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
        # A (factual, alternative) pair shares one draw, so the first result has the masks.
        sampled = result[0] if isinstance(result, tuple) else result
        selection_mask = _snapshot(_stack(sampled.candidate_indicators, names, n_worlds))
        subset_score = _snapshot(scores)
        measured = self._mean_score_per_candidate(selection_mask, subset_score)
        drawn = measured.isnan().logical_not().to(self.logits.device)
        with torch.no_grad():
            self._draws[drawn] += 1
            self.logits[drawn] += (measured.to(self.logits)[drawn] - self.logits[drawn]) / self._draws[drawn]
        self._measured.append(measured)
        self._step += 1
        return self._record(
            selection_mask=selection_mask,
            subset_score=subset_score,
            objective=measured,
            logit_grad=torch.zeros(len(names)),
            witness_mask=_snapshot(_stack(sampled.witness_indicators, self.witnesses, n_worlds)),
        )

    def signal_to_noise(self) -> float:
        """Standard deviation of the covered candidates' mean scores,
        in standard errors of one mean.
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
        """End the measurement stage and return a corrected last record.

        :meth:`fit` calls this after the stage's last step. It does four things:

        1. Checks whether the measured candidates' scores differ by more than
           noise: :meth:`signal_to_noise` must be at least
           ``min_signal_to_noise``. A ``nan`` ratio fails.
        2. If the check fails, gives the measured candidates back their
           logits from before the stage. If it passes, lowers the unmeasured
           candidates' logits so they all rank below the measured ones.
        3. Stores the result in :attr:`measurement_report`.
        4. Returns the last step's record with ``set_overlap``,
           ``separation_margin`` and ``selection_log_prob`` recomputed from
           the logits after step 2. The step wrote its record before that.
        """
        assert self.measurement is not None and self._covered is not None
        assert self._logits_at_entry is not None and self._draws is not None
        snr = self.signal_to_noise()
        reverted = not snr >= self.measurement.min_signal_to_noise
        if reverted:
            logger.warning(
                "measurement stage: the measured means spread {:.1f} standard errors, under {}; "
                "the {} covered candidates keep their pre-stage logits",
                snr,
                self.measurement.min_signal_to_noise,
                self._covered.numel(),
            )
            covered = self._covered.to(self.logits.device)
            with torch.no_grad():
                self.logits[covered] = self._logits_at_entry[covered]
        else:
            # The measured candidates' logits are now their average scores,
            # such as an NIE of -0.2. The other candidates still have their
            # trained logits, such as 0.8. The two are different quantities,
            # so comparing them ranks an unmeasured candidate above a
            # measured one by accident. Example: measured logits 0.5 and -0.2,
            # unmeasured logits 0.8 and 0.1. Subtracting 0.8 - (-0.2) + 1 = 2
            # from the unmeasured ones gives -1.2 and -1.9, so every measured
            # candidate now ranks first, and each group keeps its own order.
            covered = self._covered.to(self.logits.device)
            uncovered = torch.ones_like(self.logits, dtype=torch.bool)
            uncovered[covered] = False
            if uncovered.any():
                with torch.no_grad():
                    self.logits[uncovered] += self.logits[covered].min() - self.logits[uncovered].max() - 1.0
        self.measurement_report = MeasurementReport(
            covered=self._covered,
            logits_at_entry=_snapshot(self._logits_at_entry),
            draws=_snapshot(self._draws),
            snr=snr,
            reverted=reverted,
        )
        last = records[-1]
        logits = self.logits.detach()
        window = self._overlap_window()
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
        """Train for ``total_steps`` steps, lowering ``k`` along the ladder
        and return one record per step.

        After each training step, :func:`stage_should_end` decides whether the
        stage is done. If it is, the learner moves to the next rung of
        ``k_ladder``. The last stage has no next rung and runs until
        ``total_steps``. Its last record gets ``stage_end_reason="budget"``.

        With ``measurement`` set and a ladder ending at 1, the last stage
        runs :meth:`measure_step` in place of :meth:`step`, and
        :meth:`_finish_measurement` runs after its last step.

        Example: ``total_steps=60`` and ``k_ladder=(8, 4, 1)``. The ``k = 8``
        stage might end after 15 steps and the ``k = 4`` stage after 20, both
        at most ``stage_ceiling = 20`` steps. The ``k = 1`` stage then gets
        the remaining 25.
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
                    self.advance_stage()
            records.append(record)
        if records and records[-1].stage_end_reason is None:
            records[-1] = dataclasses.replace(records[-1], stage_end_reason="budget")
        if self._measured and records:
            records[-1] = self._finish_measurement(records)
        return records

    @staticmethod
    def _mean_score_per_candidate(selection_mask: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Return each candidate's average score over the worlds that patched it.

        ``selection_mask`` is ``(n_worlds, n_candidates)``, 1 where the world
        patched the candidate. ``scores`` is ``(n_worlds,)``, the value
        ``objective`` returned for each world, such as its natural indirect
        effect. A world's score
        counts in full for every candidate it patched. With worlds that patch
        ``{A, B}`` and ``{A, C}`` and score 2 and 4, ``A`` gets 3, ``B`` 2,
        ``C`` 4, and a candidate in neither world gets ``nan``.
        """
        return (selection_mask.T @ scores) / selection_mask.sum(dim=0)


def derive_n_stages(total_steps: int) -> int:
    """Return the number of stages for a run of ``total_steps``.

    Each rule sets a limit:

    - ``total_steps / E_MIN``, rounded: about ``E_MIN = 20`` steps per
      stage, enough for the ranking to settle before ``k`` drops.
    - At least ``MIN_STAGES = 3``, so ``k`` drops in at least two steps.
    - At most ``MAX_STAGES = 6``: a longer run gets longer stages, not
      more of them.
    - At most ``total_steps // MIN_STAGE_STEPS``: a stage needs
      ``MIN_STAGE_STEPS = 3`` steps before :func:`stage_should_end` can
      compare its top candidates across steps. This limit wins over
      ``MIN_STAGES`` on very short runs.
    - At least 2, a first and a last rung for :func:`derive_k_ladder`.

    Examples: 40 steps give 3 stages (2 raised to the minimum), 100 give 5,
    400 give 6 (20 capped), and 6 give 2 (only 2 stages of 3 steps fit).
    """
    affordable = total_steps // MIN_STAGE_STEPS
    wanted = max(MIN_STAGES, round(total_steps / E_MIN))
    return max(2, min(MAX_STAGES, wanted, affordable))


def fit_ladder_to_budget(k_ladder: Sequence[int], total_steps: int) -> tuple[int, ...]:
    """Drop rungs from ``k_ladder`` so every stage gets at least ``MIN_STAGE_STEPS`` steps.

    Each rung is one stage, and the stages share ``total_steps``, so at most
    ``affordable = total_steps // MIN_STAGE_STEPS`` rungs fit.
    :func:`stage_should_end` needs that many steps in a stage to compare the
    top candidates of consecutive steps. :class:`JuntaLearner` calls this on
    its ladder and logs a warning if rungs are dropped.

    Rung ``i`` of the result is rung
    ``round(i * (len(k_ladder) - 1) / (affordable - 1))`` of the input. The
    kept positions are evenly spaced from the first rung to the last. With
    ``k_ladder = (16, 12, 8, 6, 4, 2, 1)`` and ``total_steps = 12``, 4 rungs
    fit, at positions 0, 2, 4 and 6: ``(16, 8, 4, 1)``. With room for one
    rung, the result is the first rung, which matches ``pci``'s ``k``.
    """
    affordable = max(1, total_steps // MIN_STAGE_STEPS)
    if len(k_ladder) <= affordable:
        return tuple(k_ladder)
    if affordable == 1:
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
    """Return ``"earned"`` if the stage has settled, ``"ceiling"`` if it has run ``ceiling`` steps, else ``None``.

    Pass only the current stage's records. A stage has settled when, over the
    last few steps:

    - the exponential moving average of ``set_overlap`` is at least
      ``overlap_threshold``;
    - no ``set_overlap`` is below ``overlap_threshold - oscillation_tolerance``;
    - ``separation_margin`` has not decreased.

    The second condition rejects overlaps that alternate between high and
    low values with a high average. The moving average uses
    ``alpha = min(1, 3 / ceiling)``, and "the last few steps" are
    ``round(1 / alpha)`` steps, at least 2. A stage that settles on its last
    step counts as earned.
    """
    if not records:
        return None
    alpha = min(1.0, 3 / max(1, ceiling))  # memory of about a third of a stage
    span = max(2, round(1 / alpha))
    overlaps = [r.set_overlap for r in records if r.set_overlap == r.set_overlap]
    if len(overlaps) >= span:
        ema = overlaps[0]
        for value in overlaps[1:]:
            ema = alpha * value + (1 - alpha) * ema
        margins = [r.separation_margin for r in records[-span:]]
        if (
            ema >= overlap_threshold
            and min(overlaps[-span:]) >= overlap_threshold - oscillation_tolerance
            and not any(m != m for m in margins)
            and margins[-1] >= margins[0]
        ):
            return "earned"
    return "ceiling" if len(records) >= ceiling else None


def jaccard_overlap(current: Sequence[int], previous: Sequence[int] | None) -> float:
    """Return ``|A & B| / |A | B|`` for two index sets, or ``nan`` when ``previous`` is ``None``."""
    if previous is None:
        return float("nan")
    a, b = set(current), set(previous)
    return len(a & b) / len(a | b)


def separation_margin(logits: torch.Tensor, k: int, top_fraction: float = 0.2) -> float:
    """Return the gap between the ``k``-th and ``(k+1)``-th largest logits,
    divided by the spread of the logits.

    :func:`stage_should_end` uses it: a stage ends as "earned" only if this
    margin has not shrunk over the last few steps. The intuition here is that
    a margin that keeps growing shows the top ``k`` candidates
    are still separating from the rest.

    The spread is the median of the top ``top_fraction`` of logits minus the
    median of all logits. Dividing by it makes the margin comparable across
    steps. ``top_fraction = 0.2`` is a fixed choice: the spread is
    then the distance from the middle of the pool to its top fifth.

    Returns ``nan`` when ``k`` is at least the number of logits or
    the spread is not positive.
    """
    if k >= logits.numel():
        return float("nan")
    ordered = logits.sort(descending=True).values
    top = ordered[: max(1, round(top_fraction * ordered.numel()))]
    spread = (top.median() - ordered.median()).item()
    if spread <= 0:
        return float("nan")
    return (ordered[k - 1] - ordered[k]).item() / spread


def derive_k_ladder(k_init: int, k_final: int, n_stages: int, exponent: int = 2) -> tuple[int, ...]:
    """Return a ladder of up to ``n_stages`` rungs decaying from ``k_init`` to ``k_final``.

    Rung ``s`` is ``k_final + round((k_init - k_final) * (1 - s / (n_stages - 1)) ** exponent)``.

    Rounding can repeat a value. The function drops consecutive duplicates, so
    the ladder can have fewer than ``n_stages`` rungs: ``k_init=32, k_final=3, n_stages=5, exponent=3``
    gives ``(32, 15, 7, 3)``. Count stages with ``len()`` of the result.

    :raises ValueError: If ``k_final`` is not in ``[1, k_init]`` or
        ``n_stages`` is below 2.
    """
    if not 1 <= k_final <= k_init:
        raise ValueError(f"need 1 <= k_final ({k_final}) <= k_init ({k_init})")
    if n_stages < 2:
        raise ValueError(f"n_stages ({n_stages}) must be at least 2")
    span = k_init - k_final
    return _dedupe([k_final + round(span * (1 - s / (n_stages - 1)) ** exponent) for s in range(n_stages)])


RngState = tuple[torch.Tensor, list[torch.Tensor] | None, torch.Tensor | None]


def _read_rng_state() -> RngState:
    """Return torch's CPU RNG state, each CUDA device's if CUDA is running, and MPS's if available.

    Reading the CUDA state would initialize CUDA, so a CPU-only run skips it.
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
    """Return the RNG state that ``torch.manual_seed(seed)`` sets,
    leaving the current state unchanged."""
    outer = _read_rng_state()
    try:
        torch.manual_seed(seed)
        return _read_rng_state()
    finally:
        _write_rng_state(outer)


def _snapshot(t: torch.Tensor) -> torch.Tensor:
    """Return a detached CPU copy of ``t``.

    A stored reference would keep ``t``'s autograd graph in memory, and
    ``logits.grad`` is overwritten on the next step.
    """
    return t.detach().cpu().clone()


def _stack(indicators: Mapping[str, torch.Tensor], names: Sequence[str], n_worlds: int) -> torch.Tensor:
    """Stack the per-site indicators into a ``(n_worlds, len(names))`` mask, one column per name.

    With no names, as for a ``pci`` without witnesses, return an empty
    ``(n_worlds, 0)`` mask, since ``torch.stack`` rejects an empty list.
    """
    if not names:
        return torch.zeros(n_worlds, 0)
    return torch.stack([indicators[name] for name in names], dim=-1)


def _dedupe(rungs: Sequence[int]) -> tuple[int, ...]:
    """Drop consecutive repeated rungs: ``(8, 4, 4, 1)`` becomes ``(8, 4, 1)``."""
    out: list[int] = []
    for k in rungs:
        if not out or k != out[-1]:
            out.append(k)
    return tuple(out)
