"""Learnable, differentiable sampling of witnesses downstream of causal candidates."""

from collections.abc import Sequence
from typing import Literal

import networkx as nx
import pyro
import pyro.distributions as dist
import torch

from hydra.graph import candidate_witnesses, node_to_site, site_to_node
from hydra.samplers.soft import soft_topk, soft_topk_varying
from hydra.utils.validation import check_mask_coverage


class WitnessSampler(pyro.nn.PyroModule):
    """Samples which sites downstream of the selected causal candidates are "witnesses".

    A witness has to be downstream of at least one selected candidate and
    inactive as a candidate in that same world, since a single draw cannot
    measure a node it is intervening on.

    The witness pool is fixed at construction and exposed as
    ``self.witness_names``: every candidate's downstream reach in ``graph``
    (via :func:`~hydra.graph.candidate_witnesses`). :meth:`sample` decides
    eligibility per world: reachable from an active candidate, and inactive
    itself.

    ``self.witness_sites`` translates each ``witness_names`` entry to a pyro
    site string via :func:`~hydra.graph.node_to_site`. Head-slice node IDs are
    the only ones that are already valid site names.

    A full-model graph's one true sink is its readout, and freezing that as a
    witness pins the model's only output to clean, which swamps every
    candidate's measured effect. Pass such a graph through
    :func:`~hydra.graph.drop_sink_nodes` before construction. This sampler
    stays graph-agnostic, since a terminal node is an ordinary witness in a
    subgraph or in a graph with no single output.

    ``block`` filters names out of the computed pool. ``drop_sink_nodes``
    prunes the graph itself and so changes what other nodes reach; ``block``
    cannot.

    :param graph: The causal graph (from :func:`~hydra.graph.build_causal_graph`)
        that both ``candidate_names`` and the witness pool are drawn from.
    :param candidate_names: Names of the causal candidate pool. Must be
        non-empty with no duplicates, and every name must be a node in
        ``graph``.
    :param k: How many witnesses a draw selects, ``0 <= k <=
        len(self.witness_names)``, read according to ``mode``. Size it to what
        the analysis needs. Scaling it with ``len(self.witness_names)`` costs
        quadratically more memory, since ``relaxed_topk`` retains a tensor per
        iteration.
    :param fractions: Rungs of a *relative* budget, drawn uniformly per world,
        each the share of that world's eligible set to pin. ``None`` uses the
        absolute ``k`` instead. Needs ``mode="keep"``.

        An absolute ``k`` measures candidates at different depths under
        different conditions: one near the input reaches most of the pool and
        one near the readout reaches almost none of it, so the same ``k`` pins
        nearly everything for the first and nothing for the second. A share
        pins comparable proportions of both. ``1.0`` pins the whole eligible
        set and ``0.0`` pins nothing, while a share in between rounds to the
        nearest count and never down to nothing. A ladder of rungs turns the
        amount pinned into a drawn quantity a score can integrate over.

        The rung is drawn independently of which candidates a world switched
        on. A pin count that followed from the candidate draw could only be
        integrated over by conditioning on a descendant of what is being
        measured.
    :param mode: ``"drop"`` drops ``k`` eligible witnesses each draw, leaving
        ``eligible_count - k`` active. :meth:`sample` keeps at least one
        witness alive whenever any are eligible, whatever ``k`` is and however
        many candidates a world switched on (its rescue step does this).
        ``"keep"`` holds exactly ``k`` eligible witnesses active each draw,
        whatever the eligible pool size, or fewer where a world's eligible
        count falls below ``k``. A witness-averaged score over a
        multi-candidate pool needs ``"keep"``, since the eligible count
        otherwise varies with which candidate is active.
    :param name: Site-name prefix. Two samplers active in the same trace need
        distinct names.
    :param tau: Gumbel top-k temperature passed to
        :func:`~hydra.samplers.soft.soft_topk`.
    :param block: Node names to exclude from the witness pool outright, on
        top of whatever reachability would otherwise allow.
    :raises ValueError: if ``candidate_names`` is empty, contains duplicates,
        names a node not in ``graph``, has no downstream witnesses at all,
        if ``mode`` is not ``"drop"`` or ``"keep"``, if ``k`` is out of
        range, or if ``tau`` is not positive.
    """

    def __init__(
        self,
        graph: nx.DiGraph,
        candidate_names: Sequence[str],
        *,
        k: int,
        mode: Literal["drop", "keep"],
        name: str = "witnesses",
        tau: float = 0.5,
        block: Sequence[str] = (),
        fractions: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        candidate_names = list(candidate_names)
        if not candidate_names:
            raise ValueError("candidate_names must be non-empty")
        candidate_set = set(candidate_names)
        if len(candidate_set) != len(candidate_names):
            raise ValueError(f"candidate_names must not contain duplicates: {candidate_names}")
        # soft_topk catches this on the first .sample(), too late to match
        # the other arguments, which are all checked eagerly.
        if not tau > 0:
            raise ValueError(f"tau must be positive, got {tau}")
        if mode not in ("drop", "keep"):
            raise ValueError(f"mode must be 'drop' or 'keep', got {mode!r}")

        per_candidate = candidate_witnesses(graph, candidate_names)  # raw, unfiltered
        witness_names = sorted(set().union(*per_candidate.values()) - set(block))
        if not witness_names:
            raise ValueError(
                "no candidate in candidate_names has any non-blocked descendants in graph, "
                "so there are no possible witnesses"
            )
        if not 0 <= k <= len(witness_names):
            raise ValueError(f"k must satisfy 0 <= k <= {len(witness_names)}, got {k}")
        if fractions is not None:
            fractions = tuple(float(f) for f in fractions)
            if not fractions:
                raise ValueError("fractions must be non-empty; pass None for a fixed k")
            if any(not 0.0 <= f <= 1.0 for f in fractions):
                raise ValueError(f"every fraction must lie in [0, 1], got {fractions}")
            if mode != "keep":
                raise ValueError(
                    "fractions needs mode='keep': a proportion of what a world reaches is a "
                    "count to hold, and 'drop' counts the other way"
                )

        witness_index = {w: j for j, w in enumerate(witness_names)}
        downstream_indicator = torch.zeros(len(candidate_names), len(witness_names), dtype=torch.bool)
        is_self = torch.zeros(len(candidate_names), len(witness_names), dtype=torch.bool)
        for i, c in enumerate(candidate_names):
            for w in per_candidate[c]:
                if w in witness_index:  # w may have been excluded via block
                    downstream_indicator[i, witness_index[w]] = True
            # A candidate may itself be in the witness pool (every MLP write
            # is, once MLPs are candidates as well as witnesses). Compare the
            # candidate's node, since the witness pool is keyed by node and a
            # whole-module candidate arrives as a site name.
            own_node = site_to_node(graph, c)
            if own_node in witness_index:
                is_self[i, witness_index[own_node]] = True

        self.candidate_names = candidate_names
        self.witness_names = witness_names
        self.witness_sites = {w: node_to_site(graph, w) for w in witness_names}
        self.k = k
        self.mode = mode
        self.fractions = fractions
        self.name = name
        self.tau = tau

        self.register_buffer(
            "fraction_ladder",
            torch.tensor(fractions) if fractions is not None else torch.zeros(0),
        )
        self.register_buffer("downstream_indicator", downstream_indicator)
        self.register_buffer("is_self", is_self)
        self.logits = torch.nn.Parameter(torch.zeros(len(witness_names)))

    def witness_parameters(self) -> list[torch.nn.Parameter]:
        """What an optimizer trains to move this sampler's preferences.

        :class:`ConditionalWitnessSampler` keeps its preferences in embeddings
        instead, so a caller training the witness distribution (junta's
        ``witness_gamma="learned"``) asks for this and leaves ``.logits``
        alone.
        """
        return [self.logits]

    def _logits_for(self, stacked: torch.Tensor) -> torch.Tensor:
        """``(..., N, W)`` selection preferences, one row per world.

        One vector, broadcast across worlds: which sites this sampler prefers
        does not depend on which candidates a world switched on, beyond the
        hard reachability mask :meth:`sample` applies afterwards.

        :param stacked: ``(..., N, C)`` candidate mask, in
            ``self.candidate_names`` order.
        """
        return self.logits.expand(*stacked.shape[:-1], -1)

    def sample(
        self,
        candidate_mask: dict[str, torch.Tensor],
        *,
        force_exclude: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Draw a differentiable witness mask for each row of ``candidate_mask``.

        :param candidate_mask: ``{candidate_name: (..., N) 0/1 tensor}``, e.g.
            the dict returned by
            :meth:`~hydra.samplers.candidates.CausalCandidateSampler.sample`.
            Its keys must cover exactly ``self.candidate_names``. This stacks
            them in ``self.candidate_names`` order into the ``(..., N, C)``
            tensor the eligibility computation runs on, so a caller never has
            to match that order. Leading dims (e.g. from an enclosing
            ``pyro.plate``) carry through unchanged. Values must be exactly
            0/1 on the forward pass. A row may have any number of active
            candidates, zero included.
        :param force_exclude: Same shape/keying convention as
            ``candidate_mask``, but read as "this row's identity", not "this
            row's realized draw" -- a candidate is excluded from that row's
            eligible witnesses whenever this is 1 there, regardless of
            whether ``candidate_mask`` itself has that candidate active.
            ``None`` (the default) applies no extra exclusion, leaving
            eligibility exactly ``reachable & ~self_active`` as before. Needed
            for a comparison where one member's candidate must stay excluded
            from *its own* witness set even in the half where it isn't drawn
            active (a WISE comparison's excluded half, say: a pinned
            candidate would be under an intervention on that side too, per
            the paired-design estimand, and nothing else about that half's
            realized draw marks it as ineligible on its own).
        :return: ``{witness_name: tensor of shape (..., N)}``. Values are
            float, exactly ``{0., 1.}`` on the forward pass, carrying a
            straight-through gradient back to both this sampler's own
            ``self.logits`` and, through eligibility, the candidate logits
            that produced ``candidate_mask``. Pass this mask to
            :class:`~chirho.counterfactual.handlers.counterfactual.BatchedAction`
            **uncast**: chirho reads a float mask as a blend, ``mask * act +
            (1 - mask) * obs``, which matches a bool mask exactly at these
            ``{0., 1.}`` values while keeping it on the autograd graph.
            ``.bool()`` anywhere on that path silently detaches it.
        :raises ValueError: if ``candidate_mask``'s keys don't exactly match
            ``self.candidate_names``, or ``force_exclude`` is given and its
            keys don't.
        """
        check_mask_coverage("candidate_mask", candidate_mask, self.candidate_names)
        if force_exclude is not None:
            check_mask_coverage("force_exclude", force_exclude, self.candidate_names)

        stacked = torch.stack([candidate_mask[c] for c in self.candidate_names], dim=-1)
        logits = self._logits_for(stacked)

        raw = stacked @ self.downstream_indicator.to(stacked.dtype)
        self_active = stacked @ self.is_self.to(stacked.dtype)
        if force_exclude is not None:
            forced = torch.stack([force_exclude[c] for c in self.candidate_names], dim=-1)
            self_active = torch.clamp(self_active + forced @ self.is_self.to(stacked.dtype), max=1.0)

        reachable_hard = (raw.detach() > 0).float()
        self_hard = (self_active.detach() > 0).float()
        eligible_hard = reachable_hard * (1.0 - self_hard)

        reachable_soft = 1.0 - torch.exp(-raw)
        eligible_soft = reachable_soft * (1.0 - self_active)
        eligible = eligible_hard + (eligible_soft - eligible_soft.detach())
        eligible_count = eligible_hard.sum(dim=-1)

        # An all-eligible-0 row would make every masked entry the same
        # sentinel value under either mode's sign convention, and softmax turns
        # an all-same row into NaN. Fall back to unmasked logits there, since
        # `eligible` is already 0 on that row and the result is discarded.
        # Both modes use this: "keep" as its top-k score, "drop" as the
        # protect score for its rescue.
        no_eligible_witnesses = (eligible_count == 0).unsqueeze(-1)
        eligible_masked_logits = torch.where(
            eligible_hard.bool(),
            logits,
            torch.full_like(eligible_hard, float("-inf")),
        )
        eligible_masked_logits = torch.where(no_eligible_witnesses, logits, eligible_masked_logits)

        # Draws axis is second-to-last (candidate axis is always last), so
        # leading batch dims from an enclosing pyro.plate stay intact.
        with pyro.plate(f"{self.name}_draws", stacked.shape[-2]):
            if self.mode == "drop":
                # soft_topk drops its highest-scoring k entries, so ineligible witnesses
                # need the opposite sentinel (+inf, not eligible_masked_logits's -inf)
                # to always sort last and never be dropped in place of an eligible one.
                biased = torch.where(
                    eligible_hard.bool(),
                    logits,
                    torch.full_like(eligible_hard, float("inf")),
                )
                biased = torch.where(no_eligible_witnesses, logits, biased)

                drop_mask = soft_topk(f"{self.name}_drop", -biased, self.k, tau=self.tau, hard=True)

                # k can exceed a row's eligible count (-inf entries are always
                # dropped last, so this drops every eligible witness on that row).
                # Rescue the highest-logit eligible witness there so one always survives.
                would_be_emptied = (eligible_count > 0) & (eligible_count <= self.k)
                protect_mask = torch.nn.functional.one_hot(
                    eligible_masked_logits.argmax(dim=-1), num_classes=eligible_hard.shape[-1]
                ).float()
                drop_mask = drop_mask * (1.0 - would_be_emptied.unsqueeze(-1).float() * protect_mask)

                witness_mask = eligible * (1 - drop_mask)
            elif self.fractions is not None:  # mode == "keep", relative budget
                # One rung per world, then that share of what the world reaches.
                rung = pyro.sample(
                    f"{self.name}_fraction",
                    dist.Categorical(
                        torch.ones(*eligible_count.shape, len(self.fractions), device=eligible_count.device)
                    ),
                )
                share = self.fraction_ladder.to(eligible_count.dtype)[rung]
                # Nearest, except that a positive share never rounds away to
                # nothing: round(0.5 * 1) is 0, which would drop every world
                # reaching a single site back to pinning nothing at all, and
                # those are exactly the deep candidates a share exists to make
                # comparable with shallow ones.
                k_world = (share * eligible_count).round().long()
                pins_something = (share > 0) & (eligible_count > 0)
                k_world = torch.where(pins_something, k_world.clamp(min=1), k_world)
                keep_mask = soft_topk_varying(
                    f"{self.name}_keep", eligible_masked_logits, k_world, tau=self.tau, hard=True
                )
                witness_mask = eligible * keep_mask
            else:  # mode == "keep"
                # No rescue needed here. Selecting more than eligible_count
                # reaches into the -inf-scored ineligible entries, which the
                # trailing `eligible *` multiply zeroes out, so the row ends up
                # with fewer than k active and never with an empty mask.
                keep_mask = soft_topk(f"{self.name}_keep", eligible_masked_logits, self.k, tau=self.tau, hard=True)
                witness_mask = eligible * keep_mask

            pyro.deterministic(f"{self.name}_eligible", eligible, event_dim=1)
            pyro.deterministic(self.name, witness_mask, event_dim=1)

        return {name: witness_mask[..., i].clone() for i, name in enumerate(self.witness_names)}


class ConditionalWitnessSampler(WitnessSampler):
    """Witness preferences that depend on which candidates a world switched on.

    :class:`WitnessSampler` keeps one logit per site, so it has to average over
    every candidate combination it will ever see. Whether a site is worth
    pinning depends on which candidates are active: in the Old Boys' Club Bank
    model ``check_failed`` witnesses ``{gender, credit}`` and nothing else, and
    a single vector cannot say so.

    Preference here is a compatibility between a candidate and a witness,

        ``logit[j] = mean over active i that reach j of (e_c[i] . e_w[j])``

    which costs ``(n_candidates + n_witnesses) * rank`` parameters against the
    ``n_candidates * n_witnesses`` of a full table. A candidate that
    cannot reach ``j`` contributes nothing to ``j``'s mean, so a world's
    preferences are built only from candidates whose ablation ``j`` could
    witness. A world with nothing active falls back to the bias.

    Whether a transformer needs the extra capacity is open. Wang et al. report
    backups that look global, and a run at 16 subsets over 30 steps has only
    480 draws to fit on, so the extra parameters risk overfitting. This and the
    plain sampler fill the same slot, so a run can try either.

    :param rank: Embedding width. Small is the point.
    :param init_scale: Standard deviation of the embedding init. The product of
        two of them sets the starting spread of the logits, so this is small by
        default to start near the uniform draw the plain sampler begins at.
    """

    def __init__(self, *args, rank: int = 8, init_scale: float = 0.1, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if rank < 1:
            raise ValueError(f"rank must be at least 1, got {rank}")
        self.rank = rank
        self.candidate_embedding = torch.nn.Parameter(torch.randn(len(self.candidate_names), rank) * init_scale)
        self.witness_embedding = torch.nn.Parameter(torch.randn(len(self.witness_names), rank) * init_scale)

    def witness_parameters(self) -> list[torch.nn.Parameter]:
        """``logits`` rides along as a per-site bias the compatibility adds to."""
        return [self.logits, self.candidate_embedding, self.witness_embedding]

    def _logits_for(self, stacked: torch.Tensor) -> torch.Tensor:
        reach = self.downstream_indicator.to(stacked.dtype)
        # (..., N, W, rank): for each world and witness, the candidates active
        # in that world that reach it, summed in embedding space.
        contributions = torch.einsum("...ni,ij,ir->...njr", stacked, reach, self.candidate_embedding)
        compatibility = torch.einsum("...njr,jr->...nj", contributions, self.witness_embedding)
        reaching = stacked @ reach
        return self.logits + compatibility / reaching.clamp(min=1.0)
