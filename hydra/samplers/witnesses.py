# HUMAN-REFACTORED-AND-APPROVED rfl-urbaniak 9ff6c716: future changes need to be made in small steps, and each needs to be approved by a human
"""Choose which witnesses each world holds at their unpatched values.

A world patches some candidate sites: it gives them their activation from
the alternative prompt. A witness is a site downstream of a patched
candidate that the same world holds at the value it has without any
patching, so it cannot react to the patch.
Witnesses come from Probabilistic Causal Impact (Urbaniak et al.
(2026), *A computationally feasible framework for causal probabilistic
explanation*).
"""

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
    """Learnable random choice of witnesses.

    **Witness pool.** At construction, the sampler collects every site
    downstream of any candidate in ``graph``
    (:func:`~hydra.graph.candidate_witnesses`) and removes the names in
    ``block``. The result is ``self.witness_names``. ``self.witness_sites``
    gives the Pyro site name of each (:func:`~hydra.graph.node_to_site`). Each
    witness has one logit in ``self.logits``, initialized at 0.

    **Eligible witnesses.** In each world, a witness is eligible if a
    candidate patched in that world can reach it in ``graph``, and the witness
    is not itself patched in that world.

    **Number held.** A world holds only some of its eligible witnesses. The
    meaning of ``k`` depends on ``mode``:

    - with ``mode="keep"``, ``k`` is the number of witnesses the world hold;
    - with ``mode="drop"``, ``k`` is the number of eligible witnesses the
      world does not hold,. It holds all the others.

    Number of witnesses held, for ``k = 2``::

        eligible witnesses   0   1   2   3   5
        mode="keep"          0   1   2   2   2
        mode="drop"          0   1   1   1   3

    ``"keep"`` holds all of them when fewer than ``k`` are eligible.
    ``"drop"`` holds 1 when dropping ``k`` would leave none.

    The sampler picks which eligible witnesses to hold with
    :func:`~hydra.samplers.soft.soft_topk`, which favours larger logits.
    The gradient flows through, to enable training.

    Example with the graph ``c1 -> w1``, ``c1 -> w2``, ``c2 -> w2``,
    ``c2 -> w3`` and ``k = 1``, for three worlds that patch ``{c1}``,
    ``{c2}`` and ``{c1, c2}``. One draw from a run::

        world  patched    eligible        keep holds   drop holds
        0      c1         w1, w2          w2           w2
        1      c2         w2, w3          w3           w2
        2      c1, c2     w1, w2, w3      w2           w1, w2

    **Shares in place of a fixed k.** With ``fractions``, each world draws
    one share from ``fractions``, all equally likely, and holds that share of
    its own eligible witnesses, rounded to the nearest count. A positive
    share holds at least one. The reason to work with shares is that
    what ``k`` should be depends on how deep the candidates are.
    A fixed ``k`` treats candidates at different depths unequally. 
    A candidate near the input reaches many witnesses, and
    ``k`` of them is a small share. A candidate near the output reaches few,
    and ``k`` may be all of them. A share holds the same proportion for both.
    
    **Output sites.** The last node of a full-model graph is the model's
    output. Remove it from the graph with :func:`~hydra.graph.drop_sink_nodes` 
    before building the sampler.
    ``block`` removes names from the pool only. ``drop_sink_nodes`` removes
    nodes from the graph, which also changes which sites the candidates
    reach.

    :param graph: Causal graph of the model, from
        :func:`~hydra.graph.build_causal_graph`.
    :param candidate_names: Candidate nodes, non-empty, with no duplicates,
        each a node of ``graph``.
    :param k: Number of witnesses held (``"keep"``) or not held (``"drop"``)
        per world, ``0 <= k <= len(self.witness_names)``. Memory grows with
        ``k`` times the pool size, because :func:`~hydra.samplers.soft.soft_topk`
        keeps one tensor per step.
    :param mode: ``"keep"`` or ``"drop"``, as above.
    :param name: Prefix of the Pyro site names this sampler records. Two
        samplers used in the same run need different names.
    :param tau: Temperature of :func:`~hydra.samplers.soft.soft_topk`, positive.
    :param block: Nodes to leave out of the witness pool.
    :param fractions: Shares in ``[0, 1]`` to draw from, as above. ``None``
        uses the fixed ``k``. Needs ``mode="keep"``.
    :raises ValueError: If ``candidate_names`` is empty, has duplicates or
        names a node not in ``graph``, if no candidate has a witness, if
        ``mode`` is not ``"keep"`` or ``"drop"``, if ``k`` is out of range, if
        ``tau`` is not positive, or if ``fractions`` is empty, has a value
        outside ``[0, 1]``, or is given with ``mode="drop"``.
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
        # Two candidate-by-witness tables. downstream_indicator[i, j]: witness j
        # is downstream of candidate i, so patching i can change it.
        # is_self[i, j]: witness j is candidate i itself, so a world that
        # patches i cannot hold j at its unpatched value. sample() multiplies
        # the world's candidate mask by these to find which witnesses it can use.
        for i, c in enumerate(candidate_names):
            for w in per_candidate[c]:
                if w in witness_index:  # w may have been excluded via block
                    downstream_indicator[i, witness_index[w]] = True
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
            "fraction_values",
            torch.tensor(fractions) if fractions is not None else torch.zeros(0),
        )
        self.register_buffer("downstream_indicator", downstream_indicator)
        self.register_buffer("is_self", is_self)
        self.logits = torch.nn.Parameter(torch.zeros(len(witness_names)))

    def sample(
        self,
        candidate_mask: dict[str, torch.Tensor],
        *,
        force_exclude: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Draw which witnesses will be held in worlds,
        given the candidates that are being patched in them.

        ``candidate_mask`` is typically the output of
        :meth:`~hydra.samplers.candidates.CausalCandidateSampler.sample`. For
        each world, the method finds the eligible witnesses and picks which of
        them to hold. 

        The returned masks are exactly 0 and 1. They have a gradient with
        respect to ``self.logits``, through :func:`~hydra.samplers.soft.soft_topk`.
        They also have a gradient with respect to the candidate masks,
        because which witnesses are eligible depends on which candidates are patched.
        Pass the masks to ChiRho as floats. ``.bool()`` cuts the gradient.

        ``force_exclude`` marks candidates that must not be held in a world,
        even when that world does not patch them. Useful mostly for edge cases
        and benchmarking.

        :param candidate_mask: ``{candidate name: 0/1 tensor}`` with exactly
            the names in ``self.candidate_names``. Entry ``i`` of each tensor
            says whether world ``i`` patches that candidate. Extra batch axes
            in front, such as those from a ``pyro.plate``, are kept.
        :param force_exclude: Same keys and shapes as ``candidate_mask``.
            Where it is 1, that candidate is not held in that world. ``None``
            excludes nothing extra.
        :returns: ``{witness name: float tensor}`` with the shape of the
            ``candidate_mask`` tensors. Entry ``i`` is 1 if world ``i`` holds
            that witness.
        :raises ValueError: If the keys of ``candidate_mask`` or
            ``force_exclude`` are not exactly ``self.candidate_names``.
        """

        # ensure keys are exactly the candidate names
        check_mask_coverage("candidate_mask", candidate_mask, self.candidate_names)
        if force_exclude is not None:
            check_mask_coverage("force_exclude", force_exclude, self.candidate_names)

        stacked = torch.stack([candidate_mask[c] for c in self.candidate_names], dim=-1)
        logits = self.logits.expand(*stacked.shape[:-1], -1)

        # compute antecedent counts for each candidate and witness
        raw = stacked @ self.downstream_indicator.to(stacked.dtype)
        self_active = stacked @ self.is_self.to(stacked.dtype)
        if force_exclude is not None:
            forced = torch.stack([force_exclude[c] for c in self.candidate_names], dim=-1)
            self_active = torch.clamp(self_active + forced @ self.is_self.to(stacked.dtype), max=1.0)

        reachable_hard = (raw.detach() > 0).float()
        self_hard = (self_active.detach() > 0).float()
        eligible_hard = reachable_hard * (1.0 - self_hard)

        reachable_soft = 1.0 - torch.exp(-raw) # differentiable raw>0
        eligible_soft = reachable_soft * (1.0 - self_active) # soft conjunction

        # straight-through, we block only one copy for the backward pass
        eligible = eligible_hard + (eligible_soft - eligible_soft.detach())
        eligible_count = eligible_hard.sum(dim=-1)

        # Fallback for an all-eligible-0 row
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
                # Drop the k lowest-logit eligible witnesses: soft_topk picks the top k of
                # -biased. Ineligible ones get +inf here (-inf after the sign flip), so they
                # are picked only once every eligible one has been.
                biased = torch.where(
                    eligible_hard.bool(),
                    logits,
                    torch.full_like(eligible_hard, float("inf")),
                )
                biased = torch.where(no_eligible_witnesses, logits, biased)

                drop_mask = soft_topk(f"{self.name}_drop", -biased, self.k, tau=self.tau)

                # k can exceed a row's eligible count
                # Rescue the highest-logit eligible witness there so one always survives.
                would_be_emptied = (eligible_count > 0) & (eligible_count <= self.k)
                protect_mask = torch.nn.functional.one_hot(
                    eligible_masked_logits.argmax(dim=-1), num_classes=eligible_hard.shape[-1]
                ).float()
                drop_mask = drop_mask * (1.0 - would_be_emptied.unsqueeze(-1).float() * protect_mask)

                witness_mask = eligible * (1 - drop_mask)
            elif self.fractions is not None:  # mode == "keep", relative budget
                # Each world draws one fraction from self.fractions, uniformly, and
                # keeps that fraction of its eligible witnesses.
                fraction_index = pyro.sample(
                    f"{self.name}_fraction",
                    dist.Categorical(
                        torch.ones(*eligible_count.shape, len(self.fractions), device=eligible_count.device)
                    ),
                )
                share = self.fraction_values.to(eligible_count.dtype)[fraction_index]
                # Round to the nearest count, but keep at least 1 when the fraction
                # is positive. 
                k_world = (share * eligible_count).round().long()
                pins_something = (share > 0) & (eligible_count > 0)
                k_world = torch.where(pins_something, k_world.clamp(min=1), k_world)
                keep_mask = soft_topk_varying(f"{self.name}_keep", eligible_masked_logits, k_world, tau=self.tau)
                witness_mask = eligible * keep_mask
            else:  # mode == "keep"
                keep_mask = soft_topk(f"{self.name}_keep", eligible_masked_logits, self.k, tau=self.tau)
                witness_mask = eligible * keep_mask

            pyro.deterministic(f"{self.name}_eligible", eligible, event_dim=1)
            pyro.deterministic(self.name, witness_mask, event_dim=1)

        return {name: witness_mask[..., i].clone() for i, name in enumerate(self.witness_names)}
