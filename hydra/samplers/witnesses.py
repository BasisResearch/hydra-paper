"""Learnable, differentiable sampling of witnesses downstream of causal candidates."""

from collections.abc import Sequence

import networkx as nx
import pyro
import torch

from hydra.graph import candidate_witnesses, node_to_site
from hydra.samplers.soft import soft_topk


class WitnessSampler(pyro.nn.PyroModule):
    """Samples which sites downstream of the selected causal candidates are "witnesses".

    A witness must be downstream of at least one selected candidate, and must
    not itself be an active candidate in that same world -- a single draw
    can't measure a node it's also intervening on.

    The witness pool is fixed at construction and exposed as
    ``self.witness_names``: every candidate's downstream reach in ``graph``
    (via :func:`~hydra.graph.candidate_witnesses`). Eligibility -- reachable
    from an active candidate, and not itself active -- is decided per-world
    in :meth:`sample`.

    ``self.witness_sites`` translates each ``witness_names`` entry to a pyro
    site string via :func:`~hydra.graph.node_to_site`: only head-slice node
    IDs are already valid site names, so anything else needs this before use.

    A full-model graph's one true sink is its readout: freezing it as a
    witness pins the model's only output to clean, trivially dominating any
    candidate's measured effect. Pass such a graph through
    :func:`~hydra.graph.drop_sink_nodes` before construction -- this sampler
    stays graph-agnostic, since a terminal node is an ordinary witness in a
    subgraph or a graph with no single output.

    ``block`` excludes specific names outright: a plain filter on the
    computed pool. Unlike ``drop_sink_nodes``, which prunes the graph
    itself, this can never affect any other node's reachability.

    :param graph: The causal graph (from :func:`~hydra.graph.build_causal_graph`)
        that both ``candidate_names`` and the witness pool are drawn from.
    :param candidate_names: Names of the causal candidate pool. Must be
        non-empty with no duplicates, and every name must be a node in
        ``graph``.
    :param k_drop: Number of eligible witnesses dropped per draw. Must satisfy
        ``0 <= k_drop <= len(self.witness_names)``. :meth:`sample` guarantees
        at least one witness survives whenever any are eligible, regardless of
        how many candidates are active in a given world or how large
        ``k_drop`` is -- see :meth:`sample`'s implementation for how. Keep this
        an absolute value sized to what the analysis needs, not a fraction of
        ``len(self.witness_names)`` — scaling it proportionally as the witness
        pool grows costs quadratically more memory (``relaxed_topk``'s
        per-iteration retained tensors).
    :param name: Site-name prefix. Two samplers active in the same trace need
        distinct names.
    :param tau: Gumbel top-k temperature passed to
        :func:`~hydra.samplers.soft.soft_topk`.
    :param block: Node names to exclude from the witness pool outright, on
        top of whatever reachability would otherwise allow.
    :raises ValueError: if ``candidate_names`` is empty, contains duplicates,
        names a node not in ``graph``, has no downstream witnesses at all,
        if ``k_drop`` is out of range, or if ``tau`` is not positive.
    """

    def __init__(
        self,
        graph: nx.DiGraph,
        candidate_names: Sequence[str],
        k_drop: int,
        name: str = "witnesses",
        tau: float = 0.5,
        block: Sequence[str] = (),
    ) -> None:
        super().__init__()
        candidate_names = list(candidate_names)
        if not candidate_names:
            raise ValueError("candidate_names must be non-empty")
        candidate_set = set(candidate_names)
        if len(candidate_set) != len(candidate_names):
            raise ValueError(f"candidate_names must not contain duplicates: {candidate_names}")
        # soft_topk would catch this too, but only on the first .sample() call --
        # every other argument is checked eagerly, so this one should be too.
        if not tau > 0:
            raise ValueError(f"tau must be positive, got {tau}")

        per_candidate = candidate_witnesses(graph, candidate_names)  # raw, unfiltered
        witness_names = sorted(set().union(*per_candidate.values()) - set(block))
        if not witness_names:
            raise ValueError(
                "no candidate in candidate_names has any non-blocked descendants in graph -- "
                "there are no possible witnesses"
            )
        if not 0 <= k_drop <= len(witness_names):
            raise ValueError(f"k_drop must satisfy 0 <= k_drop <= {len(witness_names)}, got {k_drop}")

        witness_index = {w: j for j, w in enumerate(witness_names)}
        downstream_indicator = torch.zeros(len(candidate_names), len(witness_names), dtype=torch.bool)
        is_self = torch.zeros(len(candidate_names), len(witness_names), dtype=torch.bool)
        for i, c in enumerate(candidate_names):
            for w in per_candidate[c]:
                if w in witness_index:  # w may have been excluded via block
                    downstream_indicator[i, witness_index[w]] = True
            if c in witness_index:
                is_self[i, witness_index[c]] = True

        self.candidate_names = candidate_names
        self.witness_names = witness_names
        self.witness_sites = {w: node_to_site(graph, w) for w in witness_names}
        self.k_drop = k_drop
        self.name = name
        self.tau = tau

        self.register_buffer("downstream_indicator", downstream_indicator)
        self.register_buffer("is_self", is_self)
        self.logits = torch.nn.Parameter(torch.zeros(len(witness_names)))

    def sample(self, candidate_mask: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Draw a differentiable witness mask for each row of ``candidate_mask``.

        :param candidate_mask: ``{candidate_name: (..., N) 0/1 tensor}`` --
            e.g. the dict returned by
            :meth:`~hydra.samplers.candidates.CausalCandidateSampler.sample`.
            Must cover exactly ``self.candidate_names`` -- no missing or
            unexpected entries. Stacked internally, in ``self.candidate_names``
            order, into the ``(..., N, C)`` tensor the eligibility computation
            operates on, so callers never need to match that order themselves.
            Any leading dims (e.g. from an enclosing ``pyro.plate``) carry
            through unchanged. Must be exactly 0/1-valued on its forward pass.
            A row may have any number of active candidates, including zero --
            there is no fixed active-count requirement.
        :return: ``{witness_name: tensor of shape (..., N)}``. Values are
            float, exactly ``{0., 1.}`` on the forward pass, carrying a
            straight-through gradient back to both this sampler's own
            ``self.logits`` and, through eligibility, the candidate logits
            that produced ``candidate_mask``. Pass this mask to
            :class:`~chirho.counterfactual.handlers.counterfactual.BatchedAction`
            **uncast** -- chirho reads a float mask as a blend, ``mask * act +
            (1 - mask) * obs``, which matches a bool mask exactly at these
            ``{0., 1.}`` values but keeps it on the autograd graph. ``.bool()``
            anywhere on that path silently detaches it.
        :raises ValueError: if ``candidate_mask``'s keys don't exactly match
            ``self.candidate_names``.
        """
        if set(candidate_mask) != set(self.candidate_names):
            missing = sorted(set(self.candidate_names) - set(candidate_mask))
            extra = sorted(set(candidate_mask) - set(self.candidate_names))
            raise ValueError(
                f"candidate_mask must cover exactly candidate_names; missing {missing}, unexpected {extra}"
            )

        stacked = torch.stack([candidate_mask[c] for c in self.candidate_names], dim=-1)

        raw = stacked @ self.downstream_indicator.to(stacked.dtype)
        self_active = stacked @ self.is_self.to(stacked.dtype)

        reachable_hard = (raw.detach() > 0).float()
        self_hard = (self_active.detach() > 0).float()
        eligible_hard = reachable_hard * (1.0 - self_hard)

        reachable_soft = 1.0 - torch.exp(-raw)
        eligible_soft = reachable_soft * (1.0 - self_active)
        eligible = eligible_hard + (eligible_soft - eligible_soft.detach())
        eligible_count = eligible_hard.sum(dim=-1)

        biased = torch.where(
            eligible_hard.bool(),
            self.logits.unsqueeze(0).expand_as(eligible_hard),
            torch.full_like(eligible_hard, float("inf")),
        )
        # An all-eligible-0 row would make every entry +inf, and softmax turns
        # an all-inf row into NaN. Fall back to unmasked logits there --
        # `eligible` is already 0 on that row, so the result is discarded anyway.
        no_eligible_witnesses = (eligible_count == 0).unsqueeze(-1)
        biased = torch.where(no_eligible_witnesses, self.logits.unsqueeze(0).expand_as(biased), biased)

        # Draws axis is second-to-last (candidate axis is always last), so
        # leading batch dims from an enclosing pyro.plate stay intact.
        with pyro.plate(f"{self.name}_draws", stacked.shape[-2]):
            drop_mask = soft_topk(f"{self.name}_drop", -biased, self.k_drop, tau=self.tau, hard=True)

            # k_drop can exceed a row's eligible count (-inf entries are always
            # dropped last, so this drops every eligible witness on that row).
            # Rescue the highest-logit eligible witness there so one always survives.
            would_be_emptied = (eligible_count > 0) & (eligible_count <= self.k_drop)
            protect_score = torch.where(
                eligible_hard.bool(),
                self.logits.unsqueeze(0).expand_as(eligible_hard),
                torch.full_like(eligible_hard, float("-inf")),
            )
            protect_mask = torch.nn.functional.one_hot(
                protect_score.argmax(dim=-1), num_classes=eligible_hard.shape[-1]
            ).float()
            drop_mask = drop_mask * (1.0 - would_be_emptied.unsqueeze(-1).float() * protect_mask)

            witness_mask = eligible * (1 - drop_mask)
            pyro.deterministic(f"{self.name}_eligible", eligible, event_dim=1)
            pyro.deterministic(self.name, witness_mask, event_dim=1)

        return {name: witness_mask[..., i].clone() for i, name in enumerate(self.witness_names)}
