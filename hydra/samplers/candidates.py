# HUMAN-REFACTORED-AND-APPROVED rfl-urbaniak 7b30f00e: future changes need to be made in small steps, and each needs to be approved by a human
"""Learnable, differentiable sampling of causal candidate subsets."""

from collections.abc import Sequence

import pyro
import torch

from hydra.samplers.soft import soft_topk


def one_per_world_masks(
    sites: Sequence[str], n_worlds: int | None = None, device: str | torch.device | None = None
) -> dict[str, torch.Tensor]:
    """Return candidate masks in which each world patches exactly one site,
    cycling through ``sites`` in order.

    World ``i`` patches ``sites[i % len(sites)]`` only. Example
    with ``sites = ["a", "b", "c"]`` and ``n_worlds = 5``::

        a: [1, 0, 0, 1, 0]
        b: [0, 1, 0, 0, 1]
        c: [0, 0, 1, 0, 0]


    Use this function in runs to measure how much each site matters by itself. 
    For example, to ask how much each of GPT-2's 144 heads changes the output,
    pass ``one_per_world_masks(heads)`` to :meth:`~hydra.pci.PCI.sample` as
    ``candidate_masks``. That runs 144 worlds, and world ``i`` swaps only
    head ``i``. The change in the output in world ``i`` is the effect of
    head ``i`` alone. The 144 effects can then be sorted to rank the heads.
    No training is needed.

    The candidate sampler cannot easily give this sweep.
    It patches ``k`` sites per world,
    so with ``k > 1`` no world shows one site alone. Its picks are random, so
    over a given number of worlds some sites are patched more often than
    others. Here every site gets the same number of worlds when ``n_worlds``
    is a multiple of ``len(sites)``. The default, ``n_worlds = len(sites)``,
    patches each site in exactly one world.

    The main use is a baseline: a Monte Carlo estimate of each head's score,
    computed one head at a time by averaging over the worlds that patch it.
    Pass ``n_worlds`` as a multiple of ``len(sites)`` to average each head
    over more worlds. The trained candidate sampler's ranking is compared
    against this baseline. The masks have no gradient. To train the
    candidate sampler's logits, use the masks it draws itself,
    :meth:`CausalCandidateSampler.sample`.

    :param sites: Candidate sites, in the order to cycle through.
    :param n_worlds: Number of worlds. Defaults to ``len(sites)``.
    :param device: Device of the returned tensors.
    :returns: ``{site: tensor of shape (n_worlds,)}``, 1.0 in the worlds that
        patch that site and 0.0 elsewhere.
    """
    sites = list(sites)
    world = torch.arange(len(sites) if n_worlds is None else n_worlds, device=device) % len(sites)
    return {site: (world == i).float() for i, site in enumerate(sites)}


class CausalCandidateSampler(pyro.nn.PyroModule):
    """Learnable random choice of ``k`` candidate sites per world.

    Each candidate site, such as an attention
    head, has one logit in ``self.logits``, all logits are initialized at 0. 
    Each call to :meth:`sample` draws ``k`` sites per world with differentiable
    :func:`~hydra.samplers.soft.soft_topk`, so sites with larger logits are
    sampled more often. The masks can pass a gradient to ``self.logits``. 

    Example with four heads and ``k = 2``, before training::

        sampler = CausalCandidateSampler(["h0", "h1", "h2", "h3"], k=2)
        sampler.sample(3)
        # {"h0": [1, 0, 1], "h1": [0, 1, 0], "h2": [0, 0, 1], "h3": [1, 1, 0]}

    Entry ``i`` of each list is world ``i``. Every world patches exactly two
    heads.

    :param candidate_names: Names of the candidate sites, non-empty and with no
        duplicates. Entry ``j`` of ``self.logits`` belongs to
        ``candidate_names[j]``.
    :param k: Number of sites patched per world, ``1 <= k <= len(candidate_names)``.
    :param name: Prefix of the Pyro site names that
        :func:`~hydra.samplers.soft.soft_topk` records. Two samplers used in
        the same run need different names.
    :param tau: Temperature of :func:`~hydra.samplers.soft.soft_topk`, positive.
    :raises ValueError: If ``candidate_names`` is empty or has duplicates, ``k``
        is out of range, or ``tau`` is not positive.

    The Pyro sites recorded inside :meth:`sample` keep their names
    ``{name}_noise``, ``{name}_scores`` and so on, so a Pyro handler such as
    ``condition`` or ChiRho's ``do`` around the call can fix or change them.
    """

    def __init__(
        self,
        candidate_names: Sequence[str],
        k: int,
        name: str = "candidates",
        tau: float = 0.5,
    ) -> None:
        super().__init__()
        candidate_names = list(candidate_names)
        if not candidate_names:
            raise ValueError("candidate_names must be non-empty")
        if len(set(candidate_names)) != len(candidate_names):
            raise ValueError(f"candidate_names must not contain duplicates: {candidate_names}")
        if not 1 <= k <= len(candidate_names):
            raise ValueError(f"k must satisfy 1 <= k <= {len(candidate_names)}, got {k}")
        # soft_topk catches this on the first .sample(), too late to match
        # the other constructor arguments, which all fail here.
        if not tau > 0:
            raise ValueError(f"tau must be positive, got {tau}")

        self.candidate_names = candidate_names
        self.k = k
        self.name = name
        self.tau = tau
        self.logits = torch.nn.Parameter(torch.zeros(len(candidate_names)))

    def sample(self, num_samples: int) -> dict[str, torch.Tensor]:
        """Draw which ``k`` sites each of ``num_samples`` worlds patches.

        Each world draws its own Gumbel noise. The result has one 0/1 tensor per site.
        See the class docstring for an example. The values propagate the straight-through
        gradient of :func:`~hydra.samplers.soft.soft_topk` back to
        ``self.logits``.

        Keep the masks as floats. ChiRho's ``BatchedAction`` computes a float
        ``mask`` as ``mask * act + (1 - mask) * obs``, where ``act`` is the
        patched activation and ``obs`` the original. At 0 and 1 this is the
        same swap as a bool mask, and the gradient still reaches the logits.
        Calling ``.bool()`` on a mask cuts the gradient, which disables learning.

        Inside a ``pyro.plate`` or a ChiRho counterfactual handler, each tensor
        gets the extra batch axes those add in front, so its shape is
        ``(*batch, num_samples)``. Call this outside them to get shape
        ``(num_samples,)``.

        :param num_samples: Number of worlds, at least 1.
        :raises ValueError: If ``num_samples`` is less than 1.
        :returns: ``{site name: float tensor of shape (num_samples,)}``.
        """
        if num_samples < 1:
            raise ValueError(f"num_samples must be at least 1, got {num_samples}")
        with pyro.plate(f"{self.name}_draws", num_samples):
            selected = soft_topk(self.name, self.logits.expand(num_samples, -1), self.k, tau=self.tau)
        # Index the candidate axis from the right: it is always last, while
        # leading batch dims come and go with the enclosing context.
        return {name: selected[..., i] for i, name in enumerate(self.candidate_names)}
