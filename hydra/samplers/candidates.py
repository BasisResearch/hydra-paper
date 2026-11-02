"""Learnable, differentiable sampling of causal candidate subsets."""

from collections.abc import Sequence

import pyro
import torch

from hydra.samplers.soft import soft_topk


def one_per_world_masks(
    sites: Sequence[str], n_worlds: int | None = None, device: str | torch.device | None = None
) -> dict[str, torch.Tensor]:
    """Candidate masks that patch one site per world: world ``i`` patches ``sites[i % len(sites)]``.

    ``n_worlds`` defaults to ``len(sites)``, which patches every site exactly once.
    Pass the result as :meth:`~hydra.pci.PCI.sample`'s ``candidate_masks`` to score
    each site on its own.
    """
    sites = list(sites)
    world = torch.arange(len(sites) if n_worlds is None else n_worlds, device=device) % len(sites)
    return {site: (world == i).float() for i, site in enumerate(sites)}


class CausalCandidateSampler(pyro.nn.PyroModule):
    """Samples which of a fixed pool of candidate sites are "active" for a round.

    Built on :func:`~hydra.samplers.soft.soft_topk`. ``self.logits`` is a plain
    ``torch.nn.Parameter`` trained by ordinary backprop, not Pyro SVI.

    ``PyroModule``'s name-scoping covers ``PyroParam``/``PyroSample``
    attributes and ``forward()``, so it leaves ``pyro.sample`` calls made
    inside ``.sample()`` alone: the sites ``soft_topk`` emits keep the bare
    ``{name}_*`` names an external ``do()`` targets. ``nn.Module`` would behave
    the same today. The base class is here to leave room for declaring
    ``logits`` as a ``PyroSample`` later.

    :param candidate_names: Names of the candidate pool; fixes both its size
        and the column order backing ``self.logits``. Must be non-empty with
        no duplicates.
    :param k: Number of candidates selected per sample; must satisfy
        ``1 <= k <= len(candidate_names)``.
    :param name: Site-name prefix passed to :func:`~hydra.samplers.soft.soft_topk`.
        Two samplers active in the same trace need distinct names.
    :param tau: Gumbel top-k temperature passed to :func:`~hydra.samplers.soft.soft_topk`.
    :raises ValueError: if ``candidate_names`` is empty, contains duplicates,
        ``k`` is out of range, or ``tau`` is not positive.

    An external ``do()`` or ``poutine.condition()`` on ``soft_topk``'s sites
    reaches through ``.sample()``, which leaves them unblocked. Block your own
    call to ``.sample()`` to hide them.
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
        """Draw ``num_samples`` independent k-hot subsets of the candidate pool.

        :param num_samples: Number of samples to draw; each draws its own
            Gumbel noise from the same underlying ``self.logits``.
        :raises ValueError: if ``num_samples`` is less than 1.
        :return: ``{candidate_name: tensor of shape (num_samples,)}``. Values
            are float, exactly ``{0., 1.}`` on the forward pass, carrying a
            straight-through gradient back to ``self.logits``.

        Pass these to :class:`~chirho.counterfactual.handlers.counterfactual.BatchedAction`
        as ``mask`` **uncast**. Chirho reads a floating point mask as a blend,
        ``mask * act + (1 - mask) * obs``, which is the same hard swap as a bool
        mask at these exact ``{0., 1.}`` values while keeping the mask on the
        autograd graph. ``.bool()`` anywhere on that path silently detaches it
        and the selection stops being learnable, since autograd refuses
        ``requires_grad`` on bool.

        Each tensor keeps whatever batch dimensions an enclosing
        ``pyro.plate`` or counterfactual handler adds, making it ``(*batch,
        num_samples)``. A consumer that indexes the leading dimension
        positionally needs the bare ``(num_samples,)``, so call this
        un-nested for one.
        """
        if num_samples < 1:
            raise ValueError(f"num_samples must be at least 1, got {num_samples}")
        with pyro.plate(f"{self.name}_draws", num_samples):
            selected = soft_topk(self.name, self.logits.expand(num_samples, -1), self.k, tau=self.tau, hard=True)
        # Index the candidate axis from the right: it is always last, while
        # leading batch dims come and go with the enclosing context.
        return {name: selected[..., i] for i, name in enumerate(self.candidate_names)}
