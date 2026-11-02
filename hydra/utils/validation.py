"""Argument-validation helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

__all__ = ["check_mask_coverage"]


def check_mask_coverage(label: str, masks: Mapping[str, object], pool: Iterable[str]) -> None:
    """Raise if the keys of ``masks`` differ from ``pool``.

    Shared by :meth:`~hydra.pci.PCI.sample`,
    :meth:`~hydra.samplers.llm.LLMSampler.sample` and
    :meth:`~hydra.samplers.witnesses.WitnessSampler.sample`.

    :param label: Name of the mismatched argument, used verbatim in the
        message (e.g. ``"candidate_masks"``).
    :param masks: The mapping whose keys are checked.
    :param pool: The exact set of keys ``masks`` must cover.
    :raises ValueError: if ``set(masks) != set(pool)``.
    """
    pool_set = set(pool)
    mask_set = set(masks)
    if mask_set == pool_set:
        return
    missing = sorted(pool_set - mask_set)
    extra = sorted(mask_set - pool_set)
    raise ValueError(f"{label} must cover exactly its pool; missing {missing}, unexpected {extra}")
