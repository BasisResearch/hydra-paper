"""Shared argument-validation helpers with no home of their own."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

__all__ = ["check_mask_coverage"]


def check_mask_coverage(label: str, masks: Mapping[str, object], pool: Iterable[str]) -> None:
    """Raise if ``masks``'s keys don't exactly match ``pool``.

    Every mask-accepting entry point (:meth:`~hydra.pci.PCI.sample`,
    :meth:`~hydra.samplers.llm.LLMSampler.sample`,
    :meth:`~hydra.samplers.witnesses.WitnessSampler.sample`) takes a pool of
    site names on one side and a caller-supplied ``{site: mask}`` mapping on
    the other, and none of them tolerates a mismatch: a missing site leaves a
    hole chirho's ``do()`` never fills, and an extra one names something the
    pool never asked for. This is the one place that check happens, so the
    resulting message reads the same everywhere it fires.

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
