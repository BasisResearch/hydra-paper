"""Argument-validation helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping

__all__ = ["check_mask_coverage"]


def check_mask_coverage(label: str, masks: Mapping[str, object], pool: Iterable[str]) -> None:
    """Raise if the keys of ``masks`` differ from ``pool``.

    :param label: Name of the checked argument, used verbatim in the
        message (e.g. ``"candidate_masks"``).
    :param masks: Mapping whose keys are checked.
    :param pool: The exact set of keys ``masks`` must have.
    :raises ValueError: if ``set(masks) != set(pool)``.
    """
    pool_set = set(pool)
    mask_set = set(masks)
    if mask_set == pool_set:
        return
    missing = sorted(pool_set - mask_set)
    extra = sorted(mask_set - pool_set)
    raise ValueError(f"{label} must cover exactly its pool; missing {missing}, unexpected {extra}")
