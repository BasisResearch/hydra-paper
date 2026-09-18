"""Paired prompt datasets for causal patching experiments.

All concrete dataset classes satisfy :class:`PatchDataset` and return a
``(clean, alternative)`` tuple from their factory functions.
"""

from hydra.datasets.arithmetic_dataset import ArithmeticDataset, make_arithmetic_dataset
from hydra.datasets.entity_tracking_dataset import EntityTrackingDataset, make_entity_tracking_v2_dataset
from hydra.datasets.greater_than_dataset import GreaterThanDataset, make_greater_than_dataset
from hydra.datasets.induction_dataset import InductionDataset, make_induction_dataset
from hydra.datasets.ioi_dataset import IOIDataset, make_ioi_dataset
from hydra.datasets.patch_dataset import PatchDataset
from hydra.datasets.sva_dataset import SVADataset, make_sva_dataset

__all__ = [
    "PatchDataset",
    "IOIDataset",
    "make_ioi_dataset",
    "SVADataset",
    "make_sva_dataset",
    "ArithmeticDataset",
    "make_arithmetic_dataset",
    "GreaterThanDataset",
    "make_greater_than_dataset",
    "InductionDataset",
    "make_induction_dataset",
    "EntityTrackingDataset",
    "make_entity_tracking_v2_dataset",
]
