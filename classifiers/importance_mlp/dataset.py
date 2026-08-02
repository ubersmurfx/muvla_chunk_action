"""Pointwise torch dataset over the shared importance schema.

The schema, labels and splits live in :mod:`classifiers.common.dataset` — this
module only re-exports them so the package keeps a single source of truth, and
adds the frame-level ``Dataset`` the MLP trains on.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from classifiers.common.dataset import (
    DATASET_VERSION,
    DEFAULT_TASKS,
    FEATURE_NAMES,
    ImportanceDatasetBundle,
    SPLIT_COUNTS,
    SPLIT_SEED,
    assign_episode_splits,
    check_feature_names,
    labels_from_transition_ticks,
    load_dataset,
)

__all__ = [
    "DATASET_VERSION",
    "DEFAULT_TASKS",
    "FEATURE_NAMES",
    "FrameDataset",
    "ImportanceDatasetBundle",
    "SPLIT_COUNTS",
    "SPLIT_SEED",
    "assign_episode_splits",
    "check_feature_names",
    "labels_from_transition_ticks",
    "load_dataset",
]


class FrameDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.features[index], self.labels[index]
