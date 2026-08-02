"""Episode grouping and padded batching for the common importance dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from classifiers.common.dataset import ImportanceDatasetBundle


@dataclass(frozen=True)
class EpisodeSequence:
    features: np.ndarray
    labels: np.ndarray
    task: str
    episode: str
    seed: int

    @property
    def length(self) -> int:
        return int(len(self.labels))


class EpisodeSequenceDataset(Dataset):
    """One item per complete episode; no sequence crosses a split boundary."""

    def __init__(
        self,
        bundle: ImportanceDatasetBundle,
        split: str,
        *,
        features: Optional[np.ndarray] = None,
    ):
        if split not in ("train", "validation", "test"):
            raise ValueError(f"unknown split: {split}")
        values = bundle.features if features is None else np.asarray(features, dtype=np.float32)
        if values.shape != bundle.features.shape:
            raise ValueError(f"features shape {values.shape} != {bundle.features.shape}")
        keys = np.char.add(np.char.add(bundle.tasks.astype(str), "/"), bundle.episodes.astype(str))
        self.episodes: list[EpisodeSequence] = []
        for key in sorted(np.unique(keys[bundle.mask(split)]).tolist()):
            indices = np.flatnonzero(keys == key)
            episode_splits = np.unique(bundle.splits[indices])
            if episode_splits.tolist() != [split]:
                raise ValueError(f"episode {key} leaks across splits: {episode_splits.tolist()}")
            order = np.argsort(bundle.steps[indices], kind="stable")
            indices = indices[order]
            expected = np.arange(len(indices), dtype=bundle.steps.dtype)
            if not np.array_equal(bundle.steps[indices], expected):
                raise ValueError(f"episode {key} steps are not contiguous from zero")
            tasks = np.unique(bundle.tasks[indices])
            names = np.unique(bundle.episodes[indices])
            seeds = np.unique(bundle.seeds[indices])
            if len(tasks) != 1 or len(names) != 1 or len(seeds) != 1:
                raise ValueError(f"episode {key} metadata is inconsistent")
            self.episodes.append(
                EpisodeSequence(
                    features=np.asarray(values[indices], dtype=np.float32),
                    labels=np.asarray(bundle.labels[indices], dtype=np.float32),
                    task=str(tasks[0]),
                    episode=str(names[0]),
                    seed=int(seeds[0]),
                )
            )

    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: int) -> EpisodeSequence:
        return self.episodes[index]


def collate_episode_sequences(items: list[EpisodeSequence]) -> dict[str, Any]:
    if not items:
        raise ValueError("cannot collate an empty batch")
    lengths = torch.tensor([item.length for item in items], dtype=torch.long)
    max_length = int(lengths.max())
    width = int(items[0].features.shape[1])
    features = torch.zeros((len(items), max_length, width), dtype=torch.float32)
    labels = torch.zeros((len(items), max_length), dtype=torch.float32)
    mask = torch.zeros((len(items), max_length), dtype=torch.bool)
    for row, item in enumerate(items):
        length = item.length
        features[row, :length] = torch.from_numpy(item.features)
        labels[row, :length] = torch.from_numpy(item.labels)
        mask[row, :length] = True
    return {
        "features": features,
        "labels": labels,
        "mask": mask,
        "lengths": lengths,
        "tasks": [item.task for item in items],
        "episodes": [item.episode for item in items],
        "seeds": [item.seed for item in items],
    }
