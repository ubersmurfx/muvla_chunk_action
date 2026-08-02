"""Dataset schema, transition labels and deterministic episode-level splits."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .model import FEATURE_NAMES

DEFAULT_TASKS = (
    "RememberColor5-VLA-v0",
    "TakeItBack-VLA-v0",
    "ShellGamePush-VLA-v0",
)
SPLIT_SEED = 20260802
SPLIT_COUNTS = {"train": 70, "validation": 10, "test": 20}
DATASET_VERSION = 1


def labels_from_transition_ticks(length: int, ticks: Iterable[int]) -> np.ndarray:
    if length < 1:
        raise ValueError("episode length must be positive")
    labels = np.zeros(length, dtype=np.uint8)
    for raw in ticks:
        tick = int(raw)
        if tick < 0 or tick >= length:
            raise ValueError(f"transition tick {tick} outside episode [0, {length})")
        labels[tick] = 1
        if tick > 0:
            labels[tick - 1] = 1
    return labels


def assign_episode_splits(
    episodes_by_task: Mapping[str, Sequence[tuple[str, int]]],
    *,
    split_seed: int = SPLIT_SEED,
    counts: Mapping[str, int] = SPLIT_COUNTS,
) -> dict[tuple[str, str], str]:
    total = sum(int(v) for v in counts.values())
    out: dict[tuple[str, str], str] = {}
    for task, episodes in episodes_by_task.items():
        if len(episodes) != total:
            raise ValueError(f"{task}: expected {total} episodes, got {len(episodes)}")
        unique = {(str(name), int(seed)) for name, seed in episodes}
        if len(unique) != len(episodes):
            raise ValueError(f"{task}: duplicate episode name/seed")
        ranked = sorted(
            unique,
            key=lambda item: hashlib.sha256(
                f"{task}:{item[1]}:{split_seed}".encode("utf-8")
            ).hexdigest(),
        )
        cursor = 0
        for split in ("train", "validation", "test"):
            for name, _seed in ranked[cursor : cursor + int(counts[split])]:
                out[(task, name)] = split
            cursor += int(counts[split])
    return out


@dataclass
class ImportanceDatasetBundle:
    features: np.ndarray
    labels: np.ndarray
    tasks: np.ndarray
    episodes: np.ndarray
    seeds: np.ndarray
    steps: np.ndarray
    splits: np.ndarray
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def validate(self) -> None:
        n = len(self.labels)
        if self.features.shape != (n, 12):
            raise ValueError(f"features must have shape ({n}, 12), got {self.features.shape}")
        for name, arr in (
            ("tasks", self.tasks), ("episodes", self.episodes), ("seeds", self.seeds),
            ("steps", self.steps), ("splits", self.splits),
        ):
            if len(arr) != n:
                raise ValueError(f"{name} length {len(arr)} != {n}")
        if tuple(self.feature_names) != FEATURE_NAMES:
            raise ValueError("dataset feature order does not match canonical 12 metrics")
        if not np.isin(self.labels, [0, 1]).all():
            raise ValueError("labels must be binary")
        if not np.isin(self.splits, ["train", "validation", "test"]).all():
            raise ValueError("unknown split value")
        keys = np.char.add(np.char.add(self.tasks.astype(str), "/"), self.episodes.astype(str))
        for key in np.unique(keys):
            if len(np.unique(self.splits[keys == key])) != 1:
                raise ValueError(f"episode {key} leaks across splits")

    def mask(self, split: str) -> np.ndarray:
        return self.splits == split

    def save(self, output_dir: str | Path, manifest: Mapping) -> Path:
        self.validate()
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        path = output / "dataset.npz"
        np.savez(
            path,
            features=self.features.astype(np.float32),
            labels=self.labels.astype(np.uint8),
            tasks=self.tasks.astype(str),
            episodes=self.episodes.astype(str),
            seeds=self.seeds.astype(np.int64),
            steps=self.steps.astype(np.int32),
            splits=self.splits.astype(str),
            feature_names=np.asarray(self.feature_names),
        )
        payload = {"version": DATASET_VERSION, "dataset": str(path), **dict(manifest)}
        (output / "manifest.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ImportanceDatasetBundle":
        path = Path(path)
        if path.is_dir():
            path = path / "dataset.npz"
        with np.load(path, allow_pickle=False) as data:
            bundle = cls(
                features=data["features"], labels=data["labels"], tasks=data["tasks"],
                episodes=data["episodes"], seeds=data["seeds"], steps=data["steps"],
                splits=data["splits"], feature_names=tuple(data["feature_names"].tolist()),
            )
        bundle.validate()
        return bundle


class FrameDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.features[index], self.labels[index]

