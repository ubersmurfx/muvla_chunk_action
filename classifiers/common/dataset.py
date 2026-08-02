"""Dataset schema, transition labels and deterministic episode-level splits."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

FEATURE_NAMES = (
    "overlap_l2_mean",
    "bid_lb",
    "vlm_l2_top",
    "causal_z_exec_l2",
    "cusum_exec_l2",
    "ema_dev_exec_l2",
    "memory_cos_dist",
    "memory_l2",
    "a7_cos_trans",
    "a14_trans",
    "a15_rot",
    "a16_grip",
)

DEFAULT_TASKS = (
    "RememberColor5-VLA-v0",
    "TakeItBack-VLA-v0",
    "ShellGamePush-VLA-v0",
)
SPLIT_SEED = 20260802
SPLIT_COUNTS = {"train": 70, "validation": 10, "test": 20}
DATASET_VERSION = 1

DELTA_PREFIX = "d_"
DELTA_FEATURE_NAMES = tuple(f"{DELTA_PREFIX}{name}" for name in FEATURE_NAMES)


def check_feature_names(names: Sequence[str]) -> tuple[str, ...]:
    """Accept any non-empty ordered subset of the canonical or delta metric names.

    A dataset view keeps the canonical order, never mixes levels with deltas and
    never repeats a column; anything else is a bug in the view builder.
    """
    resolved = tuple(str(name) for name in names)
    if not resolved:
        raise ValueError("feature_names must not be empty")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"duplicate feature names: {resolved}")
    for reference in (FEATURE_NAMES, DELTA_FEATURE_NAMES):
        if set(resolved) <= set(reference):
            order = [reference.index(name) for name in resolved]
            if order != sorted(order):
                raise ValueError(f"feature names are out of canonical order: {resolved}")
            return resolved
    raise ValueError(
        f"unknown feature names {resolved}; expected an ordered subset of "
        f"{FEATURE_NAMES} or of {DELTA_FEATURE_NAMES}"
    )


def labels_from_transition_ticks(length: int, ticks: Iterable[int]) -> np.ndarray:
    """Mark frames ``k-1`` and ``k`` for every transition tick ``k``."""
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
    """Deterministic per-task episode splits: 70 train / 10 val / 20 test."""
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
        names = check_feature_names(self.feature_names)
        if self.features.shape != (n, len(names)):
            raise ValueError(
                f"features must have shape ({n}, {len(names)}), got {self.features.shape}"
            )
        for name, arr in (
            ("tasks", self.tasks),
            ("episodes", self.episodes),
            ("seeds", self.seeds),
            ("steps", self.steps),
            ("splits", self.splits),
        ):
            if len(arr) != n:
                raise ValueError(f"{name} length {len(arr)} != {n}")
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

    def split_xy(self, split: str) -> tuple[np.ndarray, np.ndarray]:
        m = self.mask(split)
        return self.features[m], self.labels[m]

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
                features=data["features"],
                labels=data["labels"],
                tasks=data["tasks"],
                episodes=data["episodes"],
                seeds=data["seeds"],
                steps=data["steps"],
                splits=data["splits"],
                feature_names=tuple(data["feature_names"].tolist()),
            )
        bundle.validate()
        return bundle


def load_dataset(path: str | Path) -> ImportanceDatasetBundle:
    return ImportanceDatasetBundle.load(path)
