"""Views of the canonical dataset: metric group x task subset x level/delta vector.

A view is a plain :class:`ImportanceDatasetBundle` with fewer columns (and, for
``delta``, differenced columns), so every existing backend trains on it unchanged.
Row order, labels, splits and episode metadata are carried through untouched.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from classifiers.common.dataset import (
    DEFAULT_TASKS,
    DELTA_PREFIX,
    FEATURE_NAMES,
    ImportanceDatasetBundle,
)

METRIC_GROUPS: dict[str, tuple[str, ...]] = {
    "action": (
        "overlap_l2_mean",
        "bid_lb",
        "a7_cos_trans",
        "a14_trans",
        "a15_rot",
        "a16_grip",
    ),
    "vlm_memory": (
        "vlm_l2_top",
        "memory_cos_dist",
        "memory_l2",
    ),
    "cumulative": (
        "causal_z_exec_l2",
        "cusum_exec_l2",
        "ema_dev_exec_l2",
    ),
    "all12": FEATURE_NAMES,
}

DATA_CONFIGS: dict[str, tuple[str, ...]] = {
    "remembercolor5": ("RememberColor5-VLA-v0",),
    "takeitback": ("TakeItBack-VLA-v0",),
    "shellgamepush": ("ShellGamePush-VLA-v0",),
    "all3": DEFAULT_TASKS,
}

VECTOR_KINDS = ("level", "delta")


def group_columns(group: str) -> tuple[str, ...]:
    """Canonically ordered column names of a metric group."""
    if group not in METRIC_GROUPS:
        raise ValueError(f"unknown metric group {group!r}; expected one of {sorted(METRIC_GROUPS)}")
    names = METRIC_GROUPS[group]
    return tuple(name for name in FEATURE_NAMES if name in names)


def episode_deltas(
    values: np.ndarray,
    tasks: np.ndarray,
    episodes: np.ndarray,
    steps: np.ndarray,
) -> np.ndarray:
    """Per-episode first differences; the first frame of every episode is NaN.

    Frames are differenced in ``steps`` order regardless of how the rows are laid
    out, and the result is written back into the caller's row order.
    """
    out = np.full(values.shape, np.nan, dtype=np.float32)
    keys = np.char.add(np.char.add(tasks.astype(str), "/"), episodes.astype(str))
    for key in np.unique(keys):
        rows = np.flatnonzero(keys == key)
        rows = rows[np.argsort(steps[rows], kind="stable")]
        if len(rows) > 1:
            out[rows[1:]] = values[rows[1:]] - values[rows[:-1]]
    return out


def build_view(
    bundle: ImportanceDatasetBundle,
    *,
    group: str,
    vector: str,
    tasks: Sequence[str],
) -> ImportanceDatasetBundle:
    """Select a metric group, a task subset and the level or delta vector."""
    if vector not in VECTOR_KINDS:
        raise ValueError(f"unknown vector kind {vector!r}; expected one of {VECTOR_KINDS}")
    requested = tuple(str(task) for task in tasks)
    if not requested:
        raise ValueError("tasks must not be empty")
    present = set(bundle.tasks.astype(str).tolist())
    missing = [task for task in requested if task not in present]
    if missing:
        raise ValueError(f"tasks not present in dataset: {missing}")

    columns = group_columns(group)
    indices = [bundle.feature_names.index(name) for name in columns]
    rows = np.isin(bundle.tasks.astype(str), requested)
    if not rows.any():
        raise ValueError(f"no frames left after filtering to {requested}")

    features = np.asarray(bundle.features[rows][:, indices], dtype=np.float32)
    view = ImportanceDatasetBundle(
        features=features,
        labels=bundle.labels[rows],
        tasks=bundle.tasks[rows],
        episodes=bundle.episodes[rows],
        seeds=bundle.seeds[rows],
        steps=bundle.steps[rows],
        splits=bundle.splits[rows],
        feature_names=columns,
    )
    if vector == "delta":
        view.features = episode_deltas(view.features, view.tasks, view.episodes, view.steps)
        view.feature_names = tuple(f"{DELTA_PREFIX}{name}" for name in columns)
    view.validate()
    return view


def view_manifest(
    view: ImportanceDatasetBundle,
    *,
    group: str,
    vector: str,
    tasks: Sequence[str],
) -> dict:
    """Provenance and split census stored next to a materialized view."""
    census = {}
    for split in ("train", "validation", "test"):
        mask = view.mask(split)
        keys = np.char.add(view.tasks[mask].astype(str), view.episodes[mask].astype(str))
        census[split] = {
            "frames": int(mask.sum()),
            "positive": int(view.labels[mask].sum()),
            "episodes": int(len(np.unique(keys))),
        }
    return {
        "group": group,
        "vector": vector,
        "tasks": list(tasks),
        "feature_names": list(view.feature_names),
        "num_features": len(view.feature_names),
        "splits": census,
        "finite_per_feature": np.isfinite(view.features).sum(axis=0).astype(int).tolist(),
    }
