#!/usr/bin/env python3
"""Build dataset.npz from traces_auto for XGBoost / CatBoost training.

Computes the canonical 12 metrics offline from ``steps.npz`` + ``memory.npz``
via ``scripts/chunk_metrics_cli.episode_from_trace``. ``vlm_l2_top`` is left as
NaN (traces do not store vision patches; tree models accept NaNs).

Labels: ``meta.json`` → ``transition_ticks`` → frames {k-1, k}.
Splits: 70 / 10 / 20 episodes per task (deterministic).

Example::

    cd ~/projects/uncertainty_vla/muVLA
    uv run python -m classifiers.extract_features \\
      --traces-root /home/daniil/projects/airi_summer_2026/muvla-lab/traces_auto \\
      --output-dir outputs/datasets/mikasa3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from classifiers.common.dataset import (  # noqa: E402
    DEFAULT_TASKS,
    FEATURE_NAMES,
    ImportanceDatasetBundle,
    SPLIT_COUNTS,
    SPLIT_SEED,
    assign_episode_splits,
    labels_from_transition_ticks,
)
from scripts.chunk_metrics_cli import EpisodeRef, episode_from_trace  # noqa: E402


def _episode_dirs(traces_root: Path, tasks: Sequence[str]) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for task in tasks:
        task_dir = traces_root / task
        if not task_dir.is_dir():
            raise FileNotFoundError(f"missing task dir: {task_dir}")
        episodes = sorted(p for p in task_dir.glob("ep*_seed*") if (p / "steps.npz").is_file())
        if len(episodes) != 100:
            raise ValueError(f"{task}: expected exactly 100 episodes, got {len(episodes)}")
        out[task] = episodes
    return out


def build_dataset(
    traces_root: str | Path,
    output_dir: str | Path,
    *,
    tasks: Sequence[str] = DEFAULT_TASKS,
    split_seed: int = SPLIT_SEED,
) -> Path:
    traces_root = Path(traces_root).resolve()
    output_dir = Path(output_dir).resolve()
    task_episodes = _episode_dirs(traces_root, tasks)

    split_input: dict[str, list[tuple[str, int]]] = {}
    episode_meta: dict[tuple[str, str], dict] = {}
    for task, episodes in task_episodes.items():
        split_input[task] = []
        for episode_dir in episodes:
            meta = json.loads((episode_dir / "meta.json").read_text())
            episode_meta[(task, episode_dir.name)] = meta
            split_input[task].append((episode_dir.name, int(meta["seed"])))
    split_map = assign_episode_splits(split_input, split_seed=split_seed)

    feature_parts, label_parts = [], []
    task_parts, episode_parts, seed_parts, step_parts, split_parts = [], [], [], [], []
    episode_manifest = []

    for task in tasks:
        for episode_dir in task_episodes[task]:
            meta = episode_meta[(task, episode_dir.name)]
            with np.load(episode_dir / "steps.npz") as stored:
                length = int(stored["actions"].shape[0])
            if int(meta["steps"]) != length:
                raise ValueError(
                    f"{episode_dir}: meta steps {meta['steps']} != actions length {length}"
                )

            ref = EpisodeRef(task, episode_dir.name, episode_dir, "trace")
            metrics = episode_from_trace(ref, list(FEATURE_NAMES))
            x = np.column_stack([metrics.columns[name] for name in FEATURE_NAMES]).astype(np.float32)

            y = labels_from_transition_ticks(length, meta.get("transition_ticks", []))
            split = split_map[(task, episode_dir.name)]

            feature_parts.append(x)
            label_parts.append(y)
            task_parts.append(np.full(length, task))
            episode_parts.append(np.full(length, episode_dir.name))
            seed_parts.append(np.full(length, int(meta["seed"]), dtype=np.int64))
            step_parts.append(np.arange(length, dtype=np.int32))
            split_parts.append(np.full(length, split))
            episode_manifest.append(
                {
                    "task": task,
                    "episode": episode_dir.name,
                    "seed": int(meta["seed"]),
                    "steps": length,
                    "positive": int(y.sum()),
                    "split": split,
                    "unavailable": sorted(metrics.unavailable),
                }
            )

    bundle = ImportanceDatasetBundle(
        features=np.concatenate(feature_parts),
        labels=np.concatenate(label_parts),
        tasks=np.concatenate(task_parts),
        episodes=np.concatenate(episode_parts),
        seeds=np.concatenate(seed_parts),
        steps=np.concatenate(step_parts),
        splits=np.concatenate(split_parts),
    )
    manifest = {
        "traces_root": str(traces_root),
        "feature_names": list(FEATURE_NAMES),
        "label_rule": "transition_ticks -> {k-1, k}",
        "vlm_l2_top": "nan (offline traces; no vision patches)",
        "split_seed": int(split_seed),
        "split_counts_per_task": dict(SPLIT_COUNTS),
        "tasks": list(tasks),
        "episodes": episode_manifest,
        "summary": {
            "num_episodes": len(episode_manifest),
            "num_frames": int(len(bundle.labels)),
            "num_positive": int(bundle.labels.sum()),
        },
    }
    return bundle.save(output_dir, manifest)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--traces-root",
        type=str,
        default="/home/daniil/projects/airi_summer_2026/muvla-lab/traces_auto",
    )
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument(
        "--tasks",
        nargs="+",
        default=list(DEFAULT_TASKS),
        help="env folders under traces-root",
    )
    p.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    args = p.parse_args(argv)

    path = build_dataset(
        args.traces_root,
        args.output_dir,
        tasks=args.tasks,
        split_seed=args.split_seed,
    )
    print(json.dumps({"dataset": str(path), "output_dir": args.output_dir}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
