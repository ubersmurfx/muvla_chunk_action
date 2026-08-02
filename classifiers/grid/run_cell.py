#!/usr/bin/env python3
"""Train one grid cell at one seed and score it.

Writes ``result.json`` (config + validation + test overall + test by task) and
``test_probabilities.npz`` (per-frame probabilities, which the four-colour
episode plots are drawn from). Re-running a finished cell is a no-op unless
``--force`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from classifiers.common.dataset import ImportanceDatasetBundle, load_dataset  # noqa: E402
from classifiers.common.metrics import (  # noqa: E402
    best_f1_threshold,
    binary_metrics,
    event_recall_at_one,
)
from classifiers.common.views import build_view, view_manifest  # noqa: E402
from classifiers.grid.backends import fit_and_predict  # noqa: E402
from classifiers.grid.spec import Cell, Family, parse_cell_id  # noqa: E402

DEFAULT_DATASET = "outputs/importance_lstm/datasets/mikasa3/dataset.npz"


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def family_dir(out_root: str | Path, family: Family) -> Path:
    """Everything about one grid point lives here: view, weights and figures."""
    return Path(out_root) / "families" / family.family_id


def view_dir(out_root: str | Path, family: Family) -> Path:
    return family_dir(out_root, family)


def cell_dir(out_root: str | Path, cell: Cell) -> Path:
    return family_dir(out_root, cell.family) / cell.backend


def run_dir(out_root: str | Path, cell: Cell, seed: int) -> Path:
    return cell_dir(out_root, cell) / f"seed{seed}"


def materialize_view(
    base: ImportanceDatasetBundle,
    family: Family,
    out_root: str | Path,
) -> tuple[ImportanceDatasetBundle, Path]:
    """Build the family's view once and cache it as a normal dataset.npz."""
    directory = view_dir(out_root, family)
    path = directory / "dataset.npz"
    if path.is_file():
        return load_dataset(path), path
    view = build_view(base, group=family.group, vector=family.vector, tasks=family.tasks)
    manifest = view_manifest(view, group=family.group, vector=family.vector, tasks=family.tasks)
    view.save(directory, manifest)
    return view, path


def score_split(
    view: ImportanceDatasetBundle,
    rows: np.ndarray,
    probability: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    labels = view.labels[rows]
    metrics = binary_metrics(labels, probability, threshold)
    prediction = np.zeros(len(probability), dtype=np.uint8)
    finite = np.isfinite(probability)
    prediction[finite] = (probability[finite] >= threshold).astype(np.uint8)
    metrics["event_recall_at_1"] = event_recall_at_one(
        labels, prediction, view.tasks[rows], view.episodes[rows]
    )
    return metrics


def run(
    cell: Cell,
    seed: int,
    *,
    dataset: str | Path,
    out_root: str | Path,
    device: Optional[str] = None,
    force: bool = False,
) -> dict[str, Any]:
    destination = run_dir(out_root, cell, seed)
    result_path = destination / "result.json"
    if result_path.is_file() and not force:
        return json.loads(result_path.read_text())

    base = load_dataset(dataset)
    view, view_path = materialize_view(base, cell.family, out_root)
    destination.mkdir(parents=True, exist_ok=True)

    fitted = fit_and_predict(
        cell.backend,
        view,
        view_path,
        destination / "model",
        seed=seed,
        device=device,
    )
    rows = fitted["rows"]
    probabilities = fitted["probabilities"]

    # One threshold rule for every backend: best validation F1, applied to test.
    threshold, validation = best_f1_threshold(
        view.labels[rows["validation"]], probabilities["validation"]
    )
    test = score_split(view, rows["test"], probabilities["test"], threshold)
    by_task = {}
    test_tasks = view.tasks[rows["test"]].astype(str)
    for task in sorted(np.unique(test_tasks).tolist()):
        local = np.flatnonzero(test_tasks == task)
        by_task[task] = score_split(
            view, rows["test"][local], probabilities["test"][local], threshold
        )

    np.savez(
        destination / "test_probabilities.npz",
        probabilities=probabilities["test"].astype(np.float32),
        labels=view.labels[rows["test"]].astype(np.uint8),
        tasks=view.tasks[rows["test"]].astype(str),
        episodes=view.episodes[rows["test"]].astype(str),
        steps=view.steps[rows["test"]].astype(np.int32),
        threshold=np.asarray(threshold, dtype=np.float32),
    )

    result = _json_safe(
        {
            "cell_id": cell.cell_id,
            "family_id": cell.family.family_id,
            "group": cell.group,
            "data": cell.data,
            "vector": cell.vector,
            "backend": cell.backend,
            "seed": int(seed),
            "device": device,
            "dataset": str(Path(dataset).resolve()),
            "view": str(view_path),
            "feature_names": list(view.feature_names),
            "num_features": len(view.feature_names),
            "checkpoint": fitted["checkpoint"],
            "threshold": float(threshold),
            "validation": validation,
            "test": test,
            "test_by_task": by_task,
        }
    )
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--out-root", default="outputs/grid")
    parser.add_argument("--device")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    result = run(
        parse_cell_id(args.cell_id),
        args.seed,
        dataset=args.dataset,
        out_root=args.out_root,
        device=args.device,
        force=args.force,
    )
    print(json.dumps({key: result[key] for key in ("cell_id", "seed", "threshold", "test")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
