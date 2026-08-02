"""Score already-trained grid checkpoints on tasks they never saw.

Nothing is retrained. For every seed of a cell the saved checkpoint is reloaded and
applied to *all* frames of a dataset built from other environments; the per-frame
probabilities are written in the same ``test_probabilities.npz`` layout the sweep
uses, under a separate out-root, so ``collect``-style tooling and
:mod:`classifiers.grid.make_gif` read them unchanged.

The decision threshold is carried over from the in-distribution validation split of
the same cell -- that is what deploying the model on a new environment would do.

    uv run --python 3.10 python -m classifiers.grid.zeroshot \
      --dataset outputs/zeroshot/datasets/unseen3 \
      --cells all12__all3__level__lstm all12__all3__level__catboost \
              all12__all3__delta__xgboost \
      --out-root outputs/zeroshot
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from classifiers.common.dataset import ImportanceDatasetBundle, load_dataset
from classifiers.common.metrics import _average_precision, event_recall_at_one
from classifiers.common.views import build_view
from classifiers.grid.plots import family_dir
from classifiers.grid.spec import SEEDS, Cell

TRAINED_ROOT = Path("outputs/grid")


def _keep(view: ImportanceDatasetBundle, mask: np.ndarray) -> ImportanceDatasetBundle:
    return replace(
        view,
        features=view.features[mask],
        labels=view.labels[mask],
        tasks=view.tasks[mask],
        episodes=view.episodes[mask],
        seeds=view.seeds[mask],
        steps=view.steps[mask],
        splits=view.splits[mask],
    )


def _load_predictor(cell: Cell, seed_dir: Path, device: str):
    """Reload one saved checkpoint and return ``predict(features, view, rows)``."""
    if cell.backend == "lstm":
        from classifiers.importance_lstm.model import ImportanceLSTMPredictor

        predictor = ImportanceLSTMPredictor.load(seed_dir / "model" / "best.pt", device=device)

        def predict(view, rows):
            # One reset per episode, exactly as the sweep scored its own test split.
            out = np.full(len(rows), np.nan, dtype=np.float64)
            keys = np.char.add(
                np.char.add(view.tasks[rows].astype(str), "/"), view.episodes[rows].astype(str)
            )
            for key in np.unique(keys):
                local = np.flatnonzero(keys == key)
                local = local[np.argsort(view.steps[rows][local], kind="stable")]
                out[local] = np.asarray(
                    predictor.predict_episode(view.features[rows][local], reset=True),
                    dtype=np.float64,
                )
            return out

        return predict

    if cell.backend == "mlp":
        from classifiers.importance_mlp.model import ImportancePredictor

        predictor = ImportancePredictor.load(seed_dir / "model" / "best.pt", device=device)
        return lambda view, rows: np.asarray(
            predictor.predict_proba(view.features[rows]), dtype=np.float64
        ).reshape(-1)

    if cell.backend == "xgboost":
        from classifiers.xgboost.model import XGBImportanceClassifier as Classifier
    elif cell.backend == "catboost":
        from classifiers.catboost.model import CatBoostImportanceClassifier as Classifier
    else:
        raise ValueError(f"unknown backend {cell.backend!r}")

    model = Classifier.load(seed_dir / "model" / "model.json")
    return lambda view, rows: np.asarray(
        model.predict_proba(view.features[rows]), dtype=np.float64
    ).reshape(-1)


def _trained_threshold(cell: Cell, seed: int) -> float:
    """The threshold this seed picked on its own (in-distribution) validation split."""
    stored = TRAINED_ROOT / "families" / cell.family.family_id / cell.backend / f"seed{seed}"
    with np.load(stored / "test_probabilities.npz", allow_pickle=False) as data:
        return float(data["threshold"])


def score_cell(
    cell_id: str,
    dataset: Path,
    out_root: Path,
    *,
    seeds: Sequence[int] = SEEDS,
    device: str = "cpu",
    split: Optional[str] = None,
) -> dict[str, Any]:
    cell = Cell(*cell_id.split("__"))
    bundle = load_dataset(dataset)
    # Every task in the dataset is scored: none of them is in the cell's training data.
    scored_tasks = sorted(set(bundle.tasks.astype(str).tolist()))
    view = build_view(bundle, group=cell.group, vector=cell.vector, tasks=scored_tasks)
    if split is not None:
        # Only needed for the in-distribution control, where the training episodes of
        # the very same checkpoints are present and must be excluded. Splits are
        # episode-level, so the already-computed deltas stay correct.
        view = _keep(view, view.mask(split))
    rows = np.arange(len(view.labels))

    destination = family_dir(out_root, cell.family) / cell.backend
    per_seed = []
    for seed in seeds:
        seed_dir = TRAINED_ROOT / "families" / cell.family.family_id / cell.backend / f"seed{seed}"
        if not seed_dir.is_dir():
            raise FileNotFoundError(f"no trained checkpoint at {seed_dir}")
        predict = _load_predictor(cell, seed_dir, device)
        probability = predict(view, rows)
        threshold = _trained_threshold(cell, seed)

        out_dir = destination / f"seed{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "test_probabilities.npz",
            probabilities=probability.astype(np.float32),
            labels=view.labels.astype(np.uint8),
            tasks=view.tasks.astype(str),
            episodes=view.episodes.astype(str),
            steps=view.steps.astype(np.int32),
            threshold=np.float32(threshold),
        )
        per_seed.append({"seed": int(seed), "threshold": threshold,
                         **_metrics(view, probability, threshold)})
        print(f"  seed{seed}: PR-AUC {per_seed[-1]['pr_auc_full']:.3f} "
              f"(dropped-NaN {per_seed[-1]['pr_auc_dropped']:.3f})")

    summary = {
        "cell_id": cell_id,
        "dataset": str(dataset),
        "trained_on": list(cell.family.tasks),
        "scored_on": sorted(set(view.tasks.astype(str).tolist())),
        "num_frames": int(len(view.labels)),
        "num_positive": int(view.labels.sum()),
        "seeds": per_seed,
        "mean": {
            key: float(np.mean([run[key] for run in per_seed]))
            for key in per_seed[0]
            if key not in ("seed",)
        },
        "std": {
            key: float(np.std([run[key] for run in per_seed]))
            for key in per_seed[0]
            if key not in ("seed",)
        },
        "per_task": _per_task(view, cell, per_seed, destination, seeds),
    }
    (destination / "zeroshot_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def _metrics(view, probability: np.ndarray, threshold: float) -> dict[str, float]:
    labels = view.labels.astype(np.uint8)
    finite = np.isfinite(probability)
    filled = np.where(finite, probability, 0.0)
    predicted = (filled >= threshold).astype(np.uint8)
    return {
        "pr_auc_full": float(_average_precision(labels, filled)),
        "pr_auc_dropped": float(_average_precision(labels[finite], probability[finite])),
        "event_recall_at_1": float(
            event_recall_at_one(labels, predicted, view.tasks, view.episodes)
        ),
        "positive_rate": float(labels.mean()),
    }


def _per_task(view, cell: Cell, per_seed, destination: Path, seeds) -> dict[str, Any]:
    """Same metrics restricted to each scored environment."""
    tasks = view.tasks.astype(str)
    stacked = []
    for seed in seeds:
        with np.load(destination / f"seed{seed}" / "test_probabilities.npz") as data:
            stacked.append(data["probabilities"].astype(np.float64))
    values = np.vstack(stacked)
    out: dict[str, Any] = {}
    for task in sorted(set(tasks.tolist())):
        mask = tasks == task
        rows = []
        for index, seed in enumerate(seeds):
            probability = values[index][mask]
            labels = view.labels[mask].astype(np.uint8)
            finite = np.isfinite(probability)
            filled = np.where(finite, probability, 0.0)
            threshold = per_seed[index]["threshold"]
            rows.append({
                "pr_auc_full": float(_average_precision(labels, filled)),
                "event_recall_at_1": float(event_recall_at_one(
                    labels, (filled >= threshold).astype(np.uint8),
                    view.tasks[mask], view.episodes[mask])),
            })
        out[task] = {
            "frames": int(mask.sum()),
            "positive": int(view.labels[mask].sum()),
            "pr_auc_full": float(np.mean([r["pr_auc_full"] for r in rows])),
            "pr_auc_full_std": float(np.std([r["pr_auc_full"] for r in rows])),
            "event_recall_at_1": float(np.mean([r["event_recall_at_1"] for r in rows])),
        }
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cells", nargs="+", required=True)
    parser.add_argument("--out-root", type=Path, default=Path("outputs/zeroshot"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default=None, choices=("train", "validation", "test"),
                        help="score only this split (used for the in-distribution control)")
    args = parser.parse_args(argv)

    for cell_id in args.cells:
        print(f"== {cell_id}")
        summary = score_cell(cell_id, args.dataset, args.out_root, device=args.device,
                             split=args.split)
        print(f"  mean PR-AUC {summary['mean']['pr_auc_full']:.3f}"
              f" ± {summary['std']['pr_auc_full']:.3f}"
              f"   Event@1 {summary['mean']['event_recall_at_1']:.3f}")
        for task, values in summary["per_task"].items():
            print(f"    {task:34s} PR-AUC {values['pr_auc_full']:.3f}"
                  f" ± {values['pr_auc_full_std']:.3f}   Event@1 {values['event_recall_at_1']:.3f}"
                  f"   ({values['positive']}/{values['frames']} positive)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
