"""Shared training loop for boost classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from classifiers.common.dataset import ImportanceDatasetBundle, load_dataset
from classifiers.common.metrics import best_f1_threshold, binary_metrics, event_recall_at_one


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def run_training(
    *,
    dataset: str | Path,
    out: str | Path,
    fit_fn: Callable[..., Any],
    backend_name: str,
) -> dict[str, Any]:
    """Load dataset.npz, fit model, pick F1 threshold on val, evaluate test, save."""
    bundle = load_dataset(dataset)
    X_tr, y_tr = bundle.split_xy("train")
    X_va, y_va = bundle.split_xy("validation")
    X_te, y_te = bundle.split_xy("test")

    model = fit_fn(X_tr, y_tr, X_va, y_va, feature_names=tuple(bundle.feature_names))
    val_proba = model.predict_proba(X_va)
    threshold, val_metrics = best_f1_threshold(y_va, val_proba)
    model.threshold = float(threshold)

    test_proba = model.predict_proba(X_te)
    test_pred = model.predict(X_te)
    test_metrics = binary_metrics(y_te, test_proba, threshold)
    te = bundle.mask("test")
    test_metrics["event_recall_at_1"] = event_recall_at_one(
        bundle.labels[te], test_pred, bundle.tasks[te], bundle.episodes[te]
    )

    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = model.save(out_dir / "model.json")

    summary = {
        "backend": backend_name,
        "dataset": str(Path(dataset).resolve()),
        "model": str(model_path),
        "feature_names": list(model.feature_names),
        "threshold": float(threshold),
        "n_train": int(len(y_tr)),
        "n_validation": int(len(y_va)),
        "n_test": int(len(y_te)),
        "n_train_pos": int(np.sum(y_tr == 1)),
        "feature_importances": getattr(model, "feature_importances_", None) or {},
        "validation": val_metrics,
        "test": test_metrics,
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(_json_safe(summary), indent=2, sort_keys=True))
    return summary
