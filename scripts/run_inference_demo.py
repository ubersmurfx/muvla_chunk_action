#!/usr/bin/env python3
"""Run inference on the held-out test split + one demo episode."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from classifiers.catboost.model import CatBoostImportanceClassifier
from classifiers.common.dataset import load_dataset
from classifiers.common.metrics import binary_metrics, event_recall_at_one
from classifiers.xgboost.model import XGBImportanceClassifier


def main() -> None:
    b = load_dataset("outputs/datasets/mikasa3/dataset.npz")
    te = b.mask("test")

    xgb = XGBImportanceClassifier.load("outputs/xgboost/mikasa3/model.json")
    cat = CatBoostImportanceClassifier.load("outputs/catboost/mikasa3/model.json")

    X, y = b.features[te], b.labels[te]
    px, pc = xgb.predict_proba(X), cat.predict_proba(X)
    pred_x, pred_c = xgb.predict(X), cat.predict(X)

    mx = binary_metrics(y, px, xgb.threshold)
    mc = binary_metrics(y, pc, cat.threshold)
    mx["event_recall_at_1"] = event_recall_at_one(y, pred_x, b.tasks[te], b.episodes[te])
    mc["event_recall_at_1"] = event_recall_at_one(y, pred_c, b.tasks[te], b.episodes[te])

    task = "RememberColor5-VLA-v0"
    m = te & (b.tasks == task)
    ep = str(b.episodes[m][0])
    em = m & (b.episodes == ep)
    feat = b.features[em]
    gt = b.labels[em].astype(np.uint8)
    steps = b.steps[em]

    out = Path("outputs/inference_demo")
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "features.npy", feat)
    np.save(out / "gt.npy", gt)
    xgb_pred = xgb.predict(feat)
    cat_pred = cat.predict(feat)
    np.save(out / "xgb_pred.npy", xgb_pred)
    np.save(out / "cat_pred.npy", cat_pred)
    np.save(out / "xgb_proba.npy", xgb.predict_proba(feat).astype(np.float32))
    np.save(out / "cat_proba.npy", cat.predict_proba(feat).astype(np.float32))

    summary = {
        "episode": {
            "task": task,
            "name": ep,
            "T": int(len(gt)),
            "gt_positives": int(gt.sum()),
            "xgb_positives": int(xgb_pred.sum()),
            "cat_positives": int(cat_pred.sum()),
        },
        "steps": steps.tolist(),
        "gt": gt.astype(int).tolist(),
        "xgb_pred": xgb_pred.astype(int).tolist(),
        "cat_pred": cat_pred.astype(int).tolist(),
        "test_set": {"xgboost": mx, "catboost": mc},
        "artifacts": str(out.resolve()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")

    print("=== episode", task, ep, "T=", len(gt))
    print("steps ", steps.tolist())
    print("gt    ", gt.astype(int).tolist())
    print("xgb   ", xgb_pred.astype(int).tolist())
    print("cat   ", cat_pred.astype(int).tolist())
    print("=== test set")
    print("xgboost F1", round(mx["f1"], 3), "AUROC", round(mx["roc_auc"], 3), "event@1", mx["event_recall_at_1"])
    print("catboost F1", round(mc["f1"], 3), "AUROC", round(mc["roc_auc"], 3), "event@1", mc["event_recall_at_1"])
    print("wrote", out)


if __name__ == "__main__":
    main()
