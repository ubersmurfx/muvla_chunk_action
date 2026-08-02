#!/usr/bin/env python3
"""Compare XGBoost / CatBoost / MLP on the same test set + one episode plot."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from classifiers.catboost.model import CatBoostImportanceClassifier
from classifiers.common.dataset import load_dataset
from classifiers.common.metrics import binary_metrics, event_recall_at_one
from classifiers.importance_mlp.model import ImportancePredictor
from classifiers.xgboost.model import XGBImportanceClassifier


def main() -> None:
    out = Path("outputs/inference_demo")
    out.mkdir(parents=True, exist_ok=True)

    # same features XGB/Cat were trained on; MLP used vlm=0 impute
    b = load_dataset("outputs/datasets/mikasa3/dataset.npz")
    b_mlp = load_dataset("outputs/datasets/mikasa3_vlm0/dataset.npz")
    te = b.mask("test")

    xgb = XGBImportanceClassifier.load("outputs/xgboost/mikasa3/model.json")
    cat = CatBoostImportanceClassifier.load("outputs/catboost/mikasa3/model.json")
    mlp = ImportancePredictor.load("outputs/importance_mlp/mikasa3/best.pt", device="cpu")

    X, y = b.features[te], b.labels[te]
    X_mlp = b_mlp.features[te]

    px = xgb.predict_proba(X)
    pc = cat.predict_proba(X)
    pm = np.asarray(mlp.predict_proba(X_mlp), dtype=np.float64)

    pred_x, pred_c = xgb.predict(X), cat.predict(X)
    pred_m = (pm >= float(mlp.threshold)).astype(np.uint8)

    mx = binary_metrics(y, px, xgb.threshold)
    mc = binary_metrics(y, pc, cat.threshold)
    mm = binary_metrics(y, pm, mlp.threshold)
    mx["event_recall_at_1"] = event_recall_at_one(y, pred_x, b.tasks[te], b.episodes[te])
    mc["event_recall_at_1"] = event_recall_at_one(y, pred_c, b.tasks[te], b.episodes[te])
    mm["event_recall_at_1"] = event_recall_at_one(y, pred_m, b.tasks[te], b.episodes[te])

    rows = [
        {"model": "xgboost", **{k: mx[k] for k in ("f1", "roc_auc", "pr_auc", "precision", "recall", "event_recall_at_1", "threshold")}},
        {"model": "catboost", **{k: mc[k] for k in ("f1", "roc_auc", "pr_auc", "precision", "recall", "event_recall_at_1", "threshold")}},
        {"model": "mlp", **{k: mm[k] for k in ("f1", "roc_auc", "pr_auc", "precision", "recall", "event_recall_at_1", "threshold")}},
    ]
    csv_path = out / "metrics_comparison.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    md_lines = [
        "| model | F1 | AUROC | PR-AUC | Precision | Recall | Event@1 |",
        "|-------|----|-------|--------|-----------|--------|---------|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['model']} | {r['f1']:.3f} | {r['roc_auc']:.3f} | {r['pr_auc']:.3f} | "
            f"{r['precision']:.3f} | {r['recall']:.3f} | {r['event_recall_at_1']:.3f} |"
        )
    md_path = out / "metrics_comparison.md"
    md_path.write_text("\n".join(md_lines) + "\n")

    task = "RememberColor5-VLA-v0"
    m = te & (b.tasks == task)
    ep = str(b.episodes[m][0])
    em = m & (b.episodes == ep)
    steps = b.steps[em]
    gt = b.labels[em].astype(float)
    feat = b.features[em]
    feat_mlp = b_mlp.features[em]
    sx = xgb.predict_proba(feat)
    sc = cat.predict_proba(feat)
    sm = np.asarray(mlp.predict_proba(feat_mlp), dtype=np.float64)

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.5), gridspec_kw={"height_ratios": [2.2, 1.3]})
    ax = axes[0]
    ax.fill_between(steps, 0, gt, step="mid", alpha=0.25, color="#2a9d8f", label="GT important")
    ax.plot(steps, sx, "-o", color="#e76f51", markersize=3.5, linewidth=1.6, label="XGBoost")
    ax.plot(steps, sc, "-s", color="#264653", markersize=3.5, linewidth=1.6, label="CatBoost")
    ax.plot(steps, sm, "-^", color="#9b2226", markersize=3.5, linewidth=1.6, label="MLP")
    ax.set_ylim(-0.05, 1.15)
    ax.set_xlim(float(steps.min()) - 0.5, float(steps.max()) + 0.5)
    ax.set_xlabel("step")
    ax.set_ylabel("P(important)")
    ax.set_title(f"{task} / {ep} — GT vs XGB / Cat / MLP")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    names = ["F1", "AUROC", "PR-AUC", "Precision", "Recall", "Event@1"]
    keys = ["f1", "roc_auc", "pr_auc", "precision", "recall", "event_recall_at_1"]
    x = np.arange(len(names))
    w = 0.26
    ax2.bar(x - w, [mx[k] for k in keys], w, color="#e76f51", label="XGBoost")
    ax2.bar(x, [mc[k] for k in keys], w, color="#264653", label="CatBoost")
    ax2.bar(x + w, [mm[k] for k in keys], w, color="#9b2226", label="MLP")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("score")
    ax2.set_title("Held-out test set (3 tasks × 20 episodes)")
    ax2.legend(loc="lower right")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    png = out / "metrics_overview_all.png"
    fig.savefig(png, dpi=160)
    plt.close(fig)

    summary = {"episode": {"task": task, "name": ep}, "test": {"xgboost": mx, "catboost": mc, "mlp": mm}}
    (out / "metrics_comparison.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    print(md_path.read_text())
    print(f"wrote {png}")
    print(f"wrote {csv_path}")
    print(f"wrote {md_path}")


if __name__ == "__main__":
    main()
