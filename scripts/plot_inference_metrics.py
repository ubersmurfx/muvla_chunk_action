#!/usr/bin/env python3
"""Plot GT vs predictions for one episode + test-set metric bars."""
from __future__ import annotations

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
from classifiers.xgboost.model import XGBImportanceClassifier


def main() -> None:
    out = Path("outputs/inference_demo")
    out.mkdir(parents=True, exist_ok=True)

    b = load_dataset("outputs/datasets/mikasa3/dataset.npz")
    te = b.mask("test")
    xgb = XGBImportanceClassifier.load("outputs/xgboost/mikasa3/model.json")
    cat = CatBoostImportanceClassifier.load("outputs/catboost/mikasa3/model.json")

    X, y = b.features[te], b.labels[te]
    mx = binary_metrics(y, xgb.predict_proba(X), xgb.threshold)
    mc = binary_metrics(y, cat.predict_proba(X), cat.threshold)
    mx["event_recall_at_1"] = event_recall_at_one(
        y, xgb.predict(X), b.tasks[te], b.episodes[te]
    )
    mc["event_recall_at_1"] = event_recall_at_one(
        y, cat.predict(X), b.tasks[te], b.episodes[te]
    )

    task = "RememberColor5-VLA-v0"
    m = te & (b.tasks == task)
    ep = str(b.episodes[m][0])
    em = m & (b.episodes == ep)
    steps = b.steps[em]
    gt = b.labels[em].astype(float)
    px = xgb.predict_proba(b.features[em])
    pc = cat.predict_proba(b.features[em])
    bx = xgb.predict(b.features[em]).astype(float)
    bc = cat.predict(b.features[em]).astype(float)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.2), gridspec_kw={"height_ratios": [2.2, 1.2]})

    ax = axes[0]
    ax.fill_between(steps, 0, gt, step="mid", alpha=0.25, color="#2a9d8f", label="GT important")
    ax.plot(steps, px, "-o", color="#e76f51", markersize=4, linewidth=1.8, label="XGBoost P(important)")
    ax.plot(steps, pc, "-s", color="#264653", markersize=4, linewidth=1.8, label="CatBoost P(important)")
    ax.axhline(xgb.threshold, color="#e76f51", linestyle=":", linewidth=1, alpha=0.8, label=f"XGB thr={xgb.threshold:.2f}")
    ax.axhline(cat.threshold, color="#264653", linestyle="--", linewidth=1, alpha=0.8, label=f"Cat thr={cat.threshold:.2f}")
    ax.scatter(steps[bx > 0.5], np.full((bx > 0.5).sum(), 1.05), marker="^", color="#e76f51", s=40, zorder=5)
    ax.scatter(steps[bc > 0.5], np.full((bc > 0.5).sum(), 1.12), marker="v", color="#264653", s=40, zorder=5)
    ax.set_ylim(-0.05, 1.25)
    ax.set_xlim(steps.min() - 0.5, steps.max() + 0.5)
    ax.set_xlabel("step")
    ax.set_ylabel("score / label")
    ax.set_title(f"{task} / {ep} — GT vs classifier scores")
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    names = ["F1", "AUROC", "PR-AUC", "Precision", "Recall", "Event@1"]
    keys = ["f1", "roc_auc", "pr_auc", "precision", "recall", "event_recall_at_1"]
    x = np.arange(len(names))
    w = 0.36
    ax2.bar(x - w / 2, [mx[k] for k in keys], w, color="#e76f51", label="XGBoost")
    ax2.bar(x + w / 2, [mc[k] for k in keys], w, color="#264653", label="CatBoost")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("score")
    ax2.set_title("Held-out test set (3 tasks × 20 episodes)")
    ax2.legend(loc="lower right")
    ax2.grid(True, axis="y", alpha=0.3)
    for i, k in enumerate(keys):
        ax2.text(i - w / 2, mx[k] + 0.02, f"{mx[k]:.2f}", ha="center", va="bottom", fontsize=7)
        ax2.text(i + w / 2, mc[k] + 0.02, f"{mc[k]:.2f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout()
    png = out / "metrics_overview.png"
    fig.savefig(png, dpi=160)
    plt.close(fig)

    meta = {
        "png": str(png.resolve()),
        "episode": {"task": task, "name": ep},
        "test": {"xgboost": mx, "catboost": mc},
    }
    (out / "metrics_overview.json").write_text(json.dumps(meta, indent=2, default=float) + "\n")
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
