"""Binary classification metrics and F1 threshold selection."""

from __future__ import annotations

from typing import Any

import numpy as np


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    mask = np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {
            k: float("nan")
            for k in ("pr_auc", "roc_auc", "precision", "recall", "f1", "n", "positive", "positive_rate")
        }
    pred = p >= float(threshold)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": int(len(y)),
        "positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "pr_auc": float(_average_precision(y, p)),
        "roc_auc": float(_roc_auc(y, p)),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, dict[str, Any]]:
    y = np.asarray(labels).reshape(-1)
    p = np.asarray(probabilities).reshape(-1)
    mask = np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        raise ValueError("cannot select threshold from empty validation predictions")
    candidates = np.unique(np.r_[0.0, p, 1.0])
    best = None
    for threshold in candidates:
        metrics = binary_metrics(y, p, float(threshold))
        key = (metrics["f1"], metrics["precision"], -abs(float(threshold) - 0.5))
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    assert best is not None
    return best[1], best[2]


def event_recall_at_one(
    labels: np.ndarray,
    predictions: np.ndarray,
    tasks: np.ndarray,
    episodes: np.ndarray,
) -> float:
    detected = total = 0
    keys = np.char.add(np.char.add(tasks.astype(str), "/"), episodes.astype(str))
    for key in np.unique(keys):
        mask = keys == key
        y = np.asarray(labels[mask], dtype=np.uint8)
        pred = np.asarray(predictions[mask], dtype=np.uint8)
        positive = np.flatnonzero(y)
        if not len(positive):
            continue
        starts = positive[np.r_[True, np.diff(positive) > 1]]
        ends = positive[np.r_[np.diff(positive) > 1, True]]
        for start, end in zip(starts, ends):
            total += 1
            lo, hi = max(0, int(start) - 1), min(len(pred), int(end) + 2)
            detected += int(pred[lo:hi].any())
    return float(detected / total) if total else float("nan")


def _average_precision(y: np.ndarray, score: np.ndarray) -> float:
    positives = int(np.sum(y == 1))
    if positives == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    ys, ss = y[order], score[order]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    last = np.r_[np.where(np.diff(ss) != 0)[0], len(ss) - 1]
    recall = tp[last] / positives
    precision = tp[last] / (tp[last] + fp[last])
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def _roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    positives, negatives = int(np.sum(y == 1)), int(np.sum(y == 0))
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    ys, ss = y[order], score[order]
    tp, fp = np.cumsum(ys == 1), np.cumsum(ys == 0)
    last = np.r_[np.where(np.diff(ss) != 0)[0], len(ss) - 1]
    tpr = np.r_[0.0, tp[last] / positives]
    fpr = np.r_[0.0, fp[last] / negatives]
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
