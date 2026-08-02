"""Train and evaluate the canonical twelve-metric frame-importance MLP."""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import FrameDataset, ImportanceDatasetBundle
from .model import (
    DEFAULT_HIDDEN_DIMS,
    FEATURE_NAMES,
    FeatureNormalizer,
    ImportanceMLP,
    ImportancePredictor,
    make_checkpoint,
)


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.uint8).reshape(-1)
    p = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    mask = np.isfinite(p)
    y, p = y[mask], p[mask]
    if len(y) == 0:
        return {k: float("nan") for k in ("pr_auc", "roc_auc", "precision", "recall", "f1")}
    pred = p >= float(threshold)
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    tn = int(np.sum(~pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": int(len(y)), "positive": int(y.sum()), "positive_rate": float(y.mean()),
        "threshold": float(threshold), "precision": float(precision), "recall": float(recall),
        "f1": float(f1), "pr_auc": float(_average_precision(y, p)),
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
    return float(np.trapz(tpr, fpr))


def _predict_logits(model: ImportanceMLP, features: np.ndarray, device: torch.device, batch_size: int) -> np.ndarray:
    model.eval()
    parts = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start : start + batch_size]).to(device)
            parts.append(model(batch).cpu().numpy())
    return np.concatenate(parts) if parts else np.empty(0, dtype=np.float32)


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


def _logistic_baseline(bundle: ImportanceDatasetBundle) -> dict[str, Any]:
    try:
        from experiments.robot.mikasa_robo.uncertainty_calibrator import ImportanceCalibrator

        train, validation, test = (bundle.mask(name) for name in ("train", "validation", "test"))
        calibrator = ImportanceCalibrator(metrics=tuple(bundle.feature_names))
        calibrator.fit(bundle.features[train], bundle.labels[train])
        val_probability = calibrator.predict(bundle.features[validation])
        threshold, validation_metrics = best_f1_threshold(bundle.labels[validation], val_probability)
        test_probability = calibrator.predict(bundle.features[test])
        return {
            "threshold": threshold,
            "validation": validation_metrics,
            "test": binary_metrics(bundle.labels[test], test_probability, threshold),
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def train(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 200,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 20,
    seed: int = 20260802,
    device: Optional[str] = None,
    hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
    tensorboard: bool = True,
) -> dict[str, Any]:
    from classifiers.common.writers import make_summary_writer

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bundle = ImportanceDatasetBundle.load(dataset_path)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    masks = {name: bundle.mask(name) for name in ("train", "validation", "test")}
    feature_names = tuple(bundle.feature_names)
    normalizer = FeatureNormalizer.fit(bundle.features[masks["train"]], feature_names)
    normalized = normalizer.transform(bundle.features)
    train_labels = bundle.labels[masks["train"]]
    positives = int(train_labels.sum())
    negatives = int(len(train_labels) - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("training split must contain both classes")
    pos_weight = negatives / positives

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        FrameDataset(normalized[masks["train"]], train_labels), batch_size=batch_size,
        shuffle=True, generator=generator,
    )
    hidden_dims = tuple(int(value) for value in hidden_dims)
    model = ImportanceMLP(input_dim=len(feature_names), hidden_dims=hidden_dims).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=resolved_device))
    writer = make_summary_writer(output / "tensorboard", enabled=tensorboard)
    config = {
        "dataset": str(Path(dataset_path).resolve()), "epochs": int(epochs),
        "batch_size": int(batch_size), "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay), "patience": int(patience), "seed": int(seed),
        "device": str(resolved_device), "pos_weight": float(pos_weight),
        "feature_names": list(feature_names),
        "hidden_dims": list(hidden_dims),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    split_manifest = {
        name: {
            "frames": int(mask.sum()), "positive": int(bundle.labels[mask].sum()),
            "episodes": int(len(np.unique(np.char.add(bundle.tasks[mask].astype(str), bundle.episodes[mask].astype(str))))),
        }
        for name, mask in masks.items()
    }
    (output / "split_manifest.json").write_text(json.dumps(split_manifest, indent=2, sort_keys=True) + "\n")

    best_pr_auc = -float("inf")
    stale = 0
    history = []
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = total_count = 0
            for features, labels in loader:
                features, labels = features.to(resolved_device), labels.to(resolved_device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(features)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(labels)
                total_count += len(labels)
            train_loss = total_loss / max(total_count, 1)

            val_x = normalized[masks["validation"]]
            val_y = bundle.labels[masks["validation"]]
            val_logits = _predict_logits(model, val_x, resolved_device, batch_size)
            val_probability = 1.0 / (1.0 + np.exp(-val_logits))
            val_loss = float(criterion(
                torch.from_numpy(val_logits).to(resolved_device),
                torch.from_numpy(val_y.astype(np.float32)).to(resolved_device),
            ).item())
            threshold, val_metrics = best_f1_threshold(val_y, val_probability)
            val_metrics["loss"] = val_loss
            record = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
            history.append(record)

            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/validation", val_loss, epoch)
            for key in ("pr_auc", "roc_auc", "precision", "recall", "f1"):
                writer.add_scalar(f"validation/{key}", val_metrics[key], epoch)
            writer.add_scalar("validation/threshold", threshold, epoch)
            writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"], epoch)
            writer.add_histogram("validation/logits", val_logits, epoch)
            writer.add_histogram("validation/probabilities", val_probability, epoch)

            payload = make_checkpoint(
                model, normalizer, threshold, epoch=epoch,
                validation_metrics=val_metrics, training_config=config,
            )
            torch.save(payload, output / "last.pt")
            if val_metrics["pr_auc"] > best_pr_auc + 1e-12:
                best_pr_auc = float(val_metrics["pr_auc"])
                stale = 0
                torch.save(payload, output / "best.pt")
            else:
                stale += 1
            print(
                f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} "
                f"val_pr_auc={val_metrics['pr_auc']:.6f} val_f1={val_metrics['f1']:.6f} "
                f"threshold={threshold:.6f} stale={stale}/{patience}",
                flush=True,
            )
            if stale >= patience:
                break
    finally:
        writer.close()

    predictor = ImportancePredictor.load(output / "best.pt", device=str(resolved_device))
    test_mask = masks["test"]
    test_probability = predictor.predict_proba(bundle.features[test_mask])
    test_prediction = (test_probability >= predictor.threshold).astype(np.uint8)
    result = binary_metrics(bundle.labels[test_mask], test_probability, predictor.threshold)
    result["event_recall_at_1"] = event_recall_at_one(
        bundle.labels[test_mask], test_prediction, bundle.tasks[test_mask], bundle.episodes[test_mask]
    )
    per_task = {}
    for task in np.unique(bundle.tasks[test_mask]):
        task_mask = test_mask & (bundle.tasks == task)
        probability = predictor.predict_proba(bundle.features[task_mask])
        prediction = (probability >= predictor.threshold).astype(np.uint8)
        metrics = binary_metrics(bundle.labels[task_mask], probability, predictor.threshold)
        metrics["event_recall_at_1"] = event_recall_at_one(
            bundle.labels[task_mask], prediction, bundle.tasks[task_mask], bundle.episodes[task_mask]
        )
        per_task[str(task)] = metrics

    train_rate = float(bundle.labels[masks["train"]].mean())
    constant_probability = np.full(int(test_mask.sum()), train_rate)
    report = {
        "best_checkpoint": str(output / "best.pt"),
        "epochs_completed": len(history),
        "test": result,
        "test_by_task": per_task,
        "constant_baseline": binary_metrics(bundle.labels[test_mask], constant_probability, 0.5),
        "logistic_baseline": _logistic_baseline(bundle),
        "history": history,
    }
    safe_report = _json_safe(report)
    (output / "test_metrics.json").write_text(json.dumps(safe_report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(safe_report["test"], indent=2, sort_keys=True))
    return safe_report


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/importance_mlp"))
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--device")
    parser.add_argument(
        "--hidden-dims", type=int, nargs=2, default=DEFAULT_HIDDEN_DIMS, metavar=("H1", "H2")
    )
    args = parser.parse_args(argv)
    train(
        args.dataset, args.output_root / args.run_id, epochs=args.epochs,
        batch_size=args.batch_size, learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, patience=args.patience, seed=args.seed,
        device=args.device, hidden_dims=args.hidden_dims,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
