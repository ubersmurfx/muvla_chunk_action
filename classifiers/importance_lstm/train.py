"""Train and evaluate the causal frame-importance LSTM."""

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

from classifiers.common.dataset import ImportanceDatasetBundle
from classifiers.common.metrics import best_f1_threshold, binary_metrics, event_recall_at_one

from .dataset import EpisodeSequenceDataset, collate_episode_sequences
from .model import (
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_NUM_LAYERS,
    FeatureNormalizer,
    ImportanceLSTM,
    ImportanceLSTMPredictor,
    make_checkpoint,
)


def masked_bce_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
    criterion: nn.Module,
) -> torch.Tensor:
    if logits.shape != labels.shape or mask.shape != labels.shape:
        raise ValueError("logits, labels and mask must have identical shapes")
    per_frame = criterion(logits, labels)
    valid = mask.to(per_frame.dtype)
    return (per_frame * valid).sum() / valid.sum().clamp_min(1.0)


def _make_loaders(
    bundle: ImportanceDatasetBundle,
    normalized: np.ndarray,
    *,
    batch_size: int,
    seed: int,
) -> dict[str, DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    datasets = {
        split: EpisodeSequenceDataset(bundle, split, features=normalized)
        for split in ("train", "validation", "test")
    }
    return {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=split == "train",
            generator=generator if split == "train" else None,
            collate_fn=collate_episode_sequences,
        )
        for split, dataset in datasets.items()
    }


def _evaluate_loader(
    model: ImportanceLSTM,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    losses: list[float] = []
    counts: list[int] = []
    probabilities: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    tasks: list[np.ndarray] = []
    episodes: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            features = batch["features"].to(device)
            target = batch["labels"].to(device)
            mask = batch["mask"].to(device)
            logits, _state = model(features)
            loss = masked_bce_loss(logits, target, mask, criterion)
            valid_count = int(mask.sum())
            losses.append(float(loss) * valid_count)
            counts.append(valid_count)
            probability = torch.sigmoid(logits).cpu().numpy()
            mask_np = batch["mask"].numpy()
            target_np = batch["labels"].numpy()
            for row, length in enumerate(batch["lengths"].tolist()):
                assert mask_np[row, :length].all()
                probabilities.append(probability[row, :length].astype(np.float32))
                labels.append(target_np[row, :length].astype(np.uint8))
                tasks.append(np.full(length, batch["tasks"][row]))
                episodes.append(np.full(length, batch["episodes"][row]))
    return {
        "loss": float(sum(losses) / max(sum(counts), 1)),
        "probabilities": np.concatenate(probabilities),
        "labels": np.concatenate(labels),
        "tasks": np.concatenate(tasks),
        "episodes": np.concatenate(episodes),
    }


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


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 200,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 20,
    seed: int = 20260802,
    device: Optional[str] = None,
    hidden_size: int = DEFAULT_HIDDEN_SIZE,
    num_layers: int = DEFAULT_NUM_LAYERS,
    head_dropout: float = 0.1,
    recurrent_dropout: float = 0.1,
    gradient_clip: float = 1.0,
    evaluate_test: bool = True,
    tensorboard: bool = True,
    verbose_batches: bool = True,
) -> dict[str, Any]:
    from classifiers.common.writers import make_summary_writer

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bundle = ImportanceDatasetBundle.load(dataset_path)
    _seed_everything(seed)
    resolved_device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    train_mask = bundle.mask("train")
    feature_names = tuple(bundle.feature_names)
    normalizer = FeatureNormalizer.fit(bundle.features[train_mask], feature_names)
    normalized = normalizer.transform(bundle.features)
    train_labels = bundle.labels[train_mask]
    positives = int(train_labels.sum())
    negatives = int(len(train_labels) - positives)
    if positives == 0 or negatives == 0:
        raise ValueError("training split must contain both classes")
    pos_weight = float(negatives / positives)
    loaders = _make_loaders(bundle, normalized, batch_size=batch_size, seed=seed)

    model = ImportanceLSTM(
        input_dim=len(feature_names),
        hidden_size=hidden_size,
        num_layers=num_layers,
        head_dropout=head_dropout,
        recurrent_dropout=recurrent_dropout,
    ).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-5
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(pos_weight, device=resolved_device), reduction="none"
    )
    writer = make_summary_writer(output / "tensorboard", enabled=tensorboard)
    config = {
        "dataset": str(Path(dataset_path).resolve()),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "weight_decay": float(weight_decay),
        "patience": int(patience),
        "seed": int(seed),
        "device": str(resolved_device),
        "pos_weight": pos_weight,
        "gradient_clip": float(gradient_clip),
        "feature_names": list(feature_names),
        "hidden_size": int(hidden_size),
        "num_layers": int(num_layers),
        "head_dropout": float(head_dropout),
        "recurrent_dropout": float(recurrent_dropout),
        "num_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }
    (output / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
    split_manifest = {
        split: {
            "episodes": len(loaders[split].dataset),
            "frames": int(bundle.mask(split).sum()),
            "positive": int(bundle.labels[bundle.mask(split)].sum()),
        }
        for split in ("train", "validation", "test")
    }
    (output / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2, sort_keys=True) + "\n"
    )

    best_pr_auc = -float("inf")
    best_validation: dict[str, Any] = {}
    stale = 0
    history: list[dict[str, Any]] = []
    global_step = 0
    try:
        for epoch in range(1, epochs + 1):
            model.train()
            total_loss = 0.0
            total_count = 0
            gradient_norms: list[float] = []
            num_batches = len(loaders["train"])
            for batch_index, batch in enumerate(loaders["train"], 1):
                features = batch["features"].to(resolved_device)
                labels = batch["labels"].to(resolved_device)
                mask = batch["mask"].to(resolved_device)
                optimizer.zero_grad(set_to_none=True)
                logits, _state = model(features)
                loss = masked_bce_loss(logits, labels, mask, criterion)
                loss.backward()
                gradient_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip)
                )
                optimizer.step()
                count = int(mask.sum())
                total_loss += float(loss) * count
                total_count += count
                gradient_norms.append(gradient_norm)
                global_step += 1
                writer.add_scalar("loss/train_batch", float(loss), global_step)
                writer.add_scalar("train/gradient_norm", gradient_norm, global_step)
                if verbose_batches:
                    print(
                        f"epoch={epoch:03d} batch={batch_index:02d}/{num_batches:02d} "
                        f"loss={float(loss):.6f}",
                        flush=True,
                    )
            train_loss = total_loss / max(total_count, 1)
            validation = _evaluate_loader(
                model, loaders["validation"], criterion, resolved_device
            )
            threshold, validation_metrics = best_f1_threshold(
                validation["labels"], validation["probabilities"]
            )
            validation_metrics["loss"] = validation["loss"]
            scheduler.step(validation_metrics["pr_auc"])
            record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "gradient_norm": float(np.mean(gradient_norms)),
                **validation_metrics,
            }
            history.append(record)

            writer.add_scalar("loss/train_epoch", train_loss, epoch)
            writer.add_scalar("loss/validation", validation["loss"], epoch)
            for name in ("pr_auc", "roc_auc", "precision", "recall", "f1"):
                writer.add_scalar(f"validation/{name}", validation_metrics[name], epoch)
            writer.add_scalar("validation/threshold", threshold, epoch)
            writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"], epoch)
            writer.add_histogram("validation/probabilities", validation["probabilities"], epoch)

            payload = make_checkpoint(
                model,
                normalizer,
                threshold,
                epoch=epoch,
                validation_metrics=validation_metrics,
                training_config=config,
            )
            torch.save(payload, output / "last.pt")
            if validation_metrics["pr_auc"] > best_pr_auc + 1e-12:
                best_pr_auc = float(validation_metrics["pr_auc"])
                best_validation = dict(validation_metrics)
                stale = 0
                torch.save(payload, output / "best.pt")
            else:
                stale += 1
            print(
                f"epoch={epoch:03d} train_loss={train_loss:.6f} "
                f"val_loss={validation['loss']:.6f} val_pr_auc={validation_metrics['pr_auc']:.6f} "
                f"val_f1={validation_metrics['f1']:.6f} threshold={threshold:.6f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e} stale={stale}/{patience}",
                flush=True,
            )
            if stale >= patience:
                break
    finally:
        writer.close()

    report: dict[str, Any] = {
        "best_checkpoint": str(output / "best.pt"),
        "epochs_completed": len(history),
        "best_validation": best_validation,
        "history": history,
        "config": config,
    }
    if evaluate_test:
        report["test"] = evaluate_checkpoint(
            dataset_path,
            output / "best.pt",
            device=str(resolved_device),
            batch_size=batch_size,
        )
    safe_report = _json_safe(report)
    (output / "run_summary.json").write_text(
        json.dumps(safe_report, indent=2, sort_keys=True) + "\n"
    )
    if evaluate_test:
        (output / "test_metrics.json").write_text(
            json.dumps(safe_report["test"], indent=2, sort_keys=True) + "\n"
        )
    return safe_report


def evaluate_checkpoint(
    dataset_path: str | Path,
    checkpoint: str | Path,
    *,
    device: str = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    bundle = ImportanceDatasetBundle.load(dataset_path)
    predictor = ImportanceLSTMPredictor.load(checkpoint, device=device)
    normalized = predictor.normalizer.transform(bundle.features)
    loader = DataLoader(
        EpisodeSequenceDataset(bundle, "test", features=normalized),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_episode_sequences,
    )
    resolved_device = torch.device(device)
    train_labels = bundle.labels[bundle.mask("train")]
    positives = int(train_labels.sum())
    negatives = int(len(train_labels) - positives)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negatives / positives, device=resolved_device), reduction="none"
    )
    evaluated = _evaluate_loader(predictor.model, loader, criterion, resolved_device)
    prediction = (evaluated["probabilities"] >= predictor.threshold).astype(np.uint8)
    metrics = binary_metrics(
        evaluated["labels"], evaluated["probabilities"], predictor.threshold
    )
    metrics["loss"] = evaluated["loss"]
    metrics["event_recall_at_1"] = event_recall_at_one(
        evaluated["labels"], prediction, evaluated["tasks"], evaluated["episodes"]
    )
    per_task: dict[str, Any] = {}
    for task in np.unique(evaluated["tasks"]):
        mask = evaluated["tasks"] == task
        task_prediction = prediction[mask]
        task_metrics = binary_metrics(
            evaluated["labels"][mask], evaluated["probabilities"][mask], predictor.threshold
        )
        task_metrics["event_recall_at_1"] = event_recall_at_one(
            evaluated["labels"][mask],
            task_prediction,
            evaluated["tasks"][mask],
            evaluated["episodes"][mask],
        )
        per_task[str(task)] = task_metrics
    return _json_safe({"overall": metrics, "by_task": per_task})


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/importance_lstm"))
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260802)
    parser.add_argument("--device")
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE)
    parser.add_argument("--num-layers", type=int, default=DEFAULT_NUM_LAYERS)
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--recurrent-dropout", type=float, default=0.1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args(argv)
    report = train(
        args.dataset,
        args.output_root / args.run_id,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
        seed=args.seed,
        device=args.device,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        head_dropout=args.head_dropout,
        recurrent_dropout=args.recurrent_dropout,
        gradient_clip=args.gradient_clip,
        evaluate_test=not args.skip_test,
    )
    print(json.dumps(report.get("test", report["best_validation"]), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
