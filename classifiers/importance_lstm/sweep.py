"""Validation-only architecture sweep followed by winner-only test evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .model import ImportanceLSTM
from .train import evaluate_checkpoint, train

SEEDS = (20260802, 20260803, 20260804)
CANDIDATES = (
    {"name": "l1_h16", "hidden_size": 16, "num_layers": 1},
    {"name": "l1_h32", "hidden_size": 32, "num_layers": 1},
    {"name": "l1_h64", "hidden_size": 64, "num_layers": 1},
    {"name": "l2_h32", "hidden_size": 32, "num_layers": 2},
)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {"mean": float(array.mean()), "std": float(array.std(ddof=0))}


def _aggregate_test(results: list[dict[str, Any]]) -> dict[str, Any]:
    scalar_names = (
        "loss",
        "pr_auc",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "event_recall_at_1",
    )
    overall = {
        name: _mean_std([float(result["overall"][name]) for result in results])
        for name in scalar_names
    }
    tasks = sorted(results[0]["by_task"])
    by_task = {
        task: {
            name: _mean_std([float(result["by_task"][task][name]) for result in results])
            for name in scalar_names
            if name != "loss"
        }
        for task in tasks
    }
    return {"overall": overall, "by_task": by_task}


def run_sweep(
    dataset: str | Path,
    output_dir: str | Path,
    *,
    device: Optional[str] = None,
    epochs: int = 200,
    batch_size: int = 32,
    patience: int = 20,
    force: bool = False,
) -> dict[str, Any]:
    dataset = Path(dataset)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    candidates: list[dict[str, Any]] = []
    for candidate in CANDIDATES:
        model = ImportanceLSTM(
            hidden_size=candidate["hidden_size"],
            num_layers=candidate["num_layers"],
        )
        parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
        seed_results = []
        for seed in SEEDS:
            run_dir = output / "runs" / candidate["name"] / f"seed{seed}"
            summary_path = run_dir / "run_summary.json"
            if force or not summary_path.is_file() or not (run_dir / "best.pt").is_file():
                report = train(
                    dataset,
                    run_dir,
                    epochs=epochs,
                    batch_size=batch_size,
                    patience=patience,
                    seed=seed,
                    device=device,
                    hidden_size=candidate["hidden_size"],
                    num_layers=candidate["num_layers"],
                    head_dropout=0.1,
                    recurrent_dropout=0.1,
                    evaluate_test=False,
                )
            else:
                report = _read_json(summary_path)
                print(f"reuse completed run {run_dir}", flush=True)
            seed_results.append(
                {
                    "seed": seed,
                    "checkpoint": str(run_dir / "best.pt"),
                    "validation": report["best_validation"],
                    "epochs_completed": report["epochs_completed"],
                }
            )
        mean_pr_auc = float(np.mean([run["validation"]["pr_auc"] for run in seed_results]))
        mean_f1 = float(np.mean([run["validation"]["f1"] for run in seed_results]))
        candidates.append(
            {
                **candidate,
                "parameter_count": parameter_count,
                "mean_validation_pr_auc": mean_pr_auc,
                "std_validation_pr_auc": float(
                    np.std([run["validation"]["pr_auc"] for run in seed_results])
                ),
                "mean_validation_f1": mean_f1,
                "seeds": seed_results,
            }
        )

    winner = max(
        candidates,
        key=lambda item: (
            item["mean_validation_pr_auc"],
            item["mean_validation_f1"],
            -item["parameter_count"],
        ),
    )
    selected = {
        "name": winner["name"],
        "hidden_size": winner["hidden_size"],
        "num_layers": winner["num_layers"],
        "head_dropout": 0.1,
        "recurrent_dropout": 0.1,
        "selection_rule": "max mean validation PR-AUC, then mean F1, then fewer parameters",
    }
    (output / "selected_config.json").write_text(
        json.dumps(selected, indent=2, sort_keys=True) + "\n"
    )

    test_by_seed = []
    for seed_result in winner["seeds"]:
        metrics = evaluate_checkpoint(
            dataset,
            seed_result["checkpoint"],
            device=device or "cuda",
            batch_size=batch_size,
        )
        run_dir = Path(seed_result["checkpoint"]).parent
        (run_dir / "test_metrics.json").write_text(
            json.dumps(metrics, indent=2, sort_keys=True) + "\n"
        )
        test_by_seed.append({"seed": seed_result["seed"], "metrics": metrics})

    summary = {
        "dataset": str(dataset.resolve()),
        "selection_used_test": False,
        "candidates": candidates,
        "selected": selected,
        "test_by_seed": test_by_seed,
        "test_aggregate": _aggregate_test([item["metrics"] for item in test_by_seed]),
    }
    (output / "sweep_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps({"selected": selected, "test": summary["test_aggregate"]}, indent=2))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/importance_lstm/sweep"))
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    run_sweep(
        args.dataset,
        args.output_dir,
        device=args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
