#!/usr/bin/env python3
"""Gather every finished run into one CSV, one aggregate JSON and one report.

Also draws the whole-grid heatmaps, which need all families and so cannot be
drawn by an individual worker.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from classifiers.grid.plots import (  # noqa: E402
    BACKEND_LABELS,
    METRIC_KEYS,
    METRIC_LABELS,
    plot_summary_heatmaps,
)
from classifiers.grid.spec import (  # noqa: E402
    BACKENDS,
    DATA,
    GROUPS,
    SEEDS,
    VECTORS,
    iter_cells,
)

CSV_COLUMNS = (
    "cell_id",
    "family_id",
    "group",
    "data",
    "vector",
    "backend",
    "seed",
    "num_features",
    "threshold",
    "validation_pr_auc",
    "validation_f1",
    *(f"test_{key}" for key in METRIC_KEYS),
    "test_n",
    "test_positive",
)


def _get(mapping: dict[str, Any], key: str) -> Optional[float]:
    value = mapping.get(key)
    return None if value is None else float(value)


def load_results(out_root: str | Path) -> list[dict[str, Any]]:
    root = Path(out_root) / "families"
    return [json.loads(path.read_text()) for path in sorted(root.glob("*/*/seed*/result.json"))]


def results_to_rows(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for result in results:
        row = {
            "cell_id": result["cell_id"],
            "family_id": result["family_id"],
            "group": result["group"],
            "data": result["data"],
            "vector": result["vector"],
            "backend": result["backend"],
            "seed": int(result["seed"]),
            "num_features": int(result["num_features"]),
            "threshold": _get(result, "threshold"),
            "validation_pr_auc": _get(result["validation"], "pr_auc"),
            "validation_f1": _get(result["validation"], "f1"),
            "test_n": _get(result["test"], "n"),
            "test_positive": _get(result["test"], "positive"),
        }
        for key in METRIC_KEYS:
            row[f"test_{key}"] = _get(result["test"], key)
        rows.append(row)
    return rows


def aggregate(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mean/std over seeds for every (cell, metric)."""
    table: list[dict[str, Any]] = []
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault(row["cell_id"], []).append(row)
    for cell_id, cell_rows in sorted(by_cell.items()):
        head = cell_rows[0]
        for metric in METRIC_KEYS:
            values = [row[f"test_{metric}"] for row in cell_rows if row[f"test_{metric}"] is not None]
            table.append(
                {
                    "cell_id": cell_id,
                    "group": head["group"],
                    "data": head["data"],
                    "vector": head["vector"],
                    "backend": head["backend"],
                    "num_features": head["num_features"],
                    "metric": metric,
                    "num_seeds": len(values),
                    "mean": float(np.mean(values)) if values else None,
                    "std": float(np.std(values)) if values else None,
                }
            )
    return table


def _cell_text(lookup: dict[tuple, dict[str, Any]], key: tuple) -> str:
    entry = lookup.get(key)
    if entry is None or entry.get("mean") is None:
        return "—"
    return f"{entry['mean']:.3f}±{entry['std']:.3f}"


def write_report(
    out_root: str | Path,
    rows: Sequence[dict[str, Any]],
    table: Sequence[dict[str, Any]],
) -> Path:
    lookup = {
        (entry["group"], entry["data"], entry["vector"], entry["backend"], entry["metric"]): entry
        for entry in table
    }
    lines: list[str] = []
    lines.append("# Grid sweep: metric group x data x vector x classifier\n")
    expected = len(list(iter_cells())) * len(SEEDS)
    lines.append(
        f"Runs: **{len(rows)}** of {expected} expected "
        f"({len(list(iter_cells()))} cells x {len(SEEDS)} seeds).\n"
    )
    lines.append(
        "Cells are ranked by **test PR-AUC** (threshold-free); F1, Precision, Recall and Event@1 "
        "depend on a threshold picked on 20–36 positive validation frames and are noisier.\n"
    )

    lines.append("\n## Test PR-AUC (mean±std over seeds)\n")
    for vector in VECTORS:
        lines.append(f"\n### vector = `{vector}`\n")
        header = "| group | data | " + " | ".join(BACKEND_LABELS[b] for b in BACKENDS) + " |"
        lines.append(header)
        lines.append("|" + "---|" * (2 + len(BACKENDS)))
        for group in GROUPS:
            for data in DATA:
                cells = [
                    _cell_text(lookup, (group, data, vector, backend, "pr_auc"))
                    for backend in BACKENDS
                ]
                lines.append(f"| `{group}` | `{data}` | " + " | ".join(cells) + " |")

    lines.append("\n## Best cell per metric\n")
    lines.append("| metric | cell | mean±std |")
    lines.append("|---|---|---|")
    for metric in METRIC_KEYS:
        candidates = [e for e in table if e["metric"] == metric and e.get("mean") is not None]
        if not candidates:
            continue
        best = max(candidates, key=lambda e: e["mean"])
        lines.append(
            f"| {METRIC_LABELS[metric]} | `{best['cell_id']}` | "
            f"{best['mean']:.4f}±{best['std']:.4f} |"
        )

    lines.append("\n## Marginals of test PR-AUC (mean over every cell in the slice)\n")
    for axis in ("group", "data", "vector", "backend"):
        lines.append(f"\n### by `{axis}`\n")
        lines.append("| value | mean PR-AUC | cells |")
        lines.append("|---|---|---|")
        values = sorted({entry[axis] for entry in table})
        for value in values:
            picked = [
                entry["mean"]
                for entry in table
                if entry["metric"] == "pr_auc" and entry[axis] == value and entry.get("mean") is not None
            ]
            if picked:
                lines.append(f"| `{value}` | {np.mean(picked):.4f} | {len(picked)} |")

    path = Path(out_root) / "grid_summary.md"
    path.write_text("\n".join(lines) + "\n")
    return path


GROUP_LABEL = {
    "action": "1.1–1.6 action",
    "vlm_memory": "2.1–2.3 vlm+memory",
    "cumulative": "3.1–3.3 cumulative",
    "all12": "all 12",
}
DATA_LABEL = {
    "remembercolor5": "RememberColor5",
    "takeitback": "TakeItBack",
    "shellgamepush": "ShellGamePush",
    "all3": "all 3 tasks",
}
VECTOR_LABEL = {"level": "m", "delta": "δm"}


def write_grid_table(out_root: str | Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Every cell of the grid, one row each, grouped by classifier."""
    by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_cell.setdefault(row["cell_id"], []).append(row)

    lines = ["# Полная сетка: строка на комбинацию\n"]
    lines.append(
        f"{len(by_cell)} комбинаций × сиды = {len(rows)} обучений. "
        "Веса и графики каждой комбинации — в `families/<группа>__<данные>__<вектор>/<классификатор>/`.\n"
    )
    for backend in BACKENDS:
        lines.append(f"\n## {BACKEND_LABELS[backend]}\n")
        lines.append(
            "| классификатор | группа метрик | данные | вектор | k | сидов | test PR-AUC | test F1 | Event@1 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for group in GROUPS:
            for data in DATA:
                for vector in VECTORS:
                    cell_id = f"{group}__{data}__{vector}__{backend}"
                    cell_rows = by_cell.get(cell_id, [])
                    if not cell_rows:
                        lines.append(
                            f"| {BACKEND_LABELS[backend]} | {GROUP_LABEL[group]} | {DATA_LABEL[data]} "
                            f"| {VECTOR_LABEL[vector]} | — | 0 | — | — | — |"
                        )
                        continue
                    stats = []
                    for metric in ("pr_auc", "f1", "event_recall_at_1"):
                        values = [
                            row[f"test_{metric}"]
                            for row in cell_rows
                            if row[f"test_{metric}"] is not None
                        ]
                        stats.append(
                            f"{np.mean(values):.4f}±{np.std(values):.4f}" if values else "—"
                        )
                    lines.append(
                        f"| {BACKEND_LABELS[backend]} | {GROUP_LABEL[group]} | {DATA_LABEL[data]} "
                        f"| {VECTOR_LABEL[vector]} | {cell_rows[0]['num_features']} "
                        f"| {len(cell_rows)} | " + " | ".join(stats) + " |"
                    )
    path = Path(out_root) / "grid_table.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def collect(out_root: str | Path, *, draw_plots: bool = True) -> dict[str, Any]:
    out_root = Path(out_root)
    results = load_results(out_root)
    if not results:
        raise SystemExit(f"no result.json found under {out_root / 'runs'}")
    rows = results_to_rows(results)
    table = aggregate(rows)

    csv_path = out_root / "grid_results.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["cell_id"], r["seed"])):
            writer.writerow(row)

    aggregate_path = out_root / "grid_aggregate.json"
    aggregate_path.write_text(json.dumps(table, indent=2, sort_keys=True) + "\n")
    report_path = write_report(out_root, rows, table)
    table_path = write_grid_table(out_root, rows)
    figures = plot_summary_heatmaps(out_root, table) if draw_plots else []

    summary = {
        "runs": len(rows),
        "cells": len({row["cell_id"] for row in rows}),
        "expected_runs": len(list(iter_cells())) * len(SEEDS),
        "csv": str(csv_path),
        "aggregate": str(aggregate_path),
        "report": str(report_path),
        "table": str(table_path),
        "heatmaps": [str(path) for path in figures],
        "missing_cells": sorted(
            {cell.cell_id for cell in iter_cells()} - {row["cell_id"] for row in rows}
        ),
        "null_pr_auc_runs": [
            f"{row['cell_id']}/seed{row['seed']}"
            for row in rows
            if row["test_pr_auc"] is None and (row["test_positive"] or 0) > 0
        ],
    }
    print(json.dumps(summary, indent=2))
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", default="outputs/grid")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    collect(args.out_root, draw_plots=not args.no_plots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
