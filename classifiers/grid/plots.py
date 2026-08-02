"""Figures drawn as the sweep progresses.

(a) per test episode: P(important) against tick, one colour per backend, mean
    over seeds with a +/-1 std band, ground-truth spans shaded;
(b) per family: grouped bars of the six headline metrics, error bars over seeds;
(c) whole grid: one annotated heatmap figure per metric (drawn by collect.py).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from classifiers.grid.spec import BACKENDS, DATA, GROUPS, SEEDS, VECTORS, Family  # noqa: E402

BACKEND_COLORS = {
    "mlp": "#4C72B0",
    "lstm": "#DD8452",
    "xgboost": "#55A868",
    "catboost": "#C44E52",
}
BACKEND_LABELS = {
    "mlp": "MLP",
    "lstm": "LSTM",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
}
GROUND_TRUTH_COLOR = "#3C3C3C"
GROUND_TRUTH_ALPHA = 0.12

METRIC_KEYS = ("pr_auc", "roc_auc", "f1", "precision", "recall", "event_recall_at_1")
METRIC_LABELS = {
    "pr_auc": "PR-AUC",
    "roc_auc": "ROC-AUC",
    "f1": "F1",
    "precision": "Precision",
    "recall": "Recall",
    "event_recall_at_1": "Event@1",
}


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 110,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )


def positive_spans(labels: np.ndarray, steps: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous runs of ``label == 1`` as inclusive ``(first_tick, last_tick)``."""
    positive = np.sort(steps[labels == 1])
    if not len(positive):
        return []
    breaks = np.flatnonzero(np.diff(positive) > 1)
    starts = np.r_[positive[0], positive[breaks + 1]]
    ends = np.r_[positive[breaks], positive[-1]]
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


def family_dir(out_root: str | Path, family: Family) -> Path:
    return Path(out_root) / "families" / family.family_id


def load_family_runs(out_root: str | Path, family: Family) -> dict[str, list[dict[str, Any]]]:
    """All finished ``result.json`` of a family, grouped by backend."""
    root = family_dir(out_root, family)
    runs: dict[str, list[dict[str, Any]]] = {}
    for backend in BACKENDS:
        found = [
            json.loads(path.read_text())
            for path in sorted((root / backend).glob("seed*/result.json"))
        ]
        if found:
            runs[backend] = sorted(found, key=lambda run: run["seed"])
    return runs


def _stack_probabilities(
    out_root: str | Path, family: Family, backend: str, seeds: Sequence[int]
) -> Optional[dict[str, np.ndarray]]:
    """Seed-stacked test probabilities keyed by ``task/episode/step``."""
    root = family_dir(out_root, family) / backend
    stacked: list[np.ndarray] = []
    thresholds: list[float] = []
    reference: Optional[dict[str, np.ndarray]] = None
    for seed in seeds:
        path = root / f"seed{seed}" / "test_probabilities.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as stored:
            keys = np.char.add(
                np.char.add(stored["tasks"].astype(str), "/"),
                np.char.add(stored["episodes"].astype(str), "/"),
            )
            keys = np.char.add(keys, stored["steps"].astype(str))
            if reference is None:
                reference = {
                    "keys": keys,
                    "labels": stored["labels"],
                    "tasks": stored["tasks"].astype(str),
                    "episodes": stored["episodes"].astype(str),
                    "steps": stored["steps"],
                }
            elif not np.array_equal(reference["keys"], keys):
                raise ValueError(f"{path}: test frame order differs between seeds")
            stacked.append(stored["probabilities"].astype(np.float64))
            thresholds.append(float(stored["threshold"]))
    if reference is None or not stacked:
        return None
    values = np.vstack(stacked)
    # A frame can be NaN for every seed (deltas are undefined on the first ticks),
    # so average by hand instead of letting nanmean warn on all-NaN columns.
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    filled = np.where(finite, values, 0.0)
    mean = np.divide(filled.sum(axis=0), counts, out=np.full(values.shape[1], np.nan), where=counts > 0)
    deviation = np.where(finite, (values - mean) ** 2, 0.0)
    std = np.sqrt(
        np.divide(deviation.sum(axis=0), counts, out=np.full(values.shape[1], np.nan), where=counts > 0)
    )
    return {
        **reference,
        "mean": mean,
        "std": std,
        "threshold": float(np.median(thresholds)),
        "num_seeds": len(stacked),
    }


def plot_family_episodes(
    out_root: str | Path,
    family: Family,
    *,
    seeds: Sequence[int] = SEEDS,
) -> list[Path]:
    """One figure per test episode with all four backends overlaid."""
    _style()
    curves = {}
    for backend in BACKENDS:
        stacked = _stack_probabilities(out_root, family, backend, seeds)
        if stacked is not None:
            curves[backend] = stacked
    if not curves:
        return []

    anchor = next(iter(curves.values()))
    episode_keys = sorted(set(zip(anchor["tasks"].tolist(), anchor["episodes"].tolist())))
    destination = family_dir(out_root, family) / "plots" / "episodes"
    written: list[Path] = []

    for task, episode in episode_keys:
        rows = np.flatnonzero((anchor["tasks"] == task) & (anchor["episodes"] == episode))
        rows = rows[np.argsort(anchor["steps"][rows], kind="stable")]
        steps = anchor["steps"][rows]
        labels = anchor["labels"][rows]

        figure, axes = plt.subplots(figsize=(max(6.0, 0.28 * len(steps) + 2.4), 3.7))
        for start, end in positive_spans(labels, steps):
            axes.axvspan(
                start - 0.5,
                end + 0.5,
                color=GROUND_TRUTH_COLOR,
                alpha=GROUND_TRUTH_ALPHA,
                linewidth=0,
                zorder=0,
            )
        for backend, curve in curves.items():
            local = np.flatnonzero((curve["tasks"] == task) & (curve["episodes"] == episode))
            local = local[np.argsort(curve["steps"][local], kind="stable")]
            x = curve["steps"][local]
            mean = curve["mean"][local]
            spread = curve["std"][local]
            color = BACKEND_COLORS[backend]
            axes.fill_between(x, mean - spread, mean + spread, color=color, alpha=0.15, linewidth=0)
            axes.plot(x, mean, color=color, linewidth=1.6, label=BACKEND_LABELS[backend])
            fired = np.isfinite(mean) & (mean >= curve["threshold"])
            axes.plot(x[fired], mean[fired], linestyle="none", marker="o", markersize=3.4, color=color)

        axes.set_xlabel("tick")
        axes.set_ylabel("P(important)")
        axes.set_ylim(-0.03, 1.03)
        axes.set_xlim(steps.min() - 0.6, steps.max() + 0.6)
        axes.set_title(f"{task} / {episode}\n{family.family_id}", fontsize=9)
        handles, names = axes.get_legend_handles_labels()
        handles.append(Patch(facecolor=GROUND_TRUTH_COLOR, alpha=GROUND_TRUTH_ALPHA))
        names.append("ground truth")
        # Below the axes: curves reach 1.0 and an inset legend would hide the peaks.
        axes.legend(
            handles,
            names,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.20),
            fontsize=7,
            ncols=5,
            frameon=False,
        )
        figure.tight_layout()

        path = destination / task / f"{episode}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        # (destination is the family's own plots/ dir — figures sit next to the weights)
        figure.savefig(path)
        plt.close(figure)
        written.append(path)
    return written


def plot_family_metrics(out_root: str | Path, family: Family) -> Optional[Path]:
    """Grouped bars: six metrics x four backends, error bars over seeds."""
    _style()
    runs = load_family_runs(out_root, family)
    if not runs:
        return None

    figure, axes = plt.subplots(figsize=(8.2, 3.6))
    positions = np.arange(len(METRIC_KEYS), dtype=float)
    width = 0.8 / len(BACKENDS)
    for index, backend in enumerate(BACKENDS):
        results = runs.get(backend, [])
        if not results:
            continue
        means, errors = [], []
        for key in METRIC_KEYS:
            values = [
                float(run["test"][key])
                for run in results
                if run["test"].get(key) is not None
            ]
            means.append(float(np.mean(values)) if values else 0.0)
            errors.append(float(np.std(values)) if values else 0.0)
        offset = (index - (len(BACKENDS) - 1) / 2) * width
        axes.bar(
            positions + offset,
            means,
            width=width * 0.92,
            yerr=errors,
            capsize=2.0,
            color=BACKEND_COLORS[backend],
            label=f"{BACKEND_LABELS[backend]} (n={len(results)})",
        )
    axes.set_xticks(positions)
    axes.set_xticklabels([METRIC_LABELS[key] for key in METRIC_KEYS])
    axes.set_ylim(0.0, 1.05)
    axes.set_ylabel("test score")
    axes.set_title(family.family_id, fontsize=10)
    axes.legend(fontsize=7, ncols=4, loc="lower left")
    figure.tight_layout()

    path = family_dir(out_root, family) / "plots" / "metrics_by_backend.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    return path


def plot_cell_seeds(out_root: str | Path, family: Family, backend: str) -> Optional[Path]:
    """Per-cell figure: every metric against every seed, next to that cell's weights.

    This is what shows whether a cell's score is stable or one lucky seed.
    """
    _style()
    runs = load_family_runs(out_root, family).get(backend, [])
    if not runs:
        return None

    seeds = [run["seed"] for run in runs]
    figure, axes = plt.subplots(figsize=(7.4, 3.6))
    positions = np.arange(len(seeds), dtype=float)
    markers = ("o", "s", "^", "D", "v", "P")
    for key, marker in zip(METRIC_KEYS, markers):
        values = [
            np.nan if run["test"].get(key) is None else float(run["test"][key]) for run in runs
        ]
        axes.plot(positions, values, marker=marker, markersize=4, linewidth=1.2, label=METRIC_LABELS[key])
    axes.set_xticks(positions)
    axes.set_xticklabels([str(seed) for seed in seeds], rotation=45, ha="right", fontsize=7)
    axes.set_ylabel("test score")
    axes.set_ylim(0.0, 1.05)
    axes.set_title(f"{family.family_id}__{backend} — seeds", fontsize=9)
    axes.legend(fontsize=7, ncols=6, loc="upper center", bbox_to_anchor=(0.5, -0.30), frameon=False)
    figure.tight_layout()

    path = family_dir(out_root, family) / backend / "plots" / "metrics_by_seed.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    plt.close(figure)
    return path


def write_cell_summary(out_root: str | Path, family: Family, backend: str) -> Optional[Path]:
    """Seed bookkeeping for one cell: which seeds ran, what each one scored."""
    runs = load_family_runs(out_root, family).get(backend, [])
    if not runs:
        return None
    head = runs[0]
    summary: dict[str, Any] = {
        "cell_id": f"{family.family_id}__{backend}",
        "family_id": family.family_id,
        "group": head["group"],
        "data": head["data"],
        "vector": head["vector"],
        "backend": backend,
        "feature_names": head["feature_names"],
        "num_features": head["num_features"],
        "seeds": [run["seed"] for run in runs],
        "num_seeds": len(runs),
        "checkpoints": {
            str(run["seed"]): str(Path(run["checkpoint"]).relative_to(Path(run["checkpoint"]).parents[3]))
            for run in runs
        },
        "per_seed": {
            str(run["seed"]): {key: run["test"].get(key) for key in METRIC_KEYS}
            | {"threshold": run["threshold"]}
            for run in runs
        },
    }
    for key in METRIC_KEYS:
        values = [
            float(run["test"][key]) for run in runs if run["test"].get(key) is not None
        ]
        summary[key] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values)) if values else None,
            "min": float(np.min(values)) if values else None,
            "max": float(np.max(values)) if values else None,
        }
    path = family_dir(out_root, family) / backend / "cell_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return path


def plot_family(
    out_root: str | Path,
    family: Family,
    *,
    seeds: Sequence[int] = SEEDS,
) -> dict[str, Any]:
    episodes = plot_family_episodes(out_root, family, seeds=seeds)
    metrics = plot_family_metrics(out_root, family)
    cells = []
    for backend in BACKENDS:
        write_cell_summary(out_root, family, backend)
        figure = plot_cell_seeds(out_root, family, backend)
        if figure is not None:
            cells.append(str(figure))
    return {
        "family_id": family.family_id,
        "episode_figures": len(episodes),
        "metric_figure": None if metrics is None else str(metrics),
        "cell_figures": len(cells),
    }


def plot_summary_heatmaps(out_root: str | Path, table: Sequence[dict[str, Any]]) -> list[Path]:
    """One figure per metric: 4 backend panels, rows = group x vector, cols = data."""
    _style()
    rows = [(group, vector) for group in GROUPS for vector in VECTORS]
    row_labels = [f"{group} / {vector}" for group, vector in rows]
    written: list[Path] = []
    destination = Path(out_root) / "plots" / "summary"
    destination.mkdir(parents=True, exist_ok=True)

    for metric in METRIC_KEYS:
        metric_table = [entry for entry in table if entry["metric"] == metric]
        lookup = {
            (entry["group"], entry["vector"], entry["data"], entry["backend"]): (
                None if entry.get("mean") is None else float(entry["mean"])
            )
            for entry in metric_table
        }
        figure, axes_row = plt.subplots(1, len(BACKENDS), figsize=(16.0, 4.4), sharey=True)
        for axes, backend in zip(np.atleast_1d(axes_row), BACKENDS):
            grid = np.full((len(rows), len(DATA)), np.nan)
            for r, (group, vector) in enumerate(rows):
                for c, data in enumerate(DATA):
                    value = lookup.get((group, vector, data, backend))
                    if value is not None:
                        grid[r, c] = value
            image = axes.imshow(grid, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
            axes.set_xticks(range(len(DATA)))
            axes.set_xticklabels(DATA, rotation=30, ha="right", fontsize=7)
            axes.set_yticks(range(len(rows)))
            axes.set_yticklabels(row_labels, fontsize=7)
            axes.set_title(BACKEND_LABELS[backend], fontsize=10)
            axes.grid(False)
            for r in range(len(rows)):
                for c in range(len(DATA)):
                    if np.isfinite(grid[r, c]):
                        axes.text(
                            c,
                            r,
                            f"{grid[r, c]:.3f}",
                            ha="center",
                            va="center",
                            fontsize=6.5,
                            color="white" if grid[r, c] < 0.62 else "black",
                        )
        figure.suptitle(f"test {METRIC_LABELS[metric]} — mean over seeds", fontsize=11)
        figure.colorbar(image, ax=np.atleast_1d(axes_row).tolist(), shrink=0.85, pad=0.015)
        path = destination / f"heatmap_{metric}.png"
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)
        written.append(path)
    return written


__all__ = [
    "BACKEND_COLORS",
    "METRIC_KEYS",
    "METRIC_LABELS",
    "family_dir",
    "load_family_runs",
    "plot_cell_seeds",
    "plot_family",
    "plot_family_episodes",
    "plot_family_metrics",
    "plot_summary_heatmaps",
    "positive_spans",
    "write_cell_summary",
]
