"""Aggregate per-episode chunk-surprise CSVs into a run-level summary.

Writes into the surprise root directory:
  - summary_episodes.csv  — one row per episode
  - summary_overall.csv   — global + success/failure means
  - summary.png           — overview figure for the whole run
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from experiments.robot.mikasa_robo.action_chunk_visualizer import (
    EPISODE_CSV_COLUMNS,
    METRIC_COLUMNS,
)

METRIC_COLS = list(METRIC_COLUMNS)


@dataclass
class RunSummaryPaths:
    episodes_csv: Path
    overall_csv: Path
    figure: Path


def _finite_mean(vals: Sequence[float]) -> float:
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else float("nan")


def _load_episode_csv(path: Path) -> list[dict]:
    with path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != EPISODE_CSV_COLUMNS:
            raise ValueError(
                f"{path} has incompatible metric schema; expected exactly "
                f"{EPISODE_CSV_COLUMNS}, got {reader.fieldnames}"
            )
        return list(reader)


def _episode_means(rows: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {"num_steps": float(len(rows))}
    if not rows:
        for c in METRIC_COLS:
            out[c] = float("nan")
        return out
    for c in METRIC_COLS:
        vals = []
        for r in rows:
            try:
                vals.append(float(r[c]))
            except (TypeError, ValueError):
                vals.append(float("nan"))
        out[c] = _finite_mean(vals)
    return out


def collect_episode_rows(
    surprise_root: Union[str, Path],
    successes: Optional[Sequence[int]] = None,
) -> list[dict]:
    """Build one summary dict per episode_* directory."""
    surprise_root = Path(surprise_root)
    ep_dirs = sorted(surprise_root.glob("episode_*"))
    rows: list[dict] = []
    for ep_dir in ep_dirs:
        try:
            ep_idx = int(ep_dir.name.split("_")[-1])
        except ValueError:
            continue
        csvs = list(ep_dir.glob("ep*_l2.csv"))
        if not csvs:
            continue
        means = _episode_means(_load_episode_csv(csvs[0]))
        row = {"episode": ep_idx, **means}
        if successes is not None and 0 <= ep_idx - 1 < len(successes):
            row["success"] = int(successes[ep_idx - 1])
        else:
            row["success"] = ""
        rows.append(row)
    return rows


def write_episodes_csv(path: Path, rows: list[dict]) -> None:
    fields = ["episode", "success", "num_steps"] + METRIC_COLS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_overall_csv(path: Path, rows: list[dict]) -> None:
    def group_rows(pred) -> list[dict]:
        return [r for r in rows if pred(r)]

    groups = {
        "all": rows,
        "success": group_rows(lambda r: r.get("success") == 1),
        "failure": group_rows(lambda r: r.get("success") == 0),
    }
    fields = ["group", "n_episodes", "success_rate", "num_steps"] + METRIC_COLS
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for name, grp in groups.items():
            if not grp:
                continue
            succ = [r["success"] for r in grp if r.get("success") in (0, 1)]
            sr = float(np.mean(succ)) if succ else float("nan")
            out = {
                "group": name,
                "n_episodes": len(grp),
                "success_rate": sr,
                "num_steps": _finite_mean([float(r["num_steps"]) for r in grp]),
            }
            for c in METRIC_COLS:
                out[c] = _finite_mean([float(r.get(c, float("nan"))) for r in grp])
            w.writerow(out)


def _plot_summary(
    rows: list[dict],
    path: Path,
    *,
    env_id: str = "",
    dpi: int = 120,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    if not rows:
        return

    eps = np.array([int(r["episode"]) for r in rows], dtype=np.int64)
    succ = np.array(
        [r["success"] if r.get("success") in (0, 1) else -1 for r in rows],
        dtype=np.int64,
    )
    has_outcome = np.any(succ >= 0)

    def series(key: str) -> np.ndarray:
        return np.array([float(r.get(key, float("nan"))) for r in rows], dtype=np.float64)

    metric_series = {name: series(name) for name in METRIC_COLS}
    overlap = metric_series["overlap_l2_mean"]
    bid = metric_series["bid_lb"]

    n = len(rows)
    n_succ = int((succ == 1).sum()) if has_outcome else 0
    n_fail = int((succ == 0).sum()) if has_outcome else 0
    sr = n_succ / (n_succ + n_fail) if (n_succ + n_fail) else float("nan")

    fig = plt.figure(figsize=(14.0, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.32, wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])

    title = f"Run summary · {env_id}" if env_id else "Run summary"
    if has_outcome and np.isfinite(sr):
        title += f"  ·  SR={sr:.1%} ({n_succ}/{n_succ + n_fail})  ·  N={n} episodes"
    else:
        title += f"  ·  N={n} episodes"
    fig.suptitle(title, fontsize=13, fontweight="bold")

    colors = []
    for s in succ:
        if s == 1:
            colors.append("#2ca02c")
        elif s == 0:
            colors.append("#d62728")
        else:
            colors.append("#7f7f7f")
    ax0.bar(eps - 0.18, overlap, width=0.36, color=colors, alpha=0.85, label="overlap L2")
    ax0.plot(eps, bid, "-o", color="#1f77b4", markersize=4, linewidth=1.5, label="BID")
    ax0.set_xlabel("episode")
    ax0.set_ylabel("surprise")
    ax0.set_title("Per-episode overlap L2 / BID")
    ax0.grid(True, alpha=0.3, axis="y")
    handles = [
        Patch(facecolor="#2ca02c", label="success"),
        Patch(facecolor="#d62728", label="failure"),
        plt.Line2D([0], [0], color="#1f77b4", marker="o", label="BID"),
    ]
    if has_outcome:
        ax0.legend(handles=handles, fontsize=8, loc="upper right")
    else:
        ax0.legend(fontsize=8, loc="upper right")

    labels = METRIC_COLS
    vals = [_finite_mean(metric_series[name]) for name in labels]
    ax1.bar(np.arange(len(labels)), vals, color="#1f77b4", alpha=0.85)
    ax1.set_xticks(np.arange(len(labels)))
    ax1.set_xticklabels(labels, rotation=50, ha="right", fontsize=7)
    ax1.set_ylabel("mean over episodes")
    ax1.set_title("Aggregate metric means")
    ax1.grid(True, alpha=0.3, axis="y")

    metrics_box = [(name, metric_series[name]) for name in METRIC_COLS]
    if has_outcome and n_succ > 0 and n_fail > 0:
        data_s = []
        data_f = []
        names = []
        for name, arr in metrics_box:
            s_vals = arr[succ == 1]
            f_vals = arr[succ == 0]
            s_vals = s_vals[np.isfinite(s_vals)]
            f_vals = f_vals[np.isfinite(f_vals)]
            if len(s_vals) == 0 and len(f_vals) == 0:
                continue
            names.append(name)
            data_s.append(s_vals if len(s_vals) else np.array([np.nan]))
            data_f.append(f_vals if len(f_vals) else np.array([np.nan]))
        positions_s = np.arange(len(names)) * 2.0 - 0.3
        positions_f = np.arange(len(names)) * 2.0 + 0.3
        bp1 = ax2.boxplot(
            data_s, positions=positions_s, widths=0.5, patch_artist=True, showfliers=True
        )
        bp2 = ax2.boxplot(
            data_f, positions=positions_f, widths=0.5, patch_artist=True, showfliers=True
        )
        for box in bp1["boxes"]:
            box.set_facecolor("#2ca02c")
            box.set_alpha(0.55)
        for box in bp2["boxes"]:
            box.set_facecolor("#d62728")
            box.set_alpha(0.55)
        ax2.set_xticks(np.arange(len(names)) * 2.0)
        ax2.set_xticklabels(names, rotation=50, ha="right", fontsize=7)
        ax2.set_title("Success vs failure (episode means)")
        ax2.set_ylabel("value")
        ax2.legend(
            handles=[
                Patch(facecolor="#2ca02c", alpha=0.55, label="success"),
                Patch(facecolor="#d62728", alpha=0.55, label="failure"),
            ],
            fontsize=8,
        )
        ax2.grid(True, alpha=0.3, axis="y")
    else:
        ax2.axis("off")
        ax2.text(0.5, 0.5, "need success & failure for boxplots", ha="center")

    ax3.axis("off")
    table_rows = [["metric", "mean", "median", "p90"]]

    def add_row(name: str, arr: np.ndarray) -> None:
        v = arr[np.isfinite(arr)]
        if len(v) == 0:
            return
        table_rows.append(
            [name, f"{v.mean():.3f}", f"{np.median(v):.3f}", f"{np.quantile(v, 0.9):.3f}"]
        )

    for name in METRIC_COLS:
        add_row(name, metric_series[name])
    if has_outcome and np.isfinite(sr):
        table_rows.insert(1, ["success_rate", f"{sr:.3f}", f"{n_succ}/{n_succ + n_fail}", ""])

    table = ax3.table(
        cellText=table_rows,
        loc="center",
        cellLoc="center",
        colWidths=[0.34, 0.22, 0.22, 0.22],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.5)
    table.scale(1.0, 1.35)
    for (r, c), cell in table.get_celld().items():
        if r == 0:
            cell.set_facecolor("#e8e8e8")
            cell.set_text_props(fontweight="bold")
        cell.set_edgecolor("#cccccc")
    ax3.set_title("Aggregate statistics (episode means)", fontsize=11, pad=8)

    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_chunk_surprise_run_summary(
    surprise_root: Union[str, Path],
    *,
    successes: Optional[Sequence[int]] = None,
    env_id: str = "",
    dpi: int = 120,
) -> Optional[RunSummaryPaths]:
    """Write summary CSVs + figure under surprise_root. Returns paths or None."""
    surprise_root = Path(surprise_root)
    rows = collect_episode_rows(surprise_root, successes=successes)
    if not rows:
        return None
    episodes_csv = surprise_root / "summary_episodes.csv"
    overall_csv = surprise_root / "summary_overall.csv"
    figure = surprise_root / "summary.png"
    write_episodes_csv(episodes_csv, rows)
    write_overall_csv(overall_csv, rows)
    _plot_summary(rows, figure, env_id=env_id, dpi=dpi)
    return RunSummaryPaths(
        episodes_csv=episodes_csv,
        overall_csv=overall_csv,
        figure=figure,
    )
