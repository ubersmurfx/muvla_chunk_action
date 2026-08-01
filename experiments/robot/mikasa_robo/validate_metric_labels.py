#!/usr/bin/env python3
"""Validate surprise metrics against MIKASA phase-importance auto-labels.

Reads ``ep*_l2.csv`` under a chunk_surprise run (or env) directory and reports
how well each metric ranks ``important`` frames (phase-transition windows):

  overlap_l2_mean, bid_lb, vlm_l2_top

Also fits a tiny logistic ``F(m)`` on z-scored metrics with leave-one-episode-out
AUROC (numpy + scipy only — no sklearn).

Usage::

    python experiments/robot/mikasa_robo/validate_metric_labels.py \\
        --run_dir chunk_surprise/2026_07_27-20_43_58/RememberColor3-VLA-v0

Or call ``validate_run_dir(path)`` from eval after a run finishes.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

DEFAULT_METRICS = (
    "overlap_l2_mean",
    "bid_lb",
    "vlm_l2_top",
)


def binary_auroc(y: np.ndarray, score: np.ndarray) -> float:
    """Mann–Whitney AUROC; NaN if undefined (no pos/neg or all-NaN scores)."""
    curve = roc_curve(y, score)
    return float(curve["auroc"])


def roc_curve(y: np.ndarray, score: np.ndarray) -> dict:
    """Full ROC: FPR/TPR over score thresholds (higher score → more positive).

    Returns dict with ``fpr``, ``tpr``, ``thresholds``, ``auroc``.
    Thresholds follow descending unique scores; the curve is closed at (0,0)
    and (1,1).
    """
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    mask = np.isfinite(s) & np.isfinite(y)
    y, s = y[mask], s[mask]
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    empty = {
        "fpr": np.asarray([0.0, 1.0], dtype=np.float64),
        "tpr": np.asarray([0.0, 1.0], dtype=np.float64),
        "thresholds": np.asarray([np.inf, -np.inf], dtype=np.float64),
        "auroc": float("nan"),
        "n_pos": n_pos,
        "n_neg": n_neg,
    }
    if n_pos == 0 or n_neg == 0 or s.size == 0:
        return empty

    # Sort by score descending (predict positive when score >= threshold).
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]

    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)

    # Keep last index of each tied score so ties share one operating point.
    distinct = np.r_[np.where(np.diff(s_sorted) != 0)[0], len(s_sorted) - 1]
    tps = tps[distinct]
    fps = fps[distinct]
    thr = s_sorted[distinct]

    tpr = tps / float(n_pos)
    fpr = fps / float(n_neg)
    # Close curve at origin (before any positives predicted).
    fpr = np.r_[0.0, fpr]
    tpr = np.r_[0.0, tpr]
    thr = np.r_[np.inf, thr]

    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return {
        "fpr": fpr.astype(np.float64),
        "tpr": tpr.astype(np.float64),
        "thresholds": thr.astype(np.float64),
        "auroc": auroc,
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def point_biserial(y: np.ndarray, score: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    s = np.asarray(score, dtype=np.float64).reshape(-1)
    mask = np.isfinite(s) & np.isfinite(y)
    y, s = y[mask], s[mask]
    if y.size < 2 or np.unique(y).size < 2:
        return float("nan")
    return float(np.corrcoef(y, s)[0, 1])


def _zscore(x: np.ndarray) -> np.ndarray:
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    out = (x - mu) / sd
    return np.nan_to_num(out, nan=0.0)


def fit_logistic(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return weights w for p = σ(X @ w), with bias as last column of X."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n_feat = X.shape[1]
    w0 = np.zeros(n_feat, dtype=np.float64)

    def nll(w):
        p = expit(X @ w)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return -float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) + 1e-3 * float(np.dot(w, w))

    res = minimize(nll, w0, method="L-BFGS-B")
    return res.x


# Older eval dumps used unc_* names for the head-sample uncertainty metrics.
_METRIC_ALIASES: dict[str, tuple[str, ...]] = {
    "sample_std_mean": ("unc_std_mean",),
    "sample_std_exec": ("unc_std_exec",),
    "sample_std_xyz_mean": ("unc_std_xyz_mean",),
    "sample_maxgap_mean": ("unc_maxgap_mean",),
    "sample_maxgap_exec": ("unc_maxgap_exec",),
    "sample_maxgap_xyz_mean": ("unc_maxgap_xyz_mean",),
}


def _resolve_metric_col(fields: set[str] | dict.keys, name: str) -> Optional[str]:
    if name in fields:
        return name
    for alt in _METRIC_ALIASES.get(name, ()):
        if alt in fields:
            return alt
    return None


def load_episode_csvs(
    run_dir: Path,
    metrics: Sequence[str],
    label_col: str = "important",
    *,
    require_label: bool = True,
) -> list[dict]:
    """Load per-episode arrays from ep*_l2.csv (optionally under episode_*).

    If ``require_label`` is False (fail-F training on older dumps), missing
    ``phase`` / label columns are tolerated and ``y`` is filled with zeros
    (caller overwrites labels).
    """
    csvs = sorted(run_dir.glob("episode_*/ep*_l2.csv"))
    if not csvs:
        csvs = sorted(run_dir.glob("ep*_l2.csv"))
    episodes = []
    for path in csvs:
        with path.open() as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        if not rows:
            continue
        fields = rows[0].keys()
        has_label = label_col in fields and "phase" in fields
        if require_label and not has_label:
            # Old runs without phase columns — skip for importance validation.
            continue
        n = len(rows)
        if has_label:
            y = np.asarray([int(float(r[label_col])) for r in rows], dtype=np.int64)
            phase = [r.get("phase") or "" for r in rows]
            phase_changed = np.asarray(
                [int(float(r.get("phase_changed", 0) or 0)) for r in rows], dtype=np.int64
            )
        else:
            y = np.zeros(n, dtype=np.int64)
            phase = [""] * n
            phase_changed = np.zeros(n, dtype=np.int64)
        ep = {
            "path": str(path),
            "episode_idx": int(path.parent.name.split("_")[-1])
            if path.parent.name.startswith("episode_")
            else -1,
            "phase": phase,
            "y": y,
            "phase_changed": phase_changed,
            "metrics": {},
        }
        ok = True
        for m in metrics:
            col = _resolve_metric_col(fields, m)
            if col is None:
                ok = False
                break
            ep["metrics"][m] = np.asarray(
                [float(r[col]) if r[col] not in ("", "nan", "None") else np.nan for r in rows],
                dtype=np.float64,
            )
        if ok:
            episodes.append(ep)
    return episodes


def validate_episodes(
    episodes: list[dict],
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> dict:
    if not episodes:
        return {
            "n_episodes": 0,
            "n_steps": 0,
            "n_important": 0,
            "per_metric": {},
            "logistic_loo_auroc": float("nan"),
            "roc_curves": {},
            "error": "no episodes with phase/important columns",
        }

    y_all = np.concatenate([e["y"] for e in episodes])
    n_imp = int(y_all.sum())
    per_metric = {}
    roc_curves: dict[str, dict] = {}
    for m in metrics:
        scores = np.concatenate([e["metrics"][m] for e in episodes])
        curve = roc_curve(y_all, scores)
        roc_curves[m] = curve
        per_metric[m] = {
            "auroc": float(curve["auroc"]),
            "point_biserial": point_biserial(y_all, scores),
            "mean_important": float(np.nanmean(scores[y_all == 1])) if n_imp else float("nan"),
            "mean_other": float(np.nanmean(scores[y_all == 0])) if (y_all == 0).any() else float("nan"),
        }

    # Leave-one-episode-out logistic on z-scored metrics.
    loo_scores = []
    loo_y = []
    if len(episodes) >= 2 and n_imp > 0 and (y_all == 0).any():
        for hold in range(len(episodes)):
            train = [episodes[i] for i in range(len(episodes)) if i != hold]
            test = episodes[hold]
            X_tr = np.column_stack([np.concatenate([e["metrics"][m] for e in train]) for m in metrics])
            y_tr = np.concatenate([e["y"] for e in train])
            # Drop rows with any NaN metric.
            tr_mask = np.isfinite(X_tr).all(axis=1) & np.isfinite(y_tr)
            X_tr, y_tr = X_tr[tr_mask], y_tr[tr_mask]
            if y_tr.size < 4 or np.unique(y_tr).size < 2:
                continue
            X_tr_z = _zscore(X_tr)
            X_tr_b = np.column_stack([X_tr_z, np.ones(len(X_tr_z))])
            w = fit_logistic(X_tr_b, y_tr)

            X_te = np.column_stack([test["metrics"][m] for m in metrics])
            y_te = test["y"]
            te_mask = np.isfinite(X_te).all(axis=1) & np.isfinite(y_te)
            X_te, y_te = X_te[te_mask], y_te[te_mask]
            if X_te.size == 0:
                continue
            # Apply train z-score params.
            mu = np.nanmean(X_tr, axis=0)
            sd = np.nanstd(X_tr, axis=0)
            sd = np.where(sd < 1e-8, 1.0, sd)
            X_te_z = np.nan_to_num((X_te - mu) / sd, nan=0.0)
            X_te_b = np.column_stack([X_te_z, np.ones(len(X_te_z))])
            loo_scores.append(expit(X_te_b @ w))
            loo_y.append(y_te)

    if loo_scores:
        loo_s = np.concatenate(loo_scores)
        loo_ylab = np.concatenate(loo_y)
        logistic_curve = roc_curve(loo_ylab, loo_s)
        logistic_auroc = float(logistic_curve["auroc"])
        roc_curves["F(m) LOO"] = logistic_curve
    else:
        logistic_auroc = float("nan")

    return {
        "n_episodes": len(episodes),
        "n_steps": int(y_all.size),
        "n_important": n_imp,
        "positive_rate": float(n_imp / max(y_all.size, 1)),
        "per_metric": per_metric,
        "logistic_loo_auroc": logistic_auroc,
        "metrics": list(metrics),
        "label": "important",
        "roc_curves": roc_curves,
    }


def _jsonable_result(result: dict) -> dict:
    """Drop/convert numpy ROC arrays for JSON dump."""
    out = {k: v for k, v in result.items() if k != "roc_curves"}
    curves = result.get("roc_curves") or {}
    out["roc_curves"] = {
        name: {
            "auroc": float(c["auroc"]) if np.isfinite(c["auroc"]) else None,
            "n_pos": int(c.get("n_pos", 0)),
            "n_neg": int(c.get("n_neg", 0)),
            "fpr": [float(x) for x in np.asarray(c["fpr"]).tolist()],
            "tpr": [float(x) for x in np.asarray(c["tpr"]).tolist()],
            "thresholds": [
                None if not np.isfinite(x) else float(x)
                for x in np.asarray(c["thresholds"]).tolist()
            ],
        }
        for name, c in curves.items()
    }
    return out


def _write_roc_csv(path: Path, roc_curves: dict) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "point_idx", "fpr", "tpr", "threshold", "auroc"])
        for name, c in roc_curves.items():
            fpr = np.asarray(c["fpr"])
            tpr = np.asarray(c["tpr"])
            thr = np.asarray(c["thresholds"])
            auroc = c["auroc"]
            auroc_s = f"{auroc:.8f}" if np.isfinite(auroc) else ""
            for i in range(len(fpr)):
                t = thr[i]
                t_s = "" if not np.isfinite(t) else f"{float(t):.8f}"
                w.writerow([name, i, f"{float(fpr[i]):.8f}", f"{float(tpr[i]):.8f}", t_s, auroc_s])


def _plot_validation_figures(run_dir: Path, result: dict) -> dict[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths: dict[str, str] = {}
    colors = {
        "overlap_l2_mean": "#4c78a8",
        "bid_lb": "#f58518",
        "vlm_l2_top": "#54a24b",
        "F(m) LOO": "#b279a2",
    }
    short = {
        "overlap_l2_mean": "L2",
        "bid_lb": "BID",
        "vlm_l2_top": "VLM_top",
        "F(m) LOO": "F(m) LOO",
    }

    # ── bar chart of AUROCs ──────────────────────────────────────────
    names = list(result["per_metric"].keys()) + ["F(m) LOO"]
    vals = [result["per_metric"][m]["auroc"] for m in result["per_metric"]] + [
        result["logistic_loo_auroc"]
    ]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    bar_colors = [colors.get(n, "#999999") for n in names]
    ax.bar(names, [v if np.isfinite(v) else 0.0 for v in vals], color=bar_colors)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="chance")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("AUROC vs important (phase ±window)")
    ax.set_title(
        f"Metric validation · {run_dir.name}\n"
        f"N_ep={result['n_episodes']}  N_steps={result['n_steps']}  "
        f"pos={result['n_important']} ({100 * result['positive_rate']:.1f}%)"
    )
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig_path = run_dir / "validation_phase_labels.png"
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)
    paths["output_png"] = str(fig_path)

    # ── full ROC curves ──────────────────────────────────────────────
    roc_curves = result.get("roc_curves") or {}
    if roc_curves:
        fig, ax = plt.subplots(figsize=(6.2, 6.0))
        ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="chance (AUROC=0.50)")
        for name, c in roc_curves.items():
            auroc = c["auroc"]
            if not np.isfinite(auroc):
                continue
            label = f"{short.get(name, name)} (AUROC={auroc:.3f})"
            ax.plot(
                c["fpr"],
                c["tpr"],
                "-",
                color=colors.get(name, None),
                linewidth=2.0,
                label=label,
            )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(
            f"ROC vs important · {run_dir.name}\n"
            f"N_ep={result['n_episodes']}  N_steps={result['n_steps']}  "
            f"pos={result['n_important']}"
        )
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        roc_png = run_dir / "validation_roc_curves.png"
        fig.savefig(roc_png, dpi=130)
        plt.close(fig)
        paths["output_roc_png"] = str(roc_png)

    return paths


def validate_run_dir(
    run_dir: Path | str,
    *,
    metrics: Sequence[str] = DEFAULT_METRICS,
    label_col: str = "important",
    write_outputs: bool = True,
) -> dict:
    run_dir = Path(run_dir)
    episodes = load_episode_csvs(run_dir, metrics, label_col=label_col)
    result = validate_episodes(episodes, metrics=metrics)
    result["run_dir"] = str(run_dir)

    if write_outputs and result["n_episodes"] > 0:
        out_json = run_dir / "validation_phase_labels.json"
        out_csv = run_dir / "validation_phase_labels.csv"
        out_json.write_text(json.dumps(_jsonable_result(result), indent=2, sort_keys=True))
        with out_csv.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["metric", "auroc", "point_biserial", "mean_important", "mean_other"])
            for m, stats in result["per_metric"].items():
                w.writerow(
                    [
                        m,
                        f"{stats['auroc']:.6f}" if np.isfinite(stats["auroc"]) else "",
                        f"{stats['point_biserial']:.6f}"
                        if np.isfinite(stats["point_biserial"])
                        else "",
                        f"{stats['mean_important']:.6f}"
                        if np.isfinite(stats["mean_important"])
                        else "",
                        f"{stats['mean_other']:.6f}" if np.isfinite(stats["mean_other"]) else "",
                    ]
                )
            w.writerow([])
            w.writerow(
                [
                    "logistic_F(m)_loo",
                    f"{result['logistic_loo_auroc']:.6f}"
                    if np.isfinite(result["logistic_loo_auroc"])
                    else "",
                    "",
                    "",
                    "",
                ]
            )
        result["output_json"] = str(out_json)
        result["output_csv"] = str(out_csv)

        roc_csv = run_dir / "validation_roc_curves.csv"
        _write_roc_csv(roc_csv, result.get("roc_curves") or {})
        result["output_roc_csv"] = str(roc_csv)

        try:
            paths = _plot_validation_figures(run_dir, result)
            result.update(paths)
        except Exception as ex:
            result["plot_error"] = str(ex)

    # Keep numpy arrays out of the printed JSON from main().
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_dir", type=str, required=True, help="chunk_surprise/.../<env_id> directory")
    p.add_argument(
        "--metrics",
        type=str,
        default=",".join(DEFAULT_METRICS),
        help="comma-separated metric columns",
    )
    p.add_argument("--label", type=str, default="important", help="label column (important|phase_changed)")
    args = p.parse_args(argv)
    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    result = validate_run_dir(args.run_dir, metrics=metrics, label_col=args.label)
    # Compact console summary (full ROC points live in csv/json/png).
    summary = {
        "run_dir": result.get("run_dir"),
        "n_episodes": result.get("n_episodes"),
        "n_steps": result.get("n_steps"),
        "n_important": result.get("n_important"),
        "positive_rate": result.get("positive_rate"),
        "per_metric_auroc": {
            m: st.get("auroc") for m, st in (result.get("per_metric") or {}).items()
        },
        "logistic_loo_auroc": result.get("logistic_loo_auroc"),
        "output_csv": result.get("output_csv"),
        "output_png": result.get("output_png"),
        "output_roc_png": result.get("output_roc_png"),
        "output_roc_csv": result.get("output_roc_csv"),
        "error": result.get("error"),
        "plot_error": result.get("plot_error"),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if result.get("n_episodes", 0) == 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
