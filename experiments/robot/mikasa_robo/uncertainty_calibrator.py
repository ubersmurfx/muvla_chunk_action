"""Logistic calibrators F(m) → u ∈ (0, 1) from surprise metrics.

Features (default):
  overlap_l2_mean, bid_lb, vlm_l2_top

Two parallel heads (same features, different labels):

  * **importance** (`important`) — phase-transition window → memory-write score
  * **fail** (`near_fail`) — last-K steps of failed episodes → fail-risk score

Neither is full predictive p(a|o); fail-F is the closer uncertainty *proxy*.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

DEFAULT_METRICS = (
    "overlap_l2_mean",
    "bid_lb",
    "vlm_l2_top",
)

FAIL_MODES = ("last_k", "all_failed")


def fit_logistic(X: np.ndarray, y: np.ndarray, *, l2: float = 1e-3) -> np.ndarray:
    """Return weights w for p = σ(X @ w). Bias must be the last column of X."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    w0 = np.zeros(X.shape[1], dtype=np.float64)

    def nll(w):
        p = np.clip(expit(X @ w), 1e-6, 1 - 1e-6)
        return -float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))) + l2 * float(np.dot(w, w))

    return minimize(nll, w0, method="L-BFGS-B").x


def near_fail_labels(
    n_steps: int,
    success: bool,
    *,
    mode: str = "last_k",
    k: int = 5,
) -> np.ndarray:
    """Binary near-fail labels for one episode."""
    y = np.zeros(int(n_steps), dtype=np.int64)
    if success or n_steps <= 0:
        return y
    mode = str(mode)
    if mode == "all_failed":
        y[:] = 1
    elif mode == "last_k":
        kk = max(1, min(int(k), int(n_steps)))
        y[-kk:] = 1
    else:
        raise ValueError(f"unknown fail mode {mode!r}; expected one of {FAIL_MODES}")
    return y


def load_episode_success_map(run_dir: Path) -> dict[int, int]:
    """Map episode_idx → success (0/1) from summary_episodes.csv if present."""
    path = Path(run_dir) / "summary_episodes.csv"
    out: dict[int, int] = {}
    if not path.exists():
        return out
    with path.open() as f:
        for row in csv.DictReader(f):
            try:
                ep = int(float(row["episode"]))
                suc = int(float(row.get("success", "") or 0))
            except (KeyError, TypeError, ValueError):
                continue
            out[ep] = suc
    return out


@dataclass
class ImportanceCalibrator:
    """Z-score + logistic map from surprise metrics to u ∈ (0, 1).

    Used for both importance-F and fail-F (see ``label`` / ``target``).
    """

    metrics: tuple[str, ...] = DEFAULT_METRICS
    label: str = "important"
    target: str = "importance"  # "importance" | "fail"
    mu: Optional[np.ndarray] = None
    sd: Optional[np.ndarray] = None
    weights: Optional[np.ndarray] = None  # len = n_metrics + 1 (bias last)
    train_auroc: Optional[float] = None
    n_train_steps: int = 0
    n_train_pos: int = 0
    meta: Optional[dict[str, Any]] = None

    @property
    def is_fitted(self) -> bool:
        return self.mu is not None and self.sd is not None and self.weights is not None

    @property
    def out_col(self) -> str:
        return "fail_u" if self.target == "fail" or self.label in ("near_fail", "fail") else "importance_u"

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ImportanceCalibrator":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[1] != len(self.metrics):
            raise ValueError(f"expected X shape (N, {len(self.metrics)}), got {X.shape}")
        mask = np.isfinite(X).all(axis=1) & np.isfinite(y)
        X, y = X[mask], y[mask]
        if X.shape[0] < 4 or np.unique(y).size < 2:
            raise ValueError(
                f"need ≥4 finite rows and both classes; got N={X.shape[0]} "
                f"pos={int((y == 1).sum())} neg={int((y == 0).sum())}"
            )
        self.mu = np.nanmean(X, axis=0)
        self.sd = np.nanstd(X, axis=0)
        self.sd = np.where(self.sd < 1e-8, 1.0, self.sd)
        Z = (X - self.mu) / self.sd
        Zb = np.column_stack([Z, np.ones(len(Z))])
        self.weights = fit_logistic(Zb, y)
        u = expit(Zb @ self.weights)
        from experiments.robot.mikasa_robo.validate_metric_labels import binary_auroc

        self.train_auroc = float(binary_auroc(y, u))
        self.n_train_steps = int(len(y))
        self.n_train_pos = int((y == 1).sum())
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("calibrator is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != len(self.metrics):
            raise ValueError(f"expected {len(self.metrics)} features, got {X.shape[1]}")
        out = np.full(X.shape[0], np.nan, dtype=np.float64)
        mask = np.isfinite(X).all(axis=1)
        if not mask.any():
            return out
        Z = (X[mask] - self.mu) / self.sd
        Zb = np.column_stack([Z, np.ones(int(mask.sum()))])
        out[mask] = expit(Zb @ self.weights)
        return out

    def predict_from_metric_dict(self, row: dict[str, Any]) -> float:
        x = np.asarray([float(row.get(m, np.nan)) for m in self.metrics], dtype=np.float64)
        return float(self.predict(x)[0])

    def to_dict(self) -> dict[str, Any]:
        if not self.is_fitted:
            raise RuntimeError("calibrator is not fitted")
        ctype = "fail_logistic_zscore" if self.target == "fail" else "importance_logistic_zscore"
        return {
            "version": 1,
            "type": ctype,
            "target": self.target,
            "metrics": list(self.metrics),
            "label": self.label,
            "out_col": self.out_col,
            "mu": [float(x) for x in self.mu.tolist()],
            "sd": [float(x) for x in self.sd.tolist()],
            "weights": [float(x) for x in self.weights.tolist()],
            "train_auroc": self.train_auroc,
            "n_train_steps": self.n_train_steps,
            "n_train_pos": self.n_train_pos,
            "meta": self.meta or {},
        }

    def save(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ImportanceCalibrator":
        data = json.loads(Path(path).read_text())
        label = str(data.get("label", "important"))
        target = str(data.get("target") or ("fail" if label in ("near_fail", "fail") else "importance"))
        if data.get("type") == "fail_logistic_zscore":
            target = "fail"
        return cls(
            metrics=tuple(data["metrics"]),
            label=label,
            target=target,
            mu=np.asarray(data["mu"], dtype=np.float64),
            sd=np.asarray(data["sd"], dtype=np.float64),
            weights=np.asarray(data["weights"], dtype=np.float64),
            train_auroc=data.get("train_auroc"),
            n_train_steps=int(data.get("n_train_steps", 0)),
            n_train_pos=int(data.get("n_train_pos", 0)),
            meta=data.get("meta") or {},
        )


MetricCalibrator = ImportanceCalibrator


def episodes_to_xy(
    episodes: Sequence[dict],
    metrics: Sequence[str] = DEFAULT_METRICS,
) -> tuple[np.ndarray, np.ndarray]:
    X = np.column_stack(
        [np.concatenate([e["metrics"][m] for e in episodes]) for m in metrics]
    )
    y = np.concatenate([e["y"] for e in episodes]).astype(np.float64)
    return X, y


def load_episodes_with_fail_labels(
    run_dirs: Sequence[Union[str, Path]],
    metrics: Sequence[str] = DEFAULT_METRICS,
    *,
    fail_mode: str = "last_k",
    fail_k: int = 5,
) -> list[dict]:
    """Load ep CSVs and set y = near_fail from summary_episodes success."""
    from experiments.robot.mikasa_robo.validate_metric_labels import load_episode_csvs

    episodes: list[dict] = []
    for d in run_dirs:
        d = Path(d)
        eps = load_episode_csvs(d, metrics, label_col="important", require_label=False)
        success_map = load_episode_success_map(d)
        for ep in eps:
            ep_idx = int(ep.get("episode_idx", -1))
            if ep_idx not in success_map:
                raise ValueError(
                    f"episode {ep_idx} missing from {d}/summary_episodes.csv "
                    "(need success column to build near_fail labels)"
                )
            success = bool(success_map[ep_idx])
            n = len(ep["y"])
            y = near_fail_labels(n, success, mode=fail_mode, k=fail_k)
            ep["y"] = y
            ep["success"] = int(success)
            ep["near_fail"] = y
            ep["label_name"] = "near_fail"
        episodes.extend(eps)
    return episodes


def fit_from_run_dirs(
    run_dirs: Sequence[Union[str, Path]],
    *,
    metrics: Sequence[str] = DEFAULT_METRICS,
    label: str = "important",
    target: str = "importance",
    fail_mode: str = "last_k",
    fail_k: int = 5,
    meta: Optional[dict[str, Any]] = None,
) -> tuple[ImportanceCalibrator, list[dict]]:
    from experiments.robot.mikasa_robo.validate_metric_labels import load_episode_csvs

    if target == "fail" or label in ("near_fail", "fail"):
        target = "fail"
        label = "near_fail"
        episodes = load_episodes_with_fail_labels(
            run_dirs, metrics, fail_mode=fail_mode, fail_k=fail_k
        )
    else:
        target = "importance"
        label = "important"
        episodes = []
        for d in run_dirs:
            episodes.extend(load_episode_csvs(Path(d), metrics, label_col=label))

    if not episodes:
        raise ValueError("no episodes found in run_dirs")
    X, y = episodes_to_xy(episodes, metrics)
    cal = ImportanceCalibrator(metrics=tuple(metrics), label=label, target=target, meta=meta or {})
    cal.meta = {
        **(meta or {}),
        "run_dirs": [str(Path(d)) for d in run_dirs],
        "n_episodes": len(episodes),
        "fail_mode": fail_mode if target == "fail" else None,
        "fail_k": int(fail_k) if target == "fail" else None,
        "n_failed_episodes": int(sum(1 for e in episodes if int(e.get("success", 1)) == 0))
        if target == "fail"
        else None,
    }
    cal.fit(X, y)
    return cal, episodes


def leave_one_episode_out_auroc(
    episodes: Sequence[dict],
    metrics: Sequence[str] = DEFAULT_METRICS,
    *,
    target: str = "importance",
) -> float:
    from experiments.robot.mikasa_robo.validate_metric_labels import binary_auroc

    if len(episodes) < 2:
        return float("nan")
    scores, labels = [], []
    for hold in range(len(episodes)):
        train = [episodes[i] for i in range(len(episodes)) if i != hold]
        test = episodes[hold]
        X_tr, y_tr = episodes_to_xy(train, metrics)
        mask = np.isfinite(X_tr).all(axis=1) & np.isfinite(y_tr)
        X_tr, y_tr = X_tr[mask], y_tr[mask]
        if X_tr.shape[0] < 4 or np.unique(y_tr).size < 2:
            continue
        cal = ImportanceCalibrator(metrics=tuple(metrics), target=target)
        cal.fit(X_tr, y_tr)
        X_te, y_te = episodes_to_xy([test], metrics)
        u = cal.predict(X_te)
        m = np.isfinite(u) & np.isfinite(y_te)
        if m.any():
            scores.append(u[m])
            labels.append(y_te[m])
    if not scores:
        return float("nan")
    return float(binary_auroc(np.concatenate(labels), np.concatenate(scores)))


def apply_calibrator_to_csv(
    csv_path: Path,
    calibrator: ImportanceCalibrator,
    *,
    out_col: Optional[str] = None,
    near_fail: Optional[np.ndarray] = None,
) -> int:
    """Rewrite one ep*_l2.csv adding/updating score column. Returns #finite u."""
    out_col = out_col or calibrator.out_col
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return 0
    fieldnames = list(rows[0].keys())
    insert_after = "important" if "important" in fieldnames else None
    for col in (out_col, "near_fail"):
        if col == "near_fail" and near_fail is None:
            continue
        if col not in fieldnames:
            if insert_after and insert_after in fieldnames:
                idx = fieldnames.index(insert_after) + 1
                fieldnames = fieldnames[:idx] + [col] + fieldnames[idx:]
                insert_after = col
            else:
                fieldnames.append(col)
    n_ok = 0
    for i, row in enumerate(rows):
        if near_fail is not None and i < len(near_fail):
            row["near_fail"] = str(int(near_fail[i]))
        try:
            x = np.asarray(
                [
                    float("nan")
                    if row.get(m) in (None, "", "nan", "None")
                    else float(row[m])
                    for m in calibrator.metrics
                ],
                dtype=np.float64,
            )
        except (KeyError, TypeError, ValueError):
            row[out_col] = ""
            continue
        u = float(calibrator.predict(x)[0])
        if np.isfinite(u):
            row[out_col] = f"{u:.8f}"
            n_ok += 1
        else:
            row[out_col] = ""
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return n_ok


def plot_score_from_csv(
    csv_path: Path,
    *,
    score_col: str = "importance_u",
    label_col: str = "important",
    out_path: Optional[Path] = None,
    title_suffix: str = "",
) -> Optional[Path]:
    """Plot a score column (+ binary labels) from an ep*_l2.csv."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows or score_col not in rows[0]:
        return None
    steps, u, y, phases = [], [], [], []
    for r in rows:
        steps.append(int(float(r["step"])))
        phases.append(r.get("phase") or "")
        y.append(int(float(r.get(label_col, 0) or 0)))
        raw = r.get(score_col, "")
        u.append(float(raw) if raw not in ("", "nan", "None", None) else float("nan"))
    steps_a = np.asarray(steps)
    u_a = np.asarray(u, dtype=np.float64)
    y_a = np.asarray(y, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(10, 3.2))
    try:
        from experiments.robot.mikasa_robo.mikasa_phase import overlay_phases_on_axes

        overlay_phases_on_axes([ax], list(steps_a), phases, alpha=0.18)
    except Exception:
        pass
    color = "#d62728" if score_col == "fail_u" else "#6a3d9a"
    ax.plot(steps_a, u_a, "-o", color=color, linewidth=2, markersize=4, label=score_col)
    ax.scatter(
        steps_a[y_a == 1],
        np.where(np.isfinite(u_a[y_a == 1]), u_a[y_a == 1], 0.5),
        s=40,
        c="#e45756",
        zorder=5,
        label=f"{label_col}=1",
    )
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("step")
    ax.set_ylabel(score_col)
    ax.set_title(f"{csv_path.stem}{title_suffix}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    if out_path is None:
        stem = csv_path.stem.replace("_l2", f"_{score_col}")
        out_path = csv_path.parent / f"{stem}.png"
    else:
        out_path = Path(out_path)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def plot_importance_from_csv(csv_path: Path, out_path: Optional[Path] = None) -> Optional[Path]:
    return plot_score_from_csv(
        csv_path, score_col="importance_u", label_col="important", out_path=out_path
    )


def apply_calibrator_to_run_dir(
    run_dir: Union[str, Path],
    calibrator: ImportanceCalibrator,
    *,
    out_col: Optional[str] = None,
    plot: bool = False,
    fail_mode: str = "last_k",
    fail_k: int = 5,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    out_col = out_col or calibrator.out_col
    csvs = sorted(run_dir.glob("episode_*/ep*_l2.csv"))
    if not csvs:
        csvs = sorted(run_dir.glob("ep*_l2.csv"))
    success_map = load_episode_success_map(run_dir)
    n_files = 0
    n_scores = 0
    plots = []
    for path in csvs:
        near = None
        if calibrator.target == "fail":
            try:
                ep_idx = int(path.parent.name.split("_")[-1])
            except ValueError:
                ep_idx = -1
            with path.open() as f:
                nrows = sum(1 for _ in csv.DictReader(f))
            suc = bool(success_map.get(ep_idx, 1))
            near = near_fail_labels(nrows, suc, mode=fail_mode, k=fail_k)
        n_scores += apply_calibrator_to_csv(
            path, calibrator, out_col=out_col, near_fail=near
        )
        n_files += 1
        if plot:
            label_col = "near_fail" if out_col == "fail_u" else "important"
            p = plot_score_from_csv(path, score_col=out_col, label_col=label_col)
            if p is not None:
                plots.append(str(p))
    return {
        "run_dir": str(run_dir),
        "n_csv": n_files,
        "n_finite_u": n_scores,
        "out_col": out_col,
        "plots": plots,
    }
