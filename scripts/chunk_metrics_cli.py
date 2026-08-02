#!/usr/bin/env python
"""Compute selected canonical metrics for an episode, task, or task root.

Two stored input formats and live mode, one output format:

  --live      run the policy now (needs torch, a GPU and a checkpoint). This is the only
              source that produces the VLM patch metrics, because they need the projected
              vision tokens of the running model.
  run         read the epXXX_l2.csv files an earlier eval already wrote. No GPU.
  trace       recompute everything from a saved trace's steps.npz. Numpy only, no GPU;
              vlm_l2_top comes out NaN (traces do not store projected patches); memory
              metrics are read from memory.npz when present.

Examples::

    python scripts/chunk_metrics_cli.py --list
    python scripts/chunk_metrics_cli.py --selftest
    python scripts/chunk_metrics_cli.py --input <episode_dir> --metrics a14_trans
    python scripts/chunk_metrics_cli.py --input <task_dir> --metrics bid_lb memory_l2 --output task.csv
    python scripts/chunk_metrics_cli.py --input <tasks_root> --metrics all --output all.csv
    python scripts/chunk_metrics_cli.py --metrics vlm_l2_top --live \
        --pretrained_checkpoint "$CKPT_DIR" --env_id RememberColor5-VLA-v0 --num_trials 3

Row t holds the pair (chunk emitted at t-1, chunk emitted at t) — the same convention the
live pipeline writes — so row 0 is NaN for every temporal metric.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.robot.mikasa_robo.action_chunk_visualizer import (  # noqa: E402
    BID_RHO,
    CUMULATIVE_BASE_SIGNAL,
    CUMULATIVE_COLUMNS,
    EPISODE_CSV_COLUMNS,
    LIVE_ONLY_COLUMNS,
    MEMORY_COLUMNS,
    METRIC_COLUMNS,
    compute_chunk_overlap_metrics,
    compute_memory_token_metrics,
    compute_vlm_patch_surprise,
)
from experiments.robot.mikasa_robo.chunk_metrics_extra import (  # noqa: E402
    ChunkMetricCalibration,
    compute_chunk_pair_extras,
    cumulative_features,
)

PHASE_NAMES_DEFAULT = {0: "cue", 1: "empty", 2: "manip"}

ACTION_METRICS = {"overlap_l2_mean", "bid_lb"}
EXTRA_METRICS = {"a7_cos_trans", "a14_trans", "a15_rot", "a16_grip"}


def resolve_metrics(raw: Optional[list[str]]) -> list[str]:
    if not raw:
        raise ValueError("--metrics needs one or more metric names, or 'all'")
    names: list[str] = []
    for item in raw:
        names.extend(part.strip() for part in item.split(",") if part.strip())
    if not names:
        raise ValueError("--metrics needs one or more metric names, or 'all'")
    if "all" in names:
        if len(names) != 1:
            raise ValueError("'all' must be used alone, not together with metric names")
        return list(METRIC_COLUMNS)
    unknown = [name for name in names if name not in METRIC_COLUMNS]
    if unknown:
        raise ValueError(f"unknown metric(s): {', '.join(unknown)}; --list shows valid names")
    return list(dict.fromkeys(names))


def _trace_refs(root: Path) -> tuple[str, list[EpisodeRef]]:
    if (root / "steps.npz").is_file():
        return "episode", [EpisodeRef(root.parent.name, root.name, root, "trace")]
    direct = sorted(p.parent for p in root.glob("*/steps.npz"))
    if direct:
        return "task", [EpisodeRef(root.name, ep.name, ep, "trace") for ep in direct]
    nested = sorted(root.glob("*/*/steps.npz"))
    if nested:
        refs = [EpisodeRef(p.parent.parent.name, p.parent.name, p.parent, "trace") for p in nested]
        return "root", refs
    return "none", []


def _run_refs(root: Path) -> tuple[str, list[EpisodeRef]]:
    here = sorted(root.glob("ep*_l2.csv"))
    if here:
        if len(here) != 1:
            raise ValueError(f"expected one ep*_l2.csv under episode directory {root}, got {len(here)}")
        return "episode", [EpisodeRef(root.parent.name, root.name, here[0], "run")]
    direct = sorted(root.glob("episode_*/ep*_l2.csv"))
    if direct:
        return "task", [EpisodeRef(root.name, p.parent.name, p, "run") for p in direct]
    nested = sorted(root.glob("*/episode_*/ep*_l2.csv"))
    if nested:
        refs = [EpisodeRef(p.parent.parent.name, p.parent.name, p, "run") for p in nested]
        return "root", refs
    return "none", []


def discover_input(path: Path, source: str = "auto") -> tuple[str, str, list[EpisodeRef]]:
    path = path.resolve()
    if not path.is_dir():
        raise ValueError(f"--input must be an existing directory, got {path}")
    trace_level, trace = _trace_refs(path) if source in ("auto", "trace") else ("none", [])
    run_level, run = _run_refs(path) if source in ("auto", "run") else ("none", [])
    if source == "auto" and trace and run:
        raise ValueError(
            f"{path} contains both raw traces and canonical run CSVs; pass --source trace or --source run"
        )
    level, refs, resolved = ((trace_level, trace, "trace") if trace else
                             (run_level, run, "run") if run else ("none", [], source))
    if not refs:
        raise ValueError(f"no {source} episodes found under {path}")
    refs = sorted(refs, key=lambda r: (r.task, r.episode, str(r.path)))
    return resolved, level, refs


# --------------------------------------------------------------------------- episode model

class Episode:
    """One episode's metric table: a name -> (T,) array mapping plus step/phase axes."""

    def __init__(self, task: str, name: str, steps: np.ndarray, phases: list,
                 columns: dict, unavailable: Optional[set[str]] = None):
        self.task = task
        self.name = name
        self.steps = steps
        self.phases = phases
        self.columns = columns
        self.unavailable = set() if unavailable is None else set(unavailable)

    def __len__(self) -> int:
        return len(self.steps)


@dataclass(frozen=True)
class EpisodeRef:
    task: str
    episode: str
    path: Path
    source: str


@dataclass
class RunStats:
    tasks: set[str] = field(default_factory=set)
    episodes: int = 0
    steps: int = 0
    finite: dict[str, int] = field(default_factory=dict)
    nan: dict[str, int] = field(default_factory=dict)
    unavailable_episodes: dict[str, int] = field(default_factory=dict)

    @classmethod
    def for_metrics(cls, metrics: list[str]) -> "RunStats":
        return cls(
            finite={m: 0 for m in metrics},
            nan={m: 0 for m in metrics},
            unavailable_episodes={m: 0 for m in metrics},
        )

    def add(self, ep: Episode, metrics: list[str]) -> None:
        self.tasks.add(ep.task)
        self.episodes += 1
        self.steps += len(ep)
        for name in metrics:
            values = np.asarray(ep.columns[name], dtype=np.float64)
            self.finite[name] += int(np.isfinite(values).sum())
            self.nan[name] += int((~np.isfinite(values)).sum())
            if name in ep.unavailable:
                self.unavailable_episodes[name] += 1


def _phase_names(meta: dict) -> dict:
    raw = meta.get("phase_names") or {}
    if not raw:
        return dict(PHASE_NAMES_DEFAULT)
    return {int(k): str(v) for k, v in raw.items()}


def episode_from_trace(ref: EpisodeRef, metrics: list[str], *,
                       calibration: Optional[ChunkMetricCalibration] = None) -> Episode:
    """Compute only selected metrics from one raw trace episode."""
    trace_dir = ref.path
    with np.load(trace_dir / "steps.npz") as z:
        actions = z["actions"].astype(np.float64)
        phase_idx = z["phase"].astype(np.int64) if "phase" in z.files else None
    meta = {}
    meta_path = trace_dir / "meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)

    if (actions.ndim != 3 or actions.shape[0] < 1 or actions.shape[1] < 2
            or actions.shape[2] != 7):
        raise ValueError(f"expected actions of shape (T, H, 7), got {actions.shape}")
    T = actions.shape[0]
    if phase_idx is not None and (phase_idx.ndim != 1 or len(phase_idx) != T):
        raise ValueError(f"expected phase of shape ({T},), got {phase_idx.shape}")

    cols = {c: np.full(T, np.nan) for c in metrics}
    unavailable: set[str] = set()
    need_cumulative = any(c in CUMULATIVE_COLUMNS for c in metrics)
    selected_names = set(metrics)
    need_extra = bool(selected_names & EXTRA_METRICS)
    need_action = bool(selected_names & ACTION_METRICS) or need_extra or need_cumulative
    exec_l2 = np.full(T, np.nan) if need_cumulative else None
    if need_action:
        for t in range(1, T):
            prev, curr = actions[t - 1], actions[t]
            aligned = prev[1:] - curr[:-1]
            l2 = np.linalg.norm(aligned, axis=1)
            if "overlap_l2_mean" in cols:
                cols["overlap_l2_mean"][t] = float(l2.mean())
            if "bid_lb" in cols:
                cols["bid_lb"][t] = float(sum((BID_RHO ** tau) * value
                                                for tau, value in enumerate(l2)))
            if exec_l2 is not None:
                exec_l2[t] = float(np.linalg.norm(prev[0] - curr[0]))
            if need_extra:
                extra = compute_chunk_pair_extras(prev, curr, calibration)
                for name in EXTRA_METRICS:
                    if name in cols:
                        cols[name][t] = float(getattr(extra, name))

    if need_cumulative and exec_l2 is not None:
        cumulative = cumulative_features(exec_l2)
        for name, key in (("causal_z_exec_l2", "causal_z"),
                          ("cusum_exec_l2", "cusum"),
                          ("ema_dev_exec_l2", "ema_dev")):
            if name in cols:
                cols[name] = cumulative[key]

    if "vlm_l2_top" in cols:
        unavailable.add("vlm_l2_top")

    selected_memory = [name for name in metrics if name in MEMORY_COLUMNS]
    if selected_memory:
        memory_path: Optional[Path] = trace_dir / "memory.npz"
        if not memory_path.exists() or meta.get("memory_in_is_shifted_out") is False:
            unavailable.update(selected_memory)
            memory_path = None
        if memory_path is not None:
            with np.load(memory_path) as memory_data:
                if "memory_out" not in memory_data.files:
                    raise ValueError(f"{memory_path} has no memory_out array")
                memory_out = memory_data["memory_out"]
            if memory_out.dtype == np.int16:
                memory_out = (memory_out.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            else:
                memory_out = memory_out.astype(np.float32)
            if memory_out.ndim != 3 or memory_out.shape[1] < 1 or memory_out.shape[2] < 1:
                raise ValueError(
                    f"expected memory_out of shape (T, tokens, dim), got {memory_out.shape}"
                )
            if len(memory_out) != T:
                raise ValueError(f"memory length {len(memory_out)} != action length {T}")
            for t in range(1, T):
                mm = compute_memory_token_metrics(memory_out[t - 1], memory_out[t])
                for name in selected_memory:
                    cols[name][t] = float(getattr(mm, name))

    names = _phase_names(meta)
    phases = [names.get(int(p)) for p in phase_idx] if phase_idx is not None else [None] * T
    return Episode(ref.task, ref.episode, np.arange(T), phases, cols, unavailable)


def episode_from_csv(ref: EpisodeRef, metrics: list[str]) -> Episode:
    """Read one epXXX_l2.csv written by ChunkSurpriseTracker."""
    csv_path = ref.path
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != EPISODE_CSV_COLUMNS:
            raise ValueError(
                f"{csv_path} has incompatible metric schema; expected exactly "
                f"{EPISODE_CSV_COLUMNS}, got {reader.fieldnames}"
            )
        rows = list(reader)
    if not rows:
        raise ValueError(f"{csv_path} has no data rows")
    if any(None in row for row in rows):
        raise ValueError(f"{csv_path} contains a row with too many fields")

    def column(name: str) -> np.ndarray:
        out = np.full(len(rows), np.nan)
        for i, r in enumerate(rows):
            try:
                out[i] = float(r[name])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"{csv_path}: invalid {name!r} value on data row {i + 1}: {r.get(name)!r}"
                ) from exc
        return out

    step_values = column("step")
    if not np.isfinite(step_values).all() or not np.equal(step_values, np.floor(step_values)).all():
        raise ValueError(f"{csv_path}: step values must be finite integers")
    steps = step_values.astype(np.int64)
    phases = [(r.get("phase") or None) for r in rows]
    cols = {c: column(c) for c in metrics}
    optional = set(LIVE_ONLY_COLUMNS) | set(MEMORY_COLUMNS)
    unavailable = {
        name for name, values in cols.items()
        if name in optional and not np.isfinite(values).any()
    }
    return Episode(ref.task, ref.episode, steps, phases, cols, unavailable)


def episodes_from_run(run_dir: Path, metrics: list[str]) -> list:
    """Collect every epXXX_l2.csv under a run directory (or a single episode directory)."""
    run_dir = Path(run_dir)
    csvs = sorted(run_dir.glob("ep*_l2.csv")) or sorted(run_dir.glob("episode_*/ep*_l2.csv"))
    if not csvs:
        raise SystemExit(f"no ep*_l2.csv found under {run_dir}")
    try:
        refs = [EpisodeRef(run_dir.name, p.parent.name, p, "run") for p in csvs]
        return [episode_from_csv(ref, metrics) for ref in refs]
    except ValueError as exc:
        raise SystemExit(str(exc)) from None


# ------------------------------------------------------------------------------ live mode

def episodes_from_live(args) -> list:
    """Run an eval now, then read the chunk-surprise CSVs it produced.

    The rollout logic is not duplicated: this drives run_mikasa_robo_eval's own entry
    point. That entry point is wrapped in `@draccus.wrap()`, so it takes its configuration
    from sys.argv rather than from an argument — hence the argv swap. Anything after a
    bare ``--`` on our command line is forwarded to it untouched.
    """
    if not args.pretrained_checkpoint:
        raise SystemExit("--live needs --pretrained_checkpoint")

    # Heavy import (torch, the model stack): only on this path, so stored inputs stay
    # usable in a plain numpy environment.
    from experiments.robot.mikasa_robo import run_mikasa_robo_eval as rme

    stamp = __import__("datetime").datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
    output_dir = args.output_dir or str(REPO_ROOT / "chunk_surprise_cli" / stamp)

    argv = [
        "run_mikasa_robo_eval.py",
        f"--pretrained_checkpoint={args.pretrained_checkpoint}",
        f"--env_id={args.env_id}",
        f"--num_trials={args.num_trials}",
        "--log_chunk_surprise=true",
        f"--output_dir={output_dir}",
    ]
    if args.use_memory is not None:      # otherwise the checkpoint decides
        argv.append(f"--use_memory={'true' if args.use_memory else 'false'}")
    argv.extend(args.eval_args)

    print("running: " + " ".join(argv))
    saved, sys.argv = sys.argv, argv
    try:
        rme.main()
    finally:
        sys.argv = saved

    # With --output_dir set, the eval writes the surprise tree at a fixed place.
    root = Path(output_dir) / "chunk_surprise"
    if not root.exists():
        raise SystemExit(f"eval finished but no chunk_surprise output under {root}")
    print(f"\nreading metrics from {root}")
    episodes = episodes_from_run(root, args.metrics_selected)
    for ep in episodes:
        ep.task = args.env_id
    return episodes


# --------------------------------------------------------------------------------- output

def _format_value(value: float) -> str:
    return f"{value:.8f}" if np.isfinite(value) else "nan"


def print_episode_table(ep: Episode, metrics: list[str]) -> None:
    print(f"\n=== {ep.task}/{ep.name} ({len(ep)} steps) ===")
    widths = {name: max(12, len(name)) for name in metrics}
    header = f"{'step':>5}  {'phase':<8}" + "".join(
        f"  {name:>{widths[name]}}" for name in metrics
    )
    print(header)
    for i, step in enumerate(ep.steps):
        row = f"{int(step):>5}  {(ep.phases[i] or ''):<8}" + "".join(
            f"  {_format_value(float(ep.columns[name][i])):>{widths[name]}}" for name in metrics
        )
        print(row)


def print_stats(stats: RunStats, metrics: list[str], output: Optional[Path] = None) -> None:
    print(
        f"\nprocessed: tasks={len(stats.tasks)} episodes={stats.episodes} steps={stats.steps}"
    )
    print(f"{'metric':<22} {'finite':>10} {'nan':>10} {'unavailable ep':>16}")
    for name in metrics:
        print(f"{name:<22} {stats.finite[name]:>10} {stats.nan[name]:>10} "
              f"{stats.unavailable_episodes[name]:>16}")
    if output is not None:
        print(f"wrote {output}")


def _write_episode_rows(writer, ep: Episode, metrics: list[str]) -> None:
    for i, step in enumerate(ep.steps):
        writer.writerow([
            ep.task,
            ep.name,
            int(step),
            ep.phases[i] or "",
            *[_format_value(float(ep.columns[name][i])) for name in metrics],
        ])


def list_metrics() -> None:
    print("available metrics (--metrics NAME [NAME ...]):\n")
    for name in METRIC_COLUMNS:
        if name in LIVE_ONLY_COLUMNS:
            note = "live / canonical run only (needs projected vision patches)"
        elif name in CUMULATIVE_COLUMNS:
            note = f"causal cumulative operator on the {CUMULATIVE_BASE_SIGNAL} series"
        elif name in MEMORY_COLUMNS:
            note = "mean token-wise change of consecutive effective memory states"
        elif name.startswith("a1") or name.startswith("a7"):
            note = "direction / physical (controller-space) overlap distance"
        else:
            note = "overlap L2 / BID family"
        print(f"  {name:<20} {note}")


def load_episode(ref: EpisodeRef, metrics: list[str],
                 calibration: Optional[ChunkMetricCalibration]) -> Episode:
    if ref.source == "trace":
        return episode_from_trace(ref, metrics, calibration=calibration)
    return episode_from_csv(ref, metrics)


def process_refs(refs: list[EpisodeRef], metrics: list[str], *,
                 output: Optional[Path], calibration: Optional[ChunkMetricCalibration]) -> RunStats:
    if len(refs) > 1 and output is None:
        raise ValueError("--output is required when --input selects more than one episode")
    stats = RunStats.for_metrics(metrics)
    if output is None:
        ep = load_episode(refs[0], metrics, calibration)
        stats.add(ep, metrics)
        print_episode_table(ep, metrics)
        print_stats(stats, metrics)
        return stats

    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output.with_name(output.name + ".tmp")
    try:
        with temp_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task", "episode", "step", "phase", *metrics])
            for index, ref in enumerate(refs, 1):
                print(f"[{index}/{len(refs)}] {ref.task}/{ref.episode}", file=sys.stderr)
                ep = load_episode(ref, metrics, calibration)
                _write_episode_rows(writer, ep, metrics)
                stats.add(ep, metrics)
        os.replace(temp_path, output)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    print_stats(stats, metrics, output)
    return stats


def process_loaded_episodes(episodes: list[Episode], metrics: list[str],
                            output: Optional[Path]) -> RunStats:
    if len(episodes) > 1 and output is None:
        raise ValueError("--output is required when live selects more than one episode")
    stats = RunStats.for_metrics(metrics)
    if output is None:
        stats.add(episodes[0], metrics)
        print_episode_table(episodes[0], metrics)
        print_stats(stats, metrics)
        return stats
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output.with_name(output.name + ".tmp")
    try:
        with temp_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["task", "episode", "step", "phase", *metrics])
            for ep in episodes:
                _write_episode_rows(writer, ep, metrics)
                stats.add(ep, metrics)
        os.replace(temp_path, output)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    print_stats(stats, metrics, output)
    return stats


# ------------------------------------------------------------------------------- selftest

def selftest() -> int:
    """Self-contained check: no data files, no GPU, no network."""
    failures = []

    def check(name, got, want, tol=1e-9):
        ok = (np.isnan(got) and np.isnan(want)) or abs(got - want) <= tol
        print(f"  {name:<22} got={got!r:<24} want={want!r:<24} {'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(name)

    print("1. identical chunks -> zero disagreement")
    chunk = np.tile(np.array([0.5, -0.4, 0.3, 0.2, -0.1, 0.05, 0.8]), (8, 1))
    m = compute_chunk_pair_extras(chunk, chunk)
    check("a7_cos_trans", m.a7_cos_trans, 0.0)
    check("a14_trans", m.a14_trans, 0.0)
    # arccos is vertical at 1: a rounding error of 1e-16 in the trace becomes ~1e-8 rad,
    # i.e. ~1e-5 in units of sigma_R. That floor is inherent to the geodesic formula.
    check("a15_rot", m.a15_rot, 0.0, tol=1e-4)
    check("a16_grip", m.a16_grip, 0.0)

    print("\n2. pure translation offset -> a14 in units of sigma_p, nothing else moves")
    cal = ChunkMetricCalibration()
    prev = np.zeros((8, 7))
    prev[:, 0] = 0.5
    curr = np.zeros((8, 7))
    curr[:, 0] = 0.4
    m = compute_chunk_pair_extras(prev, curr)
    # |0.5 - 0.4| * POS_SCALE = 0.01 m, divided by sigma_p.
    check("a14_trans", m.a14_trans, 0.01 / cal.sigma_p, tol=1e-9)
    check("a15_rot", m.a15_rot, 0.0)
    check("a16_grip", m.a16_grip, 0.0)
    # The EPS in the cosine denominator puts a ~1e-11 floor on a7 for aligned commands.
    check("a7_cos_trans", m.a7_cos_trans, 0.0, tol=1e-9)

    print("\n3. opposite translation directions -> a7 == 2")
    prev = np.zeros((8, 7)); prev[:, 0] = 0.5
    curr = np.zeros((8, 7)); curr[:, 0] = -0.5
    check("a7_cos_trans", compute_chunk_pair_extras(prev, curr).a7_cos_trans, 2.0, tol=1e-9)

    print("\n4. one command inside the dead zone -> a7 undefined (NaN), not 0")
    prev = np.zeros((8, 7)); prev[:, 0] = 0.5
    curr = np.zeros((8, 7)); curr[:, 0] = 0.001
    check("a7_cos_trans", compute_chunk_pair_extras(prev, curr).a7_cos_trans, float("nan"))

    print("\n5. gripper offset -> a16 == |delta| / s_grip")
    prev = np.zeros((8, 7)); prev[:, 6] = 1.0
    curr = np.zeros((8, 7)); curr[:, 6] = -1.0
    check("a16_grip", compute_chunk_pair_extras(prev, curr).a16_grip, 2.0 / cal.s_grip)

    print("\n6. rotation offset -> a15 matches the controller's own geodesic")
    prev = np.zeros((8, 7)); prev[:, 3] = 0.5
    curr = np.zeros((8, 7)); curr[:, 3] = 0.3
    # Rotation about a single axis: the geodesic is just the angle difference.
    want = abs((0.5 - 0.3) * 0.1) / cal.sigma_R
    check("a15_rot", compute_chunk_pair_extras(prev, curr).a15_rot, want, tol=1e-9)

    print("\n7. cumulative operators on a step-shifted series")
    s = np.array([0.1] * 6 + [1.0] * 6)
    cum = cumulative_features(s)
    check("causal_z[0]", float(cum["causal_z"][0]), 0.0)
    # One past sample gives a zero std; that warm-up step is NaN, not delta/eps ~ 1e7.
    check("causal_z[1] warm-up", float(cum["causal_z"][1]), float("nan"))
    check("causal_z[6] > 3", float(cum["causal_z"][6] > 3.0), 1.0)
    check("causal_z finite from t=2",
          float(bool(np.isfinite(cum["causal_z"][2:]).all())), 1.0)
    # min_history=1 restores the plain formulation, divide-by-zero and all: with a
    # one-sample past the std is 0, so any change at t=1 is divided by eps.
    plain = cumulative_features(np.array([0.1, 0.2, 0.3, 0.4]), min_history=1)
    check("min_history=1 divides by eps", float(abs(plain["causal_z"][1]) > 1e6), 1.0)
    check("cusum[0]", float(cum["cusum"][0]), 0.0)
    check("cusum monotone after shift",
          float(bool(np.all(np.diff(cum["cusum"][6:]) > 0))), 1.0)
    check("ema_dev[0]", float(cum["ema_dev"][0]), 0.0)
    # Deterministic values of the plain formulation, computed by hand on this series.
    check("ema_dev[6]", float(cum["ema_dev"][6]), 0.9)
    check("ema_dev[7]", float(cum["ema_dev"][7]), 0.9 * 0.7)

    print("\n8. a leading NaN must not poison the accumulators")
    s = np.concatenate([[np.nan], np.array([0.1] * 6 + [1.0] * 6)])
    cum = cumulative_features(s)
    # causal_z also skips its one-sample warm-up at index 2; the other two start at index 1.
    for key, first_finite in (("causal_z", 3), ("cusum", 1), ("ema_dev", 1)):
        v = cum[key]
        ok = (not np.isfinite(v[0])) and bool(np.isfinite(v[first_finite:]).all())
        print(f"  {key:<22} v[0]=nan, finite from t={first_finite}: "
              f"{'OK' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{key} nan handling")

    print("\n9. overlap L2 and fixed-rho BID")
    prev = np.zeros((8, 7)); curr = np.zeros((8, 7))
    prev[1:, 0] = np.arange(1.0, 8.0)
    m = compute_chunk_overlap_metrics(prev, curr)
    check("overlap_l2_mean", m.overlap_l2_mean, 4.0)
    check("bid_lb rho=0.5", m.bid_lb,
          sum((BID_RHO ** tau) * (tau + 1) for tau in range(7)))
    check("BID_RHO fixed", BID_RHO, 0.5)

    print("\n10. top-view VLM mean-pool L2")
    p0 = np.zeros((4, 2)); p1 = np.zeros((4, 2)); p1[:2, 0] = 2.0
    check("vlm_l2_top", compute_vlm_patch_surprise(p0, p1, num_images=2).vlm_l2_top, 2.0)

    print("\n11. memory token metrics")
    mem0 = np.array([[1.0, 0.0], [0.0, 0.0]])
    mem1 = np.array([[-1.0, 0.0], [0.0, 0.0]])
    mm = compute_memory_token_metrics(mem0, mem1)
    check("memory_cos_dist", mm.memory_cos_dist, 1.0)
    check("memory_l2", mm.memory_l2, 1.0)
    check("zero memory cosine", compute_memory_token_metrics(np.zeros((2, 2)), np.zeros((2, 2))).memory_cos_dist, 0.0)

    print("\n12. public schema contains exactly 12 metrics")
    check("metric count", float(len(METRIC_COLUMNS)), 12.0)
    check("csv count", float(len(EPISODE_CSV_COLUMNS)), 16.0)

    print("\n13. metric selection and episode/task/root discovery")
    check("deduplicate metrics",
          float(resolve_metrics(["bid_lb", "memory_l2", "bid_lb"]) ==
                ["bid_lb", "memory_l2"]), 1.0)
    check("all canonical order", float(resolve_metrics(["all"]) == list(METRIC_COLUMNS)), 1.0)
    for label, raw in (("unknown rejected", ["not_a_metric"]),
                       ("all mix rejected", ["all", "bid_lb"])):
        try:
            resolve_metrics(raw)
            ok = False
        except ValueError:
            ok = True
        check(label, float(ok), 1.0)

    with tempfile.TemporaryDirectory(prefix="chunk-metrics-selftest-") as td:
        root = Path(td) / "traces"
        for task, episode, save_memory in (
            ("task_b", "ep002", True),
            ("task_a", "ep002", False),
            ("task_a", "ep001", True),
        ):
            ep_dir = root / task / episode
            ep_dir.mkdir(parents=True)
            actions = np.zeros((4, 8, 7), dtype=np.float32)
            actions[:, :, 0] = np.arange(4)[:, None] * 0.1
            np.savez_compressed(ep_dir / "steps.npz", actions=actions,
                                phase=np.zeros(4, dtype=np.int8))
            (ep_dir / "meta.json").write_text(json.dumps({
                "memory_in_is_shifted_out": True,
            }))
            if save_memory:
                memory = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3)
                np.savez(ep_dir / "memory.npz", memory_out=memory)

        source, level, refs = discover_input(root, "auto")
        check("root source", float(source == "trace"), 1.0)
        check("root level", float(level == "root"), 1.0)
        check("root episode count", float(len(refs)), 3.0)
        check("stable order", float([(r.task, r.episode) for r in refs] == [
            ("task_a", "ep001"), ("task_a", "ep002"), ("task_b", "ep002")
        ]), 1.0)
        check("task level auto", float(discover_input(root / "task_a", "auto")[1] == "task"), 1.0)
        check("episode level auto",
              float(discover_input(root / "task_a" / "ep001", "auto")[1] == "episode"), 1.0)
        check("explicit trace source", float(discover_input(root, "trace")[0] == "trace"), 1.0)
        try:
            process_refs(refs, ["bid_lb"], output=None, calibration=None)
            output_required = False
        except ValueError:
            output_required = True
        check("multi output required", float(output_required), 1.0)
        missing_ref = next(r for r in refs if r.episode == "ep002" and r.task == "task_a")
        missing_ep = episode_from_trace(missing_ref, ["memory_l2"])
        check("missing memory marked", float("memory_l2" in missing_ep.unavailable), 1.0)

        selected = ["memory_l2", "bid_lb", "vlm_l2_top"]
        wide_path = Path(td) / "wide.csv"
        stats = process_refs(refs, selected, output=wide_path, calibration=None)
        with wide_path.open(newline="") as f:
            wide_reader = csv.DictReader(f)
            wide_header = wide_reader.fieldnames
            wide_rows = list(wide_reader)
        check("exact wide header", float(wide_header == [
            "task", "episode", "step", "phase", *selected
        ]), 1.0)
        ordered_pairs = list(dict.fromkeys((row["task"], row["episode"]) for row in wide_rows))
        check("wide stable order", float(ordered_pairs == [
            ("task_a", "ep001"), ("task_a", "ep002"), ("task_b", "ep002")
        ]), 1.0)
        check("memory unavailable report",
              float(stats.unavailable_episodes["memory_l2"]), 1.0)
        check("VLM unavailable report",
              float(stats.unavailable_episodes["vlm_l2_top"]), 3.0)

        bad_dir = Path(td) / "bad_episode"
        bad_dir.mkdir()
        np.savez(bad_dir / "steps.npz", actions=np.zeros((2, 8, 6)))
        try:
            episode_from_trace(EpisodeRef("task", "bad", bad_dir, "trace"), ["bid_lb"])
            bad_shape_rejected = False
        except ValueError:
            bad_shape_rejected = True
        check("bad action shape rejected", float(bad_shape_rejected), 1.0)

        run_root = Path(td) / "runs"
        csv_path = run_root / "task_c" / "episode_001" / "ep001_l2.csv"
        csv_path.parent.mkdir(parents=True)
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(EPISODE_CSV_COLUMNS)
            writer.writerow([0, "cue", 0, 0, *(["nan"] * len(METRIC_COLUMNS))])
        run_source, run_level, run_refs = discover_input(run_root, "auto")
        check("run source", float(run_source == "run"), 1.0)
        check("run root", float(run_level == "root" and len(run_refs) == 1), 1.0)
        check("run task auto",
              float(discover_input(run_root / "task_c", "auto")[1] == "task"), 1.0)
        check("run episode auto",
              float(discover_input(csv_path.parent, "auto")[1] == "episode"), 1.0)
        check("explicit run source", float(discover_input(run_root, "run")[0] == "run"), 1.0)
        check("selected run columns",
              float(list(episode_from_csv(run_refs[0], ["bid_lb"]).columns) == ["bid_lb"]), 1.0)

        old_path = Path(td) / "old.csv"
        old_path.write_text("step,phase\n0,cue\n")
        try:
            episode_from_csv(EpisodeRef("task", "ep", old_path, "run"), ["bid_lb"])
            old_rejected = False
        except ValueError:
            old_rejected = True
        check("old schema rejected", float(old_rejected), 1.0)

    print("\nSELFTEST: " + ("PASS" if not failures else f"FAIL ({', '.join(failures)})"))
    return 0 if not failures else 1


# ----------------------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_argument_group("data source")
    src.add_argument("--input", type=Path,
                     help="episode, task, or task-root directory")
    src.add_argument("--source", choices=("auto", "trace", "run"), default="auto",
                     help="input format (default: auto-detect)")
    src.add_argument("--live", action="store_true",
                     help="run the policy now and read its output (needs torch + GPU)")

    p.add_argument("--metrics", nargs="+",
                   help="one or more metric names, or 'all' alone")
    p.add_argument("--output", type=Path,
                   help="wide CSV output; required when more than one episode is selected")
    p.add_argument("--list", action="store_true", help="list available metric names")
    p.add_argument("--selftest", action="store_true",
                   help="run the built-in checks (no data, no GPU) and exit")
    p.add_argument("--calibration", type=Path,
                   help="JSON overriding the vendored calibration constants")

    live = p.add_argument_group(
        "--live options",
        "everything after a bare `--` is passed straight to run_mikasa_robo_eval.py",
    )
    live.add_argument("--pretrained_checkpoint", default=None)
    live.add_argument("--env_id", default="RememberColor5-VLA-v0")
    live.add_argument("--num_trials", type=int, default=1)
    live.add_argument("--use_memory", type=lambda s: str(s).lower() != "false",
                      default=None, help="default: let the checkpoint decide")
    live.add_argument("--output_dir", default=None)
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        cut = argv.index("--")
        argv, passthrough = argv[:cut], argv[cut + 1:]
    args = build_parser().parse_args(argv)
    args.eval_args = passthrough

    if args.selftest:
        return selftest()
    if args.list:
        list_metrics()
        return 0

    try:
        metrics = resolve_metrics(args.metrics)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    args.metrics_selected = metrics

    if bool(args.input) == bool(args.live):
        raise SystemExit("pick exactly one of --input or --live (or use --list / --selftest)")

    calibration = (ChunkMetricCalibration.load(args.calibration)
                   if args.calibration else None)

    if args.live:
        episodes = episodes_from_live(args)
        try:
            process_loaded_episodes(episodes, metrics, args.output)
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        return 0

    try:
        resolved_source, level, refs = discover_input(args.input, args.source)
        print(
            f"input: source={resolved_source} level={level} episodes={len(refs)} "
            f"metrics={','.join(metrics)}",
            file=sys.stderr,
        )
        process_refs(refs, metrics, output=args.output, calibration=calibration)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
