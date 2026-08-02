"""Per-episode P(importance) of one model with the phase change shown as a picture.

One PNG per episode: the seed-mean probability curve against tick, and at every
phase-change tick the simulation frame of that tick pinned above the axes with an
arrow down to the point on the curve. The phase changes come from the environment
itself (``meta.json: transition_ticks``), not from the model.

Nothing is retrained -- probabilities are read from the ``test_probabilities.npz``
the sweep already wrote.

    uv run --python 3.10 python -m classifiers.grid.plot_phase_callouts \\
      --cell-id all12__all3__level__xgboost \\
      --task TakeItBack-VLA-v0 --episode ep004_seed4242424246
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from PIL import Image  # noqa: E402

from classifiers.grid.plots import (  # noqa: E402
    BACKEND_COLORS,
    BACKEND_LABELS,
    GROUND_TRUTH_ALPHA,
    GROUND_TRUTH_COLOR,
    _stack_probabilities,
    _style,
    family_dir,
    positive_spans,
)
from classifiers.grid.spec import SEEDS, Cell, parse_cell_id  # noqa: E402

DEFAULT_TRACES = Path.home() / "projects/airi_summer_2026/muvla-lab/traces_auto"
DEFAULT_CELL = "all12__all3__level__xgboost"
CALLOUT_ZOOM = 1.1
AXES_RECT = (0.085, 0.09, 0.895, 0.44)  # the frames occupy the space above
FRAME_PIXELS = 128
POINTS_PER_INCH = 72.0  # OffsetImage sizes in points, not in figure dpi
FIGURE_HEIGHT = 6.6
CALLOUT_TOP = 0.875 # leave the strip above free for the two title lines
MIN_CALLOUT_ROW = 1.06  # keep an arrow's worth of gap above the axes


def episode_curve(
    out_root: Path,
    cell: Cell,
    task: str,
    episode: str,
    seeds: Sequence[int] = SEEDS,
) -> dict[str, Any]:
    """Seed-mean P(importance) of one cell on one episode, ordered by tick."""
    stacked = _stack_probabilities(out_root, cell.family, cell.backend, seeds)
    if stacked is None:
        raise FileNotFoundError(f"{cell.cell_id}: no test_probabilities.npz under {out_root}")
    rows = np.flatnonzero((stacked["tasks"] == task) & (stacked["episodes"] == episode))
    if not len(rows):
        raise KeyError(f"{cell.cell_id}: {task}/{episode} is not in its test split")
    rows = rows[np.argsort(stacked["steps"][rows], kind="stable")]
    return {
        "cell": cell,
        "steps": stacked["steps"][rows],
        "mean": stacked["mean"][rows],
        "std": stacked["std"][rows],
        "labels": stacked["labels"][rows],
        "threshold": stacked["threshold"],
        "num_seeds": stacked["num_seeds"],
    }


def transition_ticks(traces_root: Path, task: str, episode: str) -> list[int]:
    """Phase-change ticks as recorded by the environment probes."""
    meta_path = traces_root / task / episode / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"missing {meta_path}")
    meta = json.loads(meta_path.read_text())
    return [int(tick) for tick in meta.get("transition_ticks", [])]


def load_frame(traces_root: Path, task: str, episode: str, tick: int, camera: str) -> np.ndarray:
    path = traces_root / task / episode / "frames" / f"t{int(tick):04d}_{camera}.png"
    if not path.is_file():
        raise FileNotFoundError(f"missing trace frame {path}")
    return np.asarray(Image.open(path).convert("RGB"))


def _callout_geometry(figure_width: float, count: int) -> tuple[float, float]:
    """Frame zoom and the axes-fraction row they sit on, both kept inside the figure.

    Width limit: the frames must not touch each other. Height limit: the top of a
    frame must stay under the titles, and its bottom must stay clear of the axes.
    """
    if count <= 0:
        return CALLOUT_ZOOM, MIN_CALLOUT_ROW
    inches_per_pixel = 1.0 / POINTS_PER_INCH
    by_width = figure_width * AXES_RECT[2] / count * 0.82 / (FRAME_PIXELS * inches_per_pixel)
    tallest = (CALLOUT_TOP - (AXES_RECT[1] + AXES_RECT[3] * MIN_CALLOUT_ROW)) * FIGURE_HEIGHT
    by_height = tallest / (FRAME_PIXELS * inches_per_pixel)
    zoom = min(CALLOUT_ZOOM, by_width, by_height)
    height_fraction = FRAME_PIXELS * zoom * inches_per_pixel / FIGURE_HEIGHT
    row = (CALLOUT_TOP - height_fraction - AXES_RECT[1]) / AXES_RECT[3]
    return zoom, max(row, MIN_CALLOUT_ROW)


def _spread_slots(positions: Sequence[float], min_gap: float) -> list[float]:
    """Nudge callouts apart while keeping each as close to its own tick as possible.

    A left-to-right pass opens the gaps, a right-to-left pass pushes the overflow
    back inside the axes; without the second pass the last frame can hang off the
    right edge of an episode whose events are all late.
    """
    count = len(positions)
    half = min_gap / 2.0
    if count == 0:
        return []
    span = 1.0 - min_gap
    if (count - 1) * min_gap > span:
        # Too wide to honour the gaps at all: fall back to an even spread.
        step = span / max(count - 1, 1)
        return [half + index * step for index in range(count)]

    slots = list(positions)
    slots[0] = max(slots[0], half)
    for index in range(1, count):
        slots[index] = max(slots[index], slots[index - 1] + min_gap)
    overflow = slots[-1] - (1.0 - half)
    if overflow > 0:
        # The block ran off the right edge; shift it left as a whole, which is safe
        # because the feasibility check above guarantees it fits.
        slots = [slot - overflow for slot in slots]
    return slots


def plot_episode(
    out_root: Path,
    cell: Cell,
    task: str,
    episode: str,
    *,
    traces_root: Path = DEFAULT_TRACES,
    destination: Optional[Path] = None,
    camera: str = "base",
    seeds: Sequence[int] = SEEDS,
    show_threshold: bool = True,
) -> Path:
    _style()
    curve = episode_curve(out_root, cell, task, episode, seeds)
    ticks = curve["steps"]
    mean, spread = curve["mean"], curve["std"]
    ticks_of_interest = [t for t in transition_ticks(traces_root, task, episode) if t in set(ticks.tolist())]
    color = BACKEND_COLORS[cell.backend]

    width = max(7.0, 0.30 * len(ticks) + 3.0)
    figure = plt.figure(figsize=(width, FIGURE_HEIGHT))
    # The pinned frames live above the axes, so the axes itself gets only the lower part.
    axes = figure.add_axes(AXES_RECT)
    zoom, callout_row = _callout_geometry(width, len(ticks_of_interest))

    for start, end in positive_spans(curve["labels"], ticks):
        axes.axvspan(
            start - 0.5, end + 0.5,
            color=GROUND_TRUTH_COLOR, alpha=GROUND_TRUTH_ALPHA, linewidth=0, zorder=0,
            label="_ground truth",
        )
    axes.fill_between(ticks, mean - spread, mean + spread, color=color, alpha=0.16, linewidth=0)
    axes.plot(ticks, mean, color=color, linewidth=2.0, marker="o", markersize=3.4,
              label=f"{BACKEND_LABELS[cell.backend]} · mean of {curve['num_seeds']} seeds")
    if show_threshold:
        axes.axhline(curve["threshold"], color=color, linestyle=":", linewidth=1.1, alpha=0.8,
                     label=f"threshold {curve['threshold']:.2f} (chosen on validation)")

    axes.set_xlim(ticks[0] - 0.6, ticks[-1] + 0.6)
    axes.set_ylim(-0.03, 1.03)
    axes.set_xlabel("tick")
    axes.set_ylabel("P(importance)")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))

    # One pinned frame per phase change, each above its own tick so arrows stay short.
    low, high = axes.get_xlim()
    frame_width = FRAME_PIXELS * zoom / POINTS_PER_INCH / (width * AXES_RECT[2])
    frame_height_axes = FRAME_PIXELS * zoom / POINTS_PER_INCH / FIGURE_HEIGHT / AXES_RECT[3]
    slots = _spread_slots(
        [(tick - low) / (high - low) for tick in ticks_of_interest],
        frame_width * 1.08,
    )
    for slot, tick in zip(slots, ticks_of_interest):
        index = int(np.flatnonzero(ticks == tick)[0])
        value = mean[index]
        target = (float(tick), float(value) if np.isfinite(value) else 0.0)
        image = OffsetImage(load_frame(traces_root, task, episode, tick, camera), zoom=zoom)
        label = f"tick {tick}: phase change"
        if not np.isfinite(value):
            label += "\n(P undefined here)"
        box = AnnotationBbox(
            image,
            target,
            xycoords="data",
            xybox=(slot, callout_row),
            boxcoords=("axes fraction", "axes fraction"),
            box_alignment=(0.5, 0.0),
            pad=0.3,
            bboxprops=dict(edgecolor=color, linewidth=1.4, boxstyle="round,pad=0.25"),
            arrowprops=dict(
                arrowstyle="-|>", color=color, linewidth=1.8,
                connectionstyle="arc3,rad=0.14", shrinkA=2, shrinkB=6,
                mutation_scale=16,
            ),
            annotation_clip=False,
            zorder=6,
        )
        axes.add_artist(box)
        # Above the frame, not below it: the space below is where the arrow runs.
        axes.annotate(
            label,
            xy=(slot, callout_row + frame_height_axes), xycoords="axes fraction",
            xytext=(0, 4), textcoords="offset points",
            ha="center", va="bottom", fontsize=8, color=color, annotation_clip=False,
        )
        axes.axvline(tick, color=color, linestyle="--", linewidth=0.9, alpha=0.45, zorder=1)

    axes.legend(loc="upper right", fontsize=8, framealpha=0.9)
    # figure.text, not suptitle: suptitle reserves no space and lands inside the frames.
    figure.text(
        0.5, 0.965,
        f"{task} / {episode}   ·   {cell.cell_id}",
        ha="center", va="bottom", fontsize=11,
    )
    figure.text(
        0.5, 0.945,
        f"frames: {camera} camera at each phase change (meta.json: transition_ticks)",
        ha="center", va="bottom", fontsize=8, color="#555555",
    )

    destination = destination or (
        family_dir(out_root, cell.family) / cell.backend / "plots" / "phase_callouts" / task
    )
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{episode}.png"
    figure.savefig(path, facecolor="white")
    plt.close(figure)

    values = " ".join(
        f"t{int(t)}={v:.3f}" if np.isfinite(v) else f"t{int(t)}=nan" for t, v in zip(ticks, mean)
    )
    print(f"{path}  transitions={ticks_of_interest}  thr={curve['threshold']:.3f}")
    print(f"  {values}")
    return path


def episodes_of(out_root: Path, cell: Cell, task: str, seeds: Sequence[int] = SEEDS) -> list[str]:
    """Test episodes of a cell for one task, in tick-stable order."""
    stacked = _stack_probabilities(out_root, cell.family, cell.backend, seeds)
    if stacked is None:
        raise FileNotFoundError(f"{cell.cell_id}: no test_probabilities.npz under {out_root}")
    rows = np.flatnonzero(stacked["tasks"] == task)
    return sorted(set(stacked["episodes"][rows].tolist()))


def plot_task(
    out_root: Path,
    cell: Cell,
    task: str,
    *,
    traces_root: Path = DEFAULT_TRACES,
    **kwargs: Any,
) -> list[Path]:
    """Every test episode of one task; episodes without frames on disk are skipped."""
    written, skipped = [], []
    for episode in episodes_of(out_root, cell, task):
        try:
            written.append(plot_episode(out_root, cell, task, episode,
                                        traces_root=traces_root, **kwargs))
        except FileNotFoundError as exc:
            skipped.append(f"{episode}: {exc}")
    if skipped:
        print(f"skipped {len(skipped)} episodes without trace frames:")
        for line in skipped:
            print(f"  {line}")
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("outputs/grid"))
    parser.add_argument("--cell-id", default=DEFAULT_CELL)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", nargs="+", required=True,
                        help="episode directory names, or 'all' for every test episode")
    parser.add_argument("--traces-root", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--camera", default="base", choices=("base", "wrist"))
    parser.add_argument("--no-threshold", action="store_true")
    args = parser.parse_args(argv)

    cell = parse_cell_id(args.cell_id)
    options = dict(
        destination=args.out,
        camera=args.camera,
        show_threshold=not args.no_threshold,
    )
    if args.episode == ["all"]:
        written = plot_task(
            args.out_root, cell, args.task, traces_root=args.traces_root, **options
        )
        print(f"{len(written)} figures")
        return 0
    for episode in args.episode:
        plot_episode(
            args.out_root, cell, args.task, episode,
            traces_root=args.traces_root, **options,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
