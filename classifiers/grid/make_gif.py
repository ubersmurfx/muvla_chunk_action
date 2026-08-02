"""Animated per-episode confidence: simulation frames on top, P(important) below.

One GIF frame per tick: the two trace cameras (base, wrist) of that tick above, and
the whole-episode P(important) curve of one or more grid cells below, with a cursor
on the current tick and the ground-truth spans shaded.

Nothing is retrained -- the curves come from the ``test_probabilities.npz`` written
by the sweep, averaged over seeds by the same helper the static episode plots use.

    uv run --python 3.10 python -m classifiers.grid.make_gif \
      --task TakeItBack-VLA-v0 --episode ep004_seed4242424246 \
      --cells all12__all3__level__lstm all12__all3__level__catboost \
              all12__all3__delta__xgboost
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional, Sequence

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from PIL import Image  # noqa: E402

from classifiers.grid.plots import (  # noqa: E402
    BACKEND_COLORS,
    BACKEND_LABELS,
    GROUND_TRUTH_ALPHA,
    GROUND_TRUTH_COLOR,
    _stack_probabilities,
    _style,
    positive_spans,
)
from classifiers.grid.spec import SEEDS, Cell  # noqa: E402

DEFAULT_TRACES = Path.home() / "projects/airi_summer_2026/muvla-lab/traces"
CAMERAS = ("base", "wrist")
UPSCALE = 3
FIGURE_WIDTH = 7.2


def _episode_curve(
    out_root: Path, cell: Cell, task: str, episode: str, seeds: Sequence[int]
) -> dict[str, Any]:
    """Seed-mean P(important) of one cell on one episode, ordered by tick."""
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


def _load_frames(traces_root: Path, task: str, episode: str, ticks: np.ndarray) -> np.ndarray:
    """``(T, H, W, 3)`` per camera, stacked side by side and upscaled."""
    directory = traces_root / task / episode / "frames"
    panels = []
    for tick in ticks:
        images = []
        for camera in CAMERAS:
            path = directory / f"t{int(tick):04d}_{camera}.png"
            if not path.is_file():
                raise FileNotFoundError(f"missing trace frame {path}")
            image = Image.open(path).convert("RGB")
            images.append(image.resize(
                (image.width * UPSCALE, image.height * UPSCALE), Image.NEAREST))
        panels.append([np.asarray(image) for image in images])
    return panels


def _draw(
    curves: list[dict[str, Any]],
    panels: list[list[np.ndarray]],
    ticks: np.ndarray,
    index: int,
    task: str,
    episode: str,
    show_threshold: bool,
) -> np.ndarray:
    """One rendered GIF frame for tick ``ticks[index]``."""
    labels = curves[0]["labels"]
    # Both cameras go into a single 2:1 image on one axes: two separate square axes
    # would each be letterboxed inside a wider cell and open a gap in the middle.
    figure = plt.figure(figsize=(FIGURE_WIDTH, FIGURE_WIDTH * 0.86))
    grid = figure.add_gridspec(
        2, 1,
        height_ratios=(1.0, 0.62),
        hspace=0.14,  # room for the legend, which sits just above the curve axes
        left=0.085, right=0.985, top=0.935, bottom=0.085,
    )

    axes = figure.add_subplot(grid[0])
    strip = np.hstack(panels[index])
    axes.imshow(strip, interpolation="nearest")
    axes.set_xticks([])
    axes.set_yticks([])
    axes.grid(False)
    width = panels[index][0].shape[1]
    for position, camera in enumerate(CAMERAS):
        axes.text(position * width + 6, 6, camera, fontsize=9, color="white",
                  ha="left", va="top",
                  bbox=dict(boxstyle="square,pad=0.25", facecolor="#00000088", linewidth=0))

    axes = figure.add_subplot(grid[1])
    for start, end in positive_spans(labels, ticks):
        axes.axvspan(start - 0.5, end + 0.5, color=GROUND_TRUTH_COLOR,
                     alpha=GROUND_TRUTH_ALPHA, linewidth=0, zorder=0,
                     label="_ground truth")
    for curve in curves:
        backend = curve["cell"].backend
        color = BACKEND_COLORS[backend]
        x, mean, spread = curve["steps"], curve["mean"], curve["std"]
        gap = int(np.sum(~np.isfinite(mean)))
        name = f"{BACKEND_LABELS[backend]} ({curve['cell'].vector})"
        if gap:
            name += f", {gap} ticks undefined"
        axes.fill_between(x, mean - spread, mean + spread, color=color, alpha=0.15, linewidth=0)
        axes.plot(x, mean, color=color, linewidth=1.8,
                  label=f"{name} · thr {curve['threshold']:.2f}")
        if show_threshold:
            # Each cell picked its own threshold on validation -- one shared line would lie.
            axes.axhline(curve["threshold"], color=color, linestyle=":", linewidth=1.0, alpha=0.7)
        value = mean[index]
        if np.isfinite(value):
            axes.plot([x[index]], [value], marker="o", markersize=7, color=color,
                      markeredgecolor="white", markeredgewidth=1.0, zorder=5)
    axes.axvline(ticks[index], color="#222222", linewidth=1.2, alpha=0.7, zorder=4)

    axes.set_xlim(ticks[0] - 0.5, ticks[-1] + 0.5)
    axes.set_ylim(-0.03, 1.03)
    axes.set_xlabel("tick", labelpad=2)
    axes.set_ylabel("P(importance)")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    # Above the axes, not inside it: on episodes whose event is early the curves run
    # right through the upper-left corner, and a per-frame "best" placement would jitter.
    axes.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(curves),
                fontsize=7, framealpha=0.0, borderpad=0.2, columnspacing=1.2,
                handlelength=1.4, handletextpad=0.5)

    figure.suptitle(
        f"{task} / {episode}   ·   tick {int(ticks[index])}/{int(ticks[-1])}"
        f"   ·   mean over {curves[0]['num_seeds']} seeds",
        fontsize=10,
        y=0.985,
    )
    figure.canvas.draw()
    rendered = np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()
    plt.close(figure)
    return rendered


def make_gif(
    out_root: Path,
    task: str,
    episode: str,
    cell_ids: Sequence[str],
    *,
    traces_root: Path = DEFAULT_TRACES,
    destination: Optional[Path] = None,
    fps: float = 2.0,
    hold: float = 4.0,
    seeds: Sequence[int] = SEEDS,
    show_threshold: bool = True,
) -> Path:
    curves = [
        _episode_curve(out_root, Cell(*cell_id.split("__")), task, episode, seeds)
        for cell_id in cell_ids
    ]
    ticks = curves[0]["steps"]
    for curve in curves[1:]:
        if not np.array_equal(curve["steps"], ticks):
            raise ValueError(f"{curve['cell'].cell_id}: tick order differs from {cell_ids[0]}")

    panels = _load_frames(traces_root, task, episode, ticks)
    assert len(panels) == len(ticks), "one camera pair per tick"

    frames = [
        _draw(curves, panels, ticks, index, task, episode, show_threshold)
        for index in range(len(ticks))
    ]
    assert len(frames) == len(ticks) == len(curves[0]["mean"])

    destination = destination or (out_root / "gifs")
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{task}__{episode}.gif"
    durations = [1.0 / fps] * len(frames)
    durations[-1] = hold / fps
    imageio.mimsave(path, frames, duration=durations, loop=0)

    print(f"{path}  ({len(frames)} ticks, {path.stat().st_size / 1e6:.2f} MB)")
    for curve in curves:
        values = " ".join(
            f"t{int(t)}={v:.3f}" if np.isfinite(v) else f"t{int(t)}=nan"
            for t, v in zip(curve["steps"], curve["mean"])
        )
        print(f"  {curve['cell'].cell_id}: thr={curve['threshold']:.3f}  {values}")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-root", type=Path, default=Path("outputs/grid"))
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--cells", nargs="+", required=True,
                        help="cell ids, e.g. all12__all3__level__lstm")
    parser.add_argument("--traces-root", type=Path, default=DEFAULT_TRACES)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--hold", type=float, default=4.0,
                        help="how many normal frame durations to hold the last tick")
    parser.add_argument("--no-threshold", action="store_true")
    args = parser.parse_args(argv)

    make_gif(
        args.out_root,
        args.task,
        args.episode,
        args.cells,
        traces_root=args.traces_root,
        destination=args.out,
        fps=args.fps,
        hold=args.hold,
        show_threshold=not args.no_threshold,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
