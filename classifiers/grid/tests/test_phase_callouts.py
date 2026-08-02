"""Phase-change callouts: geometry helpers and one end-to-end figure."""

from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from classifiers.grid.plot_phase_callouts import (
    AXES_RECT,
    CALLOUT_TOP,
    FIGURE_HEIGHT,
    FRAME_PIXELS,
    MIN_CALLOUT_ROW,
    POINTS_PER_INCH,
    _callout_geometry,
    _spread_slots,
    plot_episode,
    transition_ticks,
)
from classifiers.grid.spec import SEEDS, Cell
from classifiers.grid.tests.test_grid import TASKS, _synthetic_dataset
from classifiers.grid.run_cell import run


def test_spread_slots_keeps_order_and_stays_inside():
    slots = _spread_slots([0.02, 0.05, 0.9], 0.2)
    assert slots == sorted(slots)
    assert all(0.0 <= slot <= 1.0 for slot in slots)
    assert all(b - a >= 0.2 - 1e-9 for a, b in zip(slots, slots[1:]))
    # A single callout is left where its own tick is.
    assert _spread_slots([0.5], 0.2) == [0.5]


@pytest.mark.parametrize("count", [1, 2, 3, 6])
def test_callout_geometry_fits_inside_the_figure(count):
    zoom, row = _callout_geometry(10.5, count)
    assert zoom > 0
    assert row >= MIN_CALLOUT_ROW
    height = FRAME_PIXELS * zoom / POINTS_PER_INCH / FIGURE_HEIGHT
    top = AXES_RECT[1] + AXES_RECT[3] * row + height
    assert top <= CALLOUT_TOP + 1e-9, "frames must stay under the titles"
    width = FRAME_PIXELS * zoom / POINTS_PER_INCH
    assert width * count <= 10.5 * AXES_RECT[2] + 1e-9, "frames must not overflow sideways"


def test_geometry_shrinks_frames_when_there_are_many():
    assert _callout_geometry(10.5, 8)[0] < _callout_geometry(10.5, 2)[0]


def test_plot_episode_end_to_end(tmp_path):
    dataset = _synthetic_dataset(tmp_path)
    out_root = tmp_path / "grid"
    cell = Cell("all12", "all3", "level", "xgboost")
    run(cell, SEEDS[0], dataset=dataset, out_root=out_root, device="cpu")

    task = TASKS[0]
    with np.load(dataset, allow_pickle=False) as stored:
        rows = (stored["tasks"] == task) & (stored["splits"] == "test")
        episode = str(stored["episodes"][rows][0])

    # A stand-in trace: transition ticks plus one frame per tick.
    traces = tmp_path / "traces"
    directory = traces / task / episode
    (directory / "frames").mkdir(parents=True)
    (directory / "meta.json").write_text(json.dumps({"transition_ticks": [3, 4]}))
    for tick in range(8):
        Image.fromarray(
            np.full((FRAME_PIXELS, FRAME_PIXELS, 3), tick * 30 % 256, dtype=np.uint8)
        ).save(directory / "frames" / f"t{tick:04d}_base.png")

    assert transition_ticks(traces, task, episode) == [3, 4]
    path = plot_episode(
        out_root, cell, task, episode, traces_root=traces, seeds=(SEEDS[0],)
    )
    assert path.is_file() and path.stat().st_size > 0
    # The figure lands beside that cell's weights, not in a separate plots tree.
    cell_home = out_root / "families" / cell.family.family_id / cell.backend
    assert path.parents[3] == cell_home  # <cell>/plots/phase_callouts/<task>/<ep>.png
    assert (cell_home / f"seed{SEEDS[0]}" / "model").is_dir()

    with pytest.raises(FileNotFoundError):
        plot_episode(out_root, cell, task, episode, traces_root=tmp_path / "nope",
                     seeds=(SEEDS[0],))
