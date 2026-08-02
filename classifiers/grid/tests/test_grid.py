"""Grid spec, end-to-end cell runs on synthetic data, and the figures."""

from __future__ import annotations

import json

import numpy as np
import pytest

from classifiers.common.dataset import FEATURE_NAMES, ImportanceDatasetBundle
from classifiers.grid import collect as collect_module
from classifiers.grid.plots import plot_family, plot_summary_heatmaps, positive_spans
from classifiers.grid.run_cell import run
from classifiers.grid.spec import (
    BACKENDS,
    DATA,
    GROUPS,
    SEEDS,
    VECTORS,
    Cell,
    iter_cells,
    iter_families,
    parse_cell_id,
    parse_family_id,
)

TASKS = ("RememberColor5-VLA-v0", "TakeItBack-VLA-v0", "ShellGamePush-VLA-v0")


def _synthetic_dataset(tmp_path, *, episodes_per_task=9, length=8):
    """A small but learnable dataset: metrics spike on the labelled frames."""
    rng = np.random.default_rng(20260802)
    parts = {key: [] for key in ("f", "y", "t", "e", "s", "st", "sp")}
    for task in TASKS:
        for index in range(episodes_per_task):
            split = ("train",) * 5 + ("validation",) * 2 + ("test",) * 2
            labels = np.zeros(length, dtype=np.uint8)
            event = 3 + (index % 2)
            labels[event - 1 : event + 1] = 1
            features = rng.normal(scale=0.2, size=(length, len(FEATURE_NAMES)))
            features[labels == 1] += 2.5
            features = np.cumsum(features, axis=0)  # deltas carry the spike
            features[0] = np.nan
            parts["f"].append(features.astype(np.float32))
            parts["y"].append(labels)
            parts["t"].append(np.full(length, task))
            parts["e"].append(np.full(length, f"ep{index:03d}_seed{index}"))
            parts["s"].append(np.full(length, 4242 + index, dtype=np.int64))
            parts["st"].append(np.arange(length, dtype=np.int32))
            parts["sp"].append(np.full(length, split[index % len(split)]))
    bundle = ImportanceDatasetBundle(
        features=np.concatenate(parts["f"]),
        labels=np.concatenate(parts["y"]),
        tasks=np.concatenate(parts["t"]),
        episodes=np.concatenate(parts["e"]),
        seeds=np.concatenate(parts["s"]),
        steps=np.concatenate(parts["st"]),
        splits=np.concatenate(parts["sp"]),
    )
    return bundle.save(tmp_path / "base", {"synthetic": True})


def test_grid_shape_and_identifiers():
    families = list(iter_families())
    cells = list(iter_cells())
    assert len(families) == len(GROUPS) * len(DATA) * len(VECTORS) == 32
    assert len(cells) == len(families) * len(BACKENDS) == 128
    assert len({family.family_id for family in families}) == 32
    assert len({cell.cell_id for cell in cells}) == 128
    assert len(SEEDS) == 10 and len(set(SEEDS)) == 10
    for cell in cells:
        assert parse_cell_id(cell.cell_id) == cell
        assert parse_family_id(cell.family.family_id) == cell.family
    with pytest.raises(ValueError):
        parse_cell_id("action__all3__level")
    with pytest.raises(ValueError):
        parse_cell_id("action__all3__level__randomforest")


def test_sharding_balances_data_configs():
    families = list(iter_families())
    for shard in range(4):
        mine = families[shard::4]
        assert len(mine) == 8
        counts = {data: sum(1 for f in mine if f.data == data) for data in DATA}
        assert set(counts.values()) == {2}, counts


def test_positive_spans_merges_adjacent_ticks():
    steps = np.arange(10)
    labels = np.zeros(10, dtype=np.uint8)
    labels[[2, 3, 7]] = 1
    assert positive_spans(labels, steps) == [(2, 3), (7, 7)]
    assert positive_spans(np.zeros(10, dtype=np.uint8), steps) == []


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("vector", VECTORS)
def test_cell_runs_end_to_end(tmp_path, backend, vector):
    dataset = _synthetic_dataset(tmp_path)
    out_root = tmp_path / "grid"
    cell = Cell("cumulative", "all3", vector, backend)
    result = run(cell, SEEDS[0], dataset=dataset, out_root=out_root, device="cpu")

    assert result["num_features"] == 3
    expected = ("causal_z_exec_l2", "cusum_exec_l2", "ema_dev_exec_l2")
    if vector == "delta":
        expected = tuple(f"d_{name}" for name in expected)
    assert tuple(result["feature_names"]) == expected
    assert 0.0 <= result["threshold"] <= 1.0
    assert set(result["test_by_task"]) == set(TASKS)

    run_dir = out_root / "families" / cell.family.family_id / backend / f"seed{SEEDS[0]}"
    assert (run_dir / "model").is_dir(), "weights must sit inside the grid point's own folder"
    with np.load(run_dir / "test_probabilities.npz", allow_pickle=False) as stored:
        probability = stored["probabilities"]
        assert len(probability) == result["test"]["n"] or np.isnan(probability).any()
        finite = probability[np.isfinite(probability)]
        assert ((finite >= 0.0) & (finite <= 1.0)).all()

    # a finished run is reused rather than retrained
    again = run(cell, SEEDS[0], dataset=dataset, out_root=out_root, device="cpu")
    assert again == json.loads((run_dir / "result.json").read_text())


def test_family_plots_and_collect(tmp_path):
    dataset = _synthetic_dataset(tmp_path)
    out_root = tmp_path / "grid"
    family = next(f for f in iter_families() if f.group == "action" and f.data == "remembercolor5")
    seeds = SEEDS[:2]
    for cell in family.cells():
        for seed in seeds:
            run(cell, seed, dataset=dataset, out_root=out_root, device="cpu")

    drawn = plot_family(out_root, family, seeds=seeds)
    home = out_root / "families" / family.family_id
    assert drawn["episode_figures"] > 0
    assert drawn["cell_figures"] == len(BACKENDS)
    assert (home / "plots" / "metrics_by_backend.png").is_file()
    episode_figures = list((home / "plots" / "episodes").rglob("*.png"))
    assert len(episode_figures) == drawn["episode_figures"]
    assert all(path.stat().st_size > 0 for path in episode_figures)

    # Every cell keeps its weights, its own figure and its seed bookkeeping together.
    for backend in BACKENDS:
        cell_home = home / backend
        assert (cell_home / "plots" / "metrics_by_seed.png").is_file()
        summary = json.loads((cell_home / "cell_summary.json").read_text())
        assert summary["seeds"] == list(seeds)
        assert summary["num_seeds"] == len(seeds)
        assert set(summary["per_seed"]) == {str(seed) for seed in seeds}
        for seed in seeds:
            assert (cell_home / f"seed{seed}" / "model").is_dir()

    summary = collect_module.collect(out_root, draw_plots=False)
    assert summary["runs"] == len(BACKENDS) * len(seeds)
    assert summary["cells"] == len(BACKENDS)
    assert summary["null_pr_auc_runs"] == []
    assert (out_root / "grid_results.csv").is_file()
    assert (out_root / "grid_summary.md").read_text().startswith("# Grid sweep")

    # The enumerated table has a row for every cell of the grid, run or not.
    grid_table = (out_root / "grid_table.md").read_text()
    for label in ("MLP", "LSTM", "XGBoost", "CatBoost"):
        assert grid_table.count(f"| {label} |") == len(GROUPS) * len(DATA) * len(VECTORS) == 32
    # Cells that did run carry numbers; the rest are explicit dashes, never missing.
    assert grid_table.count("| 0 | — | — | — |") == len(list(iter_cells())) - len(BACKENDS)

    table = json.loads((out_root / "grid_aggregate.json").read_text())
    figures = plot_summary_heatmaps(out_root, table)
    assert len(figures) == 6
    assert all(path.is_file() and path.stat().st_size > 0 for path in figures)
