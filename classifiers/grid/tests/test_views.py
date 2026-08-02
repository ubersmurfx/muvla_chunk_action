"""Views: column selection, per-episode differencing, task filtering."""

from __future__ import annotations

import numpy as np
import pytest

from classifiers.common.dataset import FEATURE_NAMES, ImportanceDatasetBundle, check_feature_names
from classifiers.common.views import METRIC_GROUPS, build_view, episode_deltas, group_columns


def make_bundle(tasks=("A", "B"), episodes_per_task=3, length=5) -> ImportanceDatasetBundle:
    rng = np.random.default_rng(0)
    parts = {key: [] for key in ("f", "y", "t", "e", "s", "st", "sp")}
    for task in tasks:
        for index in range(episodes_per_task):
            split = ("train", "validation", "test")[index % 3]
            parts["f"].append(rng.normal(size=(length, len(FEATURE_NAMES))).astype(np.float32))
            labels = np.zeros(length, dtype=np.uint8)
            labels[length // 2] = 1
            parts["y"].append(labels)
            parts["t"].append(np.full(length, task))
            parts["e"].append(np.full(length, f"ep{index:03d}"))
            parts["s"].append(np.full(length, 100 + index, dtype=np.int64))
            parts["st"].append(np.arange(length, dtype=np.int32))
            parts["sp"].append(np.full(length, split))
    bundle = ImportanceDatasetBundle(
        features=np.concatenate(parts["f"]),
        labels=np.concatenate(parts["y"]),
        tasks=np.concatenate(parts["t"]),
        episodes=np.concatenate(parts["e"]),
        seeds=np.concatenate(parts["s"]),
        steps=np.concatenate(parts["st"]),
        splits=np.concatenate(parts["sp"]),
    )
    bundle.validate()
    return bundle


def test_groups_partition_the_canonical_twelve():
    union = set()
    for name, columns in METRIC_GROUPS.items():
        if name == "all12":
            continue
        assert not union & set(columns), f"{name} overlaps an earlier group"
        union |= set(columns)
    assert union == set(FEATURE_NAMES)
    assert METRIC_GROUPS["all12"] == FEATURE_NAMES


def test_group_columns_keep_canonical_order():
    for group in METRIC_GROUPS:
        columns = group_columns(group)
        order = [FEATURE_NAMES.index(name) for name in columns]
        assert order == sorted(order)
        check_feature_names(columns)


def test_level_view_selects_columns_without_touching_values():
    bundle = make_bundle()
    view = build_view(bundle, group="cumulative", vector="level", tasks=("A",))
    assert view.feature_names == group_columns("cumulative")
    expected_rows = bundle.tasks == "A"
    indices = [FEATURE_NAMES.index(name) for name in view.feature_names]
    np.testing.assert_array_equal(view.features, bundle.features[expected_rows][:, indices])
    np.testing.assert_array_equal(view.labels, bundle.labels[expected_rows])
    assert set(view.tasks.tolist()) == {"A"}


def test_delta_view_differences_within_episode_only():
    bundle = make_bundle()
    view = build_view(bundle, group="all12", vector="delta", tasks=("A", "B"))
    assert view.feature_names == tuple(f"d_{name}" for name in FEATURE_NAMES)

    first_frames = view.steps == 0
    assert np.isnan(view.features[first_frames]).all(), "episode openers must be NaN"
    assert np.isfinite(view.features[~first_frames]).all()

    level = build_view(bundle, group="all12", vector="level", tasks=("A", "B"))
    keys = np.char.add(view.tasks.astype(str), view.episodes.astype(str))
    for key in np.unique(keys):
        rows = np.flatnonzero(keys == key)
        rows = rows[np.argsort(view.steps[rows])]
        expected = level.features[rows][1:] - level.features[rows][:-1]
        np.testing.assert_allclose(view.features[rows][1:], expected, rtol=1e-6)


def test_episode_deltas_respect_shuffled_row_order():
    values = np.arange(12, dtype=np.float32).reshape(6, 2)
    tasks = np.array(["A"] * 6)
    episodes = np.array(["e0"] * 3 + ["e1"] * 3)
    steps = np.array([2, 0, 1, 1, 2, 0], dtype=np.int32)
    out = episode_deltas(values, tasks, episodes, steps)
    # e0 rows are laid out as steps 2,0,1 -> the step-0 row (index 1) must be NaN
    assert np.isnan(out[1]).all() and np.isnan(out[5]).all()
    np.testing.assert_allclose(out[2], values[2] - values[1])
    np.testing.assert_allclose(out[0], values[0] - values[2])


def test_view_preserves_splits_and_rejects_unknown_inputs():
    bundle = make_bundle()
    view = build_view(bundle, group="action", vector="level", tasks=("A", "B"))
    view.validate()  # raises if any episode leaks across splits
    assert set(np.unique(view.splits)) == {"train", "validation", "test"}
    with pytest.raises(ValueError):
        build_view(bundle, group="nope", vector="level", tasks=("A",))
    with pytest.raises(ValueError):
        build_view(bundle, group="action", vector="sideways", tasks=("A",))
    with pytest.raises(ValueError):
        build_view(bundle, group="action", vector="level", tasks=("missing",))


def test_check_feature_names_rejects_reordered_or_mixed_names():
    check_feature_names(("bid_lb", "a15_rot"))
    check_feature_names(("d_bid_lb", "d_a15_rot"))
    with pytest.raises(ValueError):
        check_feature_names(("a15_rot", "bid_lb"))
    with pytest.raises(ValueError):
        check_feature_names(("bid_lb", "d_a15_rot"))
    with pytest.raises(ValueError):
        check_feature_names(())
    with pytest.raises(ValueError):
        check_feature_names(("bid_lb", "bid_lb"))
