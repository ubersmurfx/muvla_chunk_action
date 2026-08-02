from __future__ import annotations

import unittest

import numpy as np

from classifiers.importance_mlp.dataset import assign_episode_splits, labels_from_transition_ticks


class DatasetTest(unittest.TestCase):
    def test_transition_window_and_merge(self):
        np.testing.assert_array_equal(
            labels_from_transition_ticks(8, [2, 3, 7]),
            np.asarray([0, 1, 1, 1, 0, 0, 1, 1], dtype=np.uint8),
        )
        np.testing.assert_array_equal(labels_from_transition_ticks(3, []), np.zeros(3, dtype=np.uint8))
        with self.assertRaises(ValueError):
            labels_from_transition_ticks(3, [3])

    def test_split_is_reproducible_and_episode_level(self):
        episodes = {"task": [(f"ep{i:03d}", 1000 + i) for i in range(100)]}
        first = assign_episode_splits(episodes)
        second = assign_episode_splits(episodes)
        self.assertEqual(first, second)
        values = list(first.values())
        self.assertEqual(values.count("train"), 70)
        self.assertEqual(values.count("validation"), 10)
        self.assertEqual(values.count("test"), 20)


if __name__ == "__main__":
    unittest.main()

