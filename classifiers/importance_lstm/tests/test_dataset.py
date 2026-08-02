from __future__ import annotations

import unittest

import numpy as np

from classifiers.common.dataset import FEATURE_NAMES, ImportanceDatasetBundle
from classifiers.importance_lstm.dataset import (
    EpisodeSequenceDataset,
    collate_episode_sequences,
)


def make_bundle() -> ImportanceDatasetBundle:
    lengths = (3, 5, 2)
    splits = ("train", "validation", "test")
    features = []
    labels = []
    tasks = []
    episodes = []
    seeds = []
    steps = []
    split_rows = []
    for index, (length, split) in enumerate(zip(lengths, splits)):
        features.append(np.full((length, len(FEATURE_NAMES)), index, dtype=np.float32))
        labels.append(np.arange(length) % 2)
        tasks.append(np.full(length, "task"))
        episodes.append(np.full(length, f"ep{index}"))
        seeds.append(np.full(length, 100 + index))
        steps.append(np.arange(length))
        split_rows.append(np.full(length, split))
    return ImportanceDatasetBundle(
        features=np.concatenate(features),
        labels=np.concatenate(labels).astype(np.uint8),
        tasks=np.concatenate(tasks),
        episodes=np.concatenate(episodes),
        seeds=np.concatenate(seeds),
        steps=np.concatenate(steps),
        splits=np.concatenate(split_rows),
    )


class DatasetTest(unittest.TestCase):
    def test_groups_complete_episodes_and_pads_with_mask(self):
        bundle = make_bundle()
        train = EpisodeSequenceDataset(bundle, "train")
        validation = EpisodeSequenceDataset(bundle, "validation")
        batch = collate_episode_sequences([train[0], validation[0]])
        self.assertEqual(tuple(batch["features"].shape), (2, 5, 12))
        self.assertEqual(batch["lengths"].tolist(), [3, 5])
        self.assertEqual(int(batch["mask"].sum()), 8)
        self.assertFalse(batch["mask"][0, 3:].any())

    def test_rejects_non_contiguous_steps(self):
        bundle = make_bundle()
        bundle.steps[1] = 7
        with self.assertRaisesRegex(ValueError, "not contiguous"):
            EpisodeSequenceDataset(bundle, "train")


if __name__ == "__main__":
    unittest.main()
