from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from classifiers.importance_mlp.model import (
    FEATURE_NAMES,
    FeatureNormalizer,
    ImportanceMLP,
    ImportancePredictor,
    make_checkpoint,
)


class ModelTest(unittest.TestCase):
    def test_shapes_and_strict_feature_count(self):
        for hidden_dims in ((32, 16), (64, 32), (128, 64)):
            model = ImportanceMLP(hidden_dims=hidden_dims, dropout=0.0)
            self.assertEqual(tuple(model(torch.zeros(12)).shape), ())
            self.assertEqual(tuple(model(torch.zeros(7, 12)).shape), (7,))
            self.assertEqual(model.config.hidden_dims, hidden_dims)
            with self.assertRaises(ValueError):
                model(torch.zeros(7, 11))

    def test_checkpoint_and_online_offline_match(self):
        rng = np.random.default_rng(4)
        x = rng.normal(size=(9, 12)).astype(np.float32)
        x[0, :] = np.nan
        normalizer = FeatureNormalizer.fit(x[1:])
        model = ImportanceMLP(dropout=0.0).eval()
        predictor = ImportancePredictor(model, normalizer, 0.4)
        expected = predictor.predict_episode(x)
        online = np.asarray([predictor.predict_step(row) for row in x], dtype=np.uint8)
        np.testing.assert_array_equal(expected, online)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(make_checkpoint(model, normalizer, 0.4, epoch=3, validation_metrics={}, training_config={}), path)
            restored = ImportancePredictor.load(path)
            np.testing.assert_array_equal(expected, restored.predict_episode(x))

    def test_feature_order_is_canonical(self):
        self.assertEqual(len(FEATURE_NAMES), 12)
        self.assertEqual(FEATURE_NAMES[2], "vlm_l2_top")


if __name__ == "__main__":
    unittest.main()
