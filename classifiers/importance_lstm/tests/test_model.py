from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from classifiers.importance_lstm.model import (
    FEATURE_NAMES,
    FeatureNormalizer,
    ImportanceLSTM,
    ImportanceLSTMPredictor,
    make_checkpoint,
)


class ModelTest(unittest.TestCase):
    def test_shapes_and_unidirectional_configs(self):
        for hidden_size, num_layers in ((16, 1), (32, 1), (64, 1), (32, 2)):
            model = ImportanceLSTM(
                hidden_size=hidden_size,
                num_layers=num_layers,
                head_dropout=0.0,
            )
            logits, state = model(torch.zeros(4, 7, len(FEATURE_NAMES)))
            self.assertEqual(tuple(logits.shape), (4, 7))
            self.assertEqual(tuple(state[0].shape), (num_layers, 4, hidden_size))
            self.assertFalse(model.lstm.bidirectional)
        with self.assertRaises(ValueError):
            ImportanceLSTM()(torch.zeros(7, 12))

    def test_normalizer_missing_policy_and_all_missing_rejection(self):
        rng = np.random.default_rng(2)
        x = rng.normal(size=(20, 12)).astype(np.float32)
        x[0] = np.nan
        normalizer = FeatureNormalizer.fit(x[1:])
        np.testing.assert_array_equal(normalizer.transform(x[0]), np.zeros(12, dtype=np.float32))
        x[:, 3] = np.nan
        with self.assertRaisesRegex(ValueError, "no finite values"):
            FeatureNormalizer.fit(x)

    def test_checkpoint_and_online_offline_probabilities_match(self):
        torch.manual_seed(4)
        rng = np.random.default_rng(4)
        train_x = rng.normal(size=(30, 12)).astype(np.float32)
        x = rng.normal(size=(9, 12)).astype(np.float32)
        x[0] = np.nan
        normalizer = FeatureNormalizer.fit(train_x)
        model = ImportanceLSTM(head_dropout=0.0).eval()
        predictor = ImportanceLSTMPredictor(model, normalizer, 0.4)
        offline = predictor.predict_episode(x)
        predictor.reset()
        online = np.asarray([predictor.predict_step(row) for row in x], dtype=np.float32)
        np.testing.assert_allclose(offline, online, rtol=1e-6, atol=1e-6)
        self.assertTrue(np.logical_and(offline >= 0.0, offline <= 1.0).all())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(
                make_checkpoint(
                    model,
                    normalizer,
                    0.4,
                    epoch=3,
                    validation_metrics={},
                    training_config={},
                ),
                path,
            )
            restored = ImportanceLSTMPredictor.load(path)
            np.testing.assert_allclose(offline, restored.predict_episode(x), rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
