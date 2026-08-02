from __future__ import annotations

import unittest

import torch

from classifiers.importance_mlp.model import ImportanceMLP


class TrainingTest(unittest.TestCase):
    def test_synthetic_loss_decreases(self):
        torch.manual_seed(7)
        x = torch.randn(128, 12)
        y = (x[:, 0] + 0.5 * x[:, 1] > 0).float()
        model = ImportanceMLP(dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        criterion = torch.nn.BCEWithLogitsLoss()
        with torch.no_grad():
            initial = float(criterion(model(x), y))
        for _ in range(40):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            final = float(criterion(model(x), y))
        self.assertLess(final, initial * 0.5)


if __name__ == "__main__":
    unittest.main()

