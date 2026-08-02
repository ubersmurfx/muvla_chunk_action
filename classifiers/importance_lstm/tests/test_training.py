from __future__ import annotations

import unittest

import torch

from classifiers.importance_lstm.model import ImportanceLSTM
from classifiers.importance_lstm.train import masked_bce_loss


class TrainingTest(unittest.TestCase):
    def test_padding_does_not_change_loss(self):
        criterion = torch.nn.BCEWithLogitsLoss(reduction="none")
        logits = torch.tensor([[0.0, 1.0, 100.0]])
        labels = torch.tensor([[0.0, 1.0, 0.0]])
        mask = torch.tensor([[True, True, False]])
        actual = masked_bce_loss(logits, labels, mask, criterion)
        expected = criterion(logits[:, :2], labels[:, :2]).mean()
        self.assertAlmostEqual(float(actual), float(expected), places=7)

    def test_synthetic_sequence_loss_decreases(self):
        torch.manual_seed(7)
        batch, length = 64, 12
        x = torch.randn(batch, length, 12)
        previous = torch.cat([torch.zeros(batch, 1), x[:, :-1, 0]], dim=1)
        y = (previous > 0).float()
        model = ImportanceLSTM(hidden_size=16, head_dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2)
        criterion = torch.nn.BCEWithLogitsLoss()
        with torch.no_grad():
            initial = float(criterion(model(x)[0], y))
        for _ in range(60):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x)[0], y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        with torch.no_grad():
            final = float(criterion(model(x)[0], y))
        self.assertLess(final, initial * 0.55)


if __name__ == "__main__":
    unittest.main()
