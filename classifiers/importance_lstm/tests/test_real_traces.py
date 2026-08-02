from __future__ import annotations

import json
import unittest
from pathlib import Path

from classifiers.common.dataset import DEFAULT_TASKS, labels_from_transition_ticks

TRACES_ROOT = Path("/home/daniil/projects/airi_summer_2026/muvla-lab/traces_auto")


@unittest.skipUnless(TRACES_ROOT.is_dir(), "real traces are not available")
class RealTraceInventoryTest(unittest.TestCase):
    def test_expected_inventory_and_ground_truth(self):
        episodes = frames = positive = 0
        for task in DEFAULT_TASKS:
            metadata = sorted((TRACES_ROOT / task).glob("ep*/meta.json"))
            self.assertEqual(len(metadata), 100)
            for path in metadata:
                meta = json.loads(path.read_text())
                episodes += 1
                frames += int(meta["steps"])
                positive += int(
                    labels_from_transition_ticks(
                        meta["steps"], meta.get("transition_ticks", [])
                    ).sum()
                )
        self.assertEqual((episodes, frames, positive), (300, 6017, 773))


if __name__ == "__main__":
    unittest.main()
