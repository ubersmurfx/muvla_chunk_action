#!/usr/bin/env python3
"""Control dataset: the training tasks with ``vlm_l2_top`` blanked out.

Offline traces carry no vision patches, so a dataset built for new environments has
``vlm_l2_top`` all-NaN while the checkpoints were trained with it real. Scoring this
copy of the in-distribution data isolates the cost of that one missing feature from
the cost of the task shift.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from classifiers.common.dataset import FEATURE_NAMES, ImportanceDatasetBundle

SOURCE = Path("outputs/importance_lstm/datasets/mikasa3/dataset.npz")
DESTINATION = Path("outputs/zeroshot/datasets/mikasa3_novlm")


def main() -> None:
    bundle = ImportanceDatasetBundle.load(SOURCE)
    features = bundle.features.copy()
    index = FEATURE_NAMES.index("vlm_l2_top")
    blanked = int(np.isfinite(features[:, index]).sum())
    features[:, index] = np.nan
    bundle.features = features
    path = bundle.save(
        DESTINATION,
        {
            "source": str(SOURCE.resolve()),
            "note": "vlm_l2_top forced to NaN to match datasets built from offline traces",
            "blanked_values": blanked,
            "tasks": sorted(set(bundle.tasks.astype(str).tolist())),
        },
    )
    print(json.dumps({"dataset": str(path), "blanked_vlm_values": blanked}, indent=2))


if __name__ == "__main__":
    main()
