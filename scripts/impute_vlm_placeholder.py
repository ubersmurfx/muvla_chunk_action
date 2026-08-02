#!/usr/bin/env python3
"""Impute all-NaN vlm_l2_top with 0 so MLP FeatureNormalizer can fit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from classifiers.common.dataset import FEATURE_NAMES, ImportanceDatasetBundle


def main() -> None:
    src = Path("outputs/datasets/mikasa3/dataset.npz")
    dst = Path("outputs/datasets/mikasa3_vlm0")
    bundle = ImportanceDatasetBundle.load(src)
    x = bundle.features.copy()
    idx = FEATURE_NAMES.index("vlm_l2_top")
    n_nan = int((~np.isfinite(x[:, idx])).sum())
    x[:, idx] = np.where(np.isfinite(x[:, idx]), x[:, idx], 0.0)
    bundle.features = x
    path = bundle.save(
        dst,
        {
            "source": str(src.resolve()),
            "vlm_l2_top_impute": 0.0,
            "n_imputed": n_nan,
            "note": "placeholder until full VLM extract; matches MLP README practice",
        },
    )
    print(json.dumps({"dataset": str(path), "imputed_vlm_rows": n_nan}, indent=2))


if __name__ == "__main__":
    main()
