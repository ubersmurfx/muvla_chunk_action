#!/usr/bin/env python3
"""Predict important frames with a saved CatBoost checkpoint.

Input:  features.npy of shape (T, 12)
Output: important.npy of shape (T,) with values in {0, 1}
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from classifiers.catboost.model import CatBoostImportanceClassifier  # noqa: E402
from classifiers.common.dataset import FEATURE_NAMES  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--features", type=str, required=True, help=".npy array shaped (T, 12)")
    p.add_argument("--output", type=str, required=True, help="output .npy with 0/1 labels")
    p.add_argument("--proba-output", type=str, default=None, help="optional probabilities .npy")
    args = p.parse_args(argv)

    clf = CatBoostImportanceClassifier.load(args.checkpoint)
    X = np.load(args.features)
    if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
        raise SystemExit(f"expected features shape (T, {len(FEATURE_NAMES)}), got {X.shape}")
    proba = clf.predict_proba(X)
    pred = clf.predict(X)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, pred.astype(np.uint8))
    if args.proba_output:
        Path(args.proba_output).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.proba_output, proba.astype(np.float32))
    print(f"wrote {out} shape={pred.shape} positives={int(pred.sum())} threshold={clf.threshold:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
