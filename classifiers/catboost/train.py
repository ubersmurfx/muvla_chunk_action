#!/usr/bin/env python3
"""Train CatBoost importance classifier on dataset.npz (12 metrics)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from classifiers.catboost.model import CatBoostImportanceClassifier, default_params  # noqa: E402
from classifiers.common.train_lib import run_training  # noqa: E402


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=str, required=True, help="path to dataset.npz or its directory")
    p.add_argument("--out", type=str, required=True, help="output directory for model.json + metrics.json")
    args = p.parse_args(argv)

    def fit_fn(X_tr, y_tr, X_va, y_va, *, feature_names):
        clf = CatBoostImportanceClassifier(feature_names=feature_names, params=default_params())
        return clf.fit(X_tr, y_tr, X_va, y_va)

    run_training(dataset=args.dataset, out=args.out, fit_fn=fit_fn, backend_name="catboost")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
