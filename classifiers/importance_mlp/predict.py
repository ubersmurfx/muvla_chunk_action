"""Offline matrix inference or line-oriented online inference for ImportanceMLP."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .model import FEATURE_NAMES, ImportancePredictor


def load_features(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "features" not in data.files:
                raise ValueError(f"{path} has no 'features' array")
            values = data["features"]
    elif path.suffix == ".csv":
        with path.open() as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(FEATURE_NAMES):
                raise ValueError(f"CSV columns must be exactly {list(FEATURE_NAMES)}")
            values = np.asarray([[float(row[name]) for name in FEATURE_NAMES] for row in reader])
    else:
        raise ValueError("features must be .npy, .npz, or canonical 12-column .csv")
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 12:
        raise ValueError(f"expected features shape (T, 12), got {values.shape}")
    return values


def online_loop(predictor: ImportancePredictor) -> None:
    """Read one JSON list/dict per line and emit a JSON prediction per line."""
    for line_number, line in enumerate(sys.stdin, 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if isinstance(value, dict):
            if tuple(value.keys()) != FEATURE_NAMES:
                raise ValueError(
                    f"line {line_number}: dict keys must be in canonical feature order"
                )
            features = np.asarray([value[name] for name in FEATURE_NAMES], dtype=np.float32)
        else:
            features = np.asarray(value, dtype=np.float32)
        probability = float(predictor.predict_proba(features))
        print(json.dumps({"probability": probability, "important": int(probability >= predictor.threshold)}), flush=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="offline .npy/.npz/.csv matrix")
    parser.add_argument("--output", type=Path, help="offline uint8 .npy output")
    parser.add_argument("--online", action="store_true", help="read JSON feature rows from stdin")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.online == (args.features is not None):
        parser.error("choose exactly one of --online or --features")
    predictor = ImportancePredictor.load(args.checkpoint, device=args.device)
    if args.online:
        online_loop(predictor)
        return 0
    values = load_features(args.features)
    prediction = predictor.predict_episode(values)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, prediction)
        print(args.output)
    else:
        print(json.dumps(prediction.astype(int).tolist()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

