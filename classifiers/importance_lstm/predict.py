"""Offline probability-vector inference or stateful line-oriented online inference."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from classifiers.common.dataset import FEATURE_NAMES

from .model import ImportanceLSTMPredictor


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
            values = np.asarray(
                [[float(row[name]) for name in FEATURE_NAMES] for row in reader],
                dtype=np.float32,
            )
    else:
        raise ValueError("features must be .npy, .npz, or canonical 12-column .csv")
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"expected features shape (T, {len(FEATURE_NAMES)}), got {values.shape}")
    return values


def online_loop(predictor: ImportanceLSTMPredictor) -> None:
    """Read JSON feature rows; ``{"reset": true}`` marks an episode boundary."""
    for line_number, line in enumerate(sys.stdin, 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if isinstance(value, dict) and value == {"reset": True}:
            predictor.reset()
            print(json.dumps({"reset": True}), flush=True)
            continue
        if isinstance(value, dict):
            if tuple(value.keys()) != FEATURE_NAMES:
                raise ValueError(
                    f"line {line_number}: dict keys must be in canonical feature order"
                )
            features = np.asarray([value[name] for name in FEATURE_NAMES], dtype=np.float32)
        else:
            features = np.asarray(value, dtype=np.float32)
        probability = predictor.predict_step(features)
        print(
            json.dumps(
                {
                    "probability": probability,
                    "important": int(probability >= predictor.threshold),
                }
            ),
            flush=True,
        )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="offline .npy/.npz/.csv episode matrix")
    parser.add_argument("--output", type=Path, help="offline float32 probability .npy")
    parser.add_argument("--labels-output", type=Path, help="optional thresholded uint8 .npy")
    parser.add_argument("--online", action="store_true", help="read JSON feature rows from stdin")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.online == (args.features is not None):
        parser.error("choose exactly one of --online or --features")
    if args.online and (args.output or args.labels_output):
        parser.error("--output and --labels-output are offline-only")
    predictor = ImportanceLSTMPredictor.load(args.checkpoint, device=args.device)
    if args.online:
        online_loop(predictor)
        return 0
    values = load_features(args.features)
    probability = predictor.predict_episode(values)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, probability.astype(np.float32))
        print(args.output)
    else:
        print(json.dumps(probability.astype(float).tolist()))
    if args.labels_output:
        args.labels_output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.labels_output, (probability >= predictor.threshold).astype(np.uint8))
        print(args.labels_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
