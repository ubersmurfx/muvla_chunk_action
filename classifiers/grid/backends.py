"""One uniform ``fit -> per-frame probabilities`` contract for all four backends.

Each backend keeps its own trainer and checkpoint format. This module trains,
reloads the checkpoint and returns probabilities in the dataset's own row order,
so every cell of the grid is scored by the same code in
:mod:`classifiers.common.metrics` rather than by three different report shapes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from classifiers.common.dataset import ImportanceDatasetBundle

DEFAULT_EPOCHS = 200
DEFAULT_PATIENCE = 20


def _predict_pointwise(predict_proba: Callable[[np.ndarray], np.ndarray], features: np.ndarray) -> np.ndarray:
    if len(features) == 0:
        return np.empty(0, dtype=np.float64)
    return np.asarray(predict_proba(features), dtype=np.float64).reshape(-1)


def _predict_sequential(predictor, view: ImportanceDatasetBundle, rows: np.ndarray) -> np.ndarray:
    """LSTM inference: one reset per episode, results scattered back to ``rows``."""
    out = np.full(len(rows), np.nan, dtype=np.float64)
    keys = np.char.add(
        np.char.add(view.tasks[rows].astype(str), "/"), view.episodes[rows].astype(str)
    )
    for key in np.unique(keys):
        local = np.flatnonzero(keys == key)
        local = local[np.argsort(view.steps[rows][local], kind="stable")]
        probability = predictor.predict_episode(view.features[rows][local], reset=True)
        out[local] = np.asarray(probability, dtype=np.float64)
    return out


def fit_and_predict(
    backend: str,
    view: ImportanceDatasetBundle,
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    seed: int,
    device: str | None = None,
) -> dict[str, object]:
    """Train ``backend`` on ``view`` and return probabilities for every split.

    ``dataset_path`` must be the materialized ``view`` on disk — the neural
    trainers take a path, not an in-memory bundle.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_names = tuple(view.feature_names)
    splits = {name: np.flatnonzero(view.mask(name)) for name in ("train", "validation", "test")}

    if backend == "mlp":
        from classifiers.importance_mlp.model import ImportancePredictor
        from classifiers.importance_mlp.train import train

        train(
            dataset_path,
            output_dir,
            epochs=DEFAULT_EPOCHS,
            patience=DEFAULT_PATIENCE,
            seed=seed,
            device=device,
            tensorboard=False,
        )
        checkpoint = output_dir / "best.pt"
        predictor = ImportancePredictor.load(checkpoint, device=device or "cpu")
        predict = {
            name: _predict_pointwise(predictor.predict_proba, view.features[rows])
            for name, rows in splits.items()
        }

    elif backend == "lstm":
        from classifiers.importance_lstm.model import ImportanceLSTMPredictor
        from classifiers.importance_lstm.train import train

        train(
            dataset_path,
            output_dir,
            epochs=DEFAULT_EPOCHS,
            patience=DEFAULT_PATIENCE,
            seed=seed,
            device=device,
            evaluate_test=False,
            tensorboard=False,
            verbose_batches=False,
        )
        checkpoint = output_dir / "best.pt"
        predictor = ImportanceLSTMPredictor.load(checkpoint, device=device or "cpu")
        predict = {name: _predict_sequential(predictor, view, rows) for name, rows in splits.items()}

    elif backend in ("xgboost", "catboost"):
        if backend == "xgboost":
            from classifiers.xgboost.model import XGBImportanceClassifier as Classifier
            from classifiers.xgboost.model import default_params
        else:
            from classifiers.catboost.model import CatBoostImportanceClassifier as Classifier
            from classifiers.catboost.model import default_params

        params = default_params()
        params["seed" if backend == "xgboost" else "random_seed"] = int(seed)
        model = Classifier(feature_names=feature_names, params=params)
        model.fit(
            view.features[splits["train"]],
            view.labels[splits["train"]],
            view.features[splits["validation"]],
            view.labels[splits["validation"]],
        )
        checkpoint = model.save(output_dir / "model.json")
        predict = {
            name: _predict_pointwise(model.predict_proba, view.features[rows])
            for name, rows in splits.items()
        }

    else:
        raise ValueError(f"unknown backend {backend!r}")

    for name, probability in predict.items():
        if len(probability) != len(splits[name]):
            raise RuntimeError(
                f"{backend}: {name} probabilities {len(probability)} != {len(splits[name])} frames"
            )
    return {"checkpoint": str(checkpoint), "rows": splits, "probabilities": predict}
