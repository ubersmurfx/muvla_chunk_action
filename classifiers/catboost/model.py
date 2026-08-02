"""CatBoost classifier over the canonical 12 chunk metrics."""

from __future__ import annotations

import base64
import io
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from classifiers.common.dataset import FEATURE_NAMES

CHECKPOINT_VERSION = 1


def default_params() -> dict[str, Any]:
    return {
        "iterations": 400,
        "depth": 4,
        "learning_rate": 0.08,
        "l2_leaf_reg": 3.0,
        "loss_function": "Logloss",
        "eval_metric": "AUC",
        "random_seed": 0,
        "verbose": False,
        "allow_writing_files": False,
        "thread_count": 4,
        "auto_class_weights": "Balanced",
        "od_type": "Iter",
        "od_wait": 40,
    }


@dataclass
class CatBoostImportanceClassifier:
    """Binary importance classifier: X (N, 12) → u ∈ (0,1) → {0,1}."""

    feature_names: tuple[str, ...] = FEATURE_NAMES
    params: dict[str, Any] = field(default_factory=default_params)
    threshold: float = 0.5
    model: Any = None
    feature_importances_: Optional[dict[str, float]] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "CatBoostImportanceClassifier":
        from catboost import CatBoostClassifier, Pool

        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int32).reshape(-1)
        self._check_X(X_train)
        if X_train.shape[0] < 8 or np.unique(y_train).size < 2:
            raise ValueError("need ≥8 rows and both classes for training")

        p = dict(self.params)
        clf = CatBoostClassifier(**p)
        train_pool = Pool(X_train, y_train, feature_names=list(self.feature_names))
        if X_val is not None and y_val is not None:
            X_val = np.asarray(X_val, dtype=np.float32)
            y_val = np.asarray(y_val, dtype=np.int32).reshape(-1)
            self._check_X(X_val)
            val_pool = Pool(X_val, y_val, feature_names=list(self.feature_names))
            clf.fit(train_pool, eval_set=val_pool, use_best_model=True)
        else:
            clf.fit(train_pool)
        self.model = clf
        self.feature_importances_ = self._extract_importances()
        return self

    def _extract_importances(self) -> dict[str, float]:
        if self.model is None:
            return {}
        raw = np.asarray(self.model.get_feature_importance(), dtype=np.float64)
        if raw.size != len(self.feature_names):
            fixed = np.zeros(len(self.feature_names), dtype=np.float64)
            n = min(raw.size, len(self.feature_names))
            fixed[:n] = raw[:n]
            raw = fixed
        s = float(raw.sum()) or 1.0
        return {m: float(v / s) for m, v in zip(self.feature_names, raw)}

    def _check_X(self, X: np.ndarray) -> None:
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"expected X shape (N, {len(self.feature_names)}), got {X.shape}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("classifier is not fitted")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        self._check_X(X)
        out = np.full(X.shape[0], np.nan, dtype=np.float64)
        mask = np.isfinite(X).any(axis=1)
        if not mask.any():
            return out
        proba = np.asarray(self.model.predict_proba(X[mask]), dtype=np.float64)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            out[mask] = proba[:, 1]
        else:
            out[mask] = proba.reshape(-1)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        out = np.zeros(proba.shape[0], dtype=np.uint8)
        finite = np.isfinite(proba)
        out[finite] = (proba[finite] >= float(self.threshold)).astype(np.uint8)
        return out

    def save(self, path: str | Path) -> Path:
        if self.model is None:
            raise RuntimeError("classifier is not fitted")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        pickle.dump(self.model, buf, protocol=pickle.HIGHEST_PROTOCOL)
        payload = {
            "version": CHECKPOINT_VERSION,
            "backend": "catboost",
            "feature_names": list(self.feature_names),
            "params": self.params,
            "threshold": float(self.threshold),
            "feature_importances": self.feature_importances_ or {},
            "model_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CatBoostImportanceClassifier":
        data = json.loads(Path(path).read_text())
        if data.get("backend") != "catboost":
            raise ValueError(f"expected backend catboost, got {data.get('backend')}")
        raw = base64.b64decode(data["model_b64"].encode("ascii"))
        model = pickle.loads(raw)
        names = tuple(data["feature_names"])
        if names != FEATURE_NAMES:
            raise ValueError("checkpoint feature_names do not match canonical 12 metrics")
        return cls(
            feature_names=names,
            params=dict(data.get("params") or {}),
            threshold=float(data.get("threshold", 0.5)),
            model=model,
            feature_importances_=dict(data.get("feature_importances") or {}),
        )
