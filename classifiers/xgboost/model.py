"""Native XGBoost Booster classifier over the canonical 12 chunk metrics."""

from __future__ import annotations

import base64
import io
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from classifiers.common.dataset import FEATURE_NAMES

CHECKPOINT_VERSION = 1


def default_params() -> dict[str, Any]:
    return {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.08,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "min_child_weight": 2.0,
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "tree_method": "hist",
        "seed": 0,
    }


@dataclass
class XGBImportanceClassifier:
    """Binary importance classifier: X (N, 12) → u ∈ (0,1) → {0,1}."""

    feature_names: tuple[str, ...] = FEATURE_NAMES
    params: dict[str, Any] = field(default_factory=default_params)
    threshold: float = 0.5
    booster: Any = None
    best_iteration: Optional[int] = None
    feature_importances_: Optional[dict[str, float]] = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> "XGBImportanceClassifier":
        import xgboost as xgb

        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.float32).reshape(-1)
        self._check_X(X_train)
        if X_train.shape[0] < 8 or np.unique(y_train).size < 2:
            raise ValueError("need ≥8 rows and both classes for training")

        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        spw = float(n_neg) / float(max(n_pos, 1))

        p = dict(self.params)
        n_estimators = int(p.pop("n_estimators", 300))
        for old, newk in (("learning_rate", "eta"), ("reg_lambda", "lambda"), ("random_state", "seed")):
            if old in p:
                if newk not in p:
                    p[newk] = p.pop(old)
                else:
                    p.pop(old)
        p.setdefault("objective", "binary:logistic")
        p.setdefault("eval_metric", "auc")
        p.setdefault("tree_method", "hist")
        p["scale_pos_weight"] = spw

        dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=list(self.feature_names))
        evals = [(dtrain, "train")]
        if X_val is not None and y_val is not None:
            X_val = np.asarray(X_val, dtype=np.float32)
            y_val = np.asarray(y_val, dtype=np.float32).reshape(-1)
            self._check_X(X_val)
            dval = xgb.DMatrix(X_val, label=y_val, feature_names=list(self.feature_names))
            evals.append((dval, "validation"))
            self.booster = xgb.train(
                p,
                dtrain,
                num_boost_round=n_estimators,
                evals=evals,
                early_stopping_rounds=40,
                verbose_eval=False,
            )
            self.best_iteration = int(getattr(self.booster, "best_iteration", n_estimators - 1))
        else:
            self.booster = xgb.train(p, dtrain, num_boost_round=n_estimators, verbose_eval=False)
            self.best_iteration = n_estimators - 1

        self.feature_importances_ = self._extract_importances()
        return self

    def _extract_importances(self) -> dict[str, float]:
        if self.booster is None:
            return {}
        score = self.booster.get_score(importance_type="gain")
        raw = np.zeros(len(self.feature_names), dtype=np.float64)
        for k, v in score.items():
            if k in self.feature_names:
                raw[self.feature_names.index(k)] = float(v)
            elif isinstance(k, str) and k.startswith("f"):
                try:
                    idx = int(k[1:])
                except ValueError:
                    continue
                if 0 <= idx < raw.size:
                    raw[idx] = float(v)
        s = float(raw.sum()) or 1.0
        return {m: float(v / s) for m, v in zip(self.feature_names, raw)}

    def _check_X(self, X: np.ndarray) -> None:
        if X.ndim != 2 or X.shape[1] != len(self.feature_names):
            raise ValueError(f"expected X shape (N, {len(self.feature_names)}), got {X.shape}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import xgboost as xgb

        if self.booster is None:
            raise RuntimeError("classifier is not fitted")
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        self._check_X(X)
        out = np.full(X.shape[0], np.nan, dtype=np.float64)
        mask = np.isfinite(X).any(axis=1)
        if not mask.any():
            return out
        d = xgb.DMatrix(X[mask], feature_names=list(self.feature_names))
        kwargs: dict[str, Any] = {}
        if self.best_iteration is not None:
            kwargs["iteration_range"] = (0, int(self.best_iteration) + 1)
        out[mask] = np.asarray(self.booster.predict(d, **kwargs), dtype=np.float64)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        out = np.zeros(proba.shape[0], dtype=np.uint8)
        finite = np.isfinite(proba)
        out[finite] = (proba[finite] >= float(self.threshold)).astype(np.uint8)
        return out

    def save(self, path: str | Path) -> Path:
        if self.booster is None:
            raise RuntimeError("classifier is not fitted")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        pickle.dump(
            {"booster": self.booster, "best_iteration": self.best_iteration},
            buf,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
        payload = {
            "version": CHECKPOINT_VERSION,
            "backend": "xgboost",
            "feature_names": list(self.feature_names),
            "params": self.params,
            "threshold": float(self.threshold),
            "best_iteration": self.best_iteration,
            "feature_importances": self.feature_importances_ or {},
            "model_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "XGBImportanceClassifier":
        data = json.loads(Path(path).read_text())
        if data.get("backend") != "xgboost":
            raise ValueError(f"expected backend xgboost, got {data.get('backend')}")
        raw = base64.b64decode(data["model_b64"].encode("ascii"))
        blob = pickle.loads(raw)
        names = tuple(data["feature_names"])
        if names != FEATURE_NAMES:
            raise ValueError("checkpoint feature_names do not match canonical 12 metrics")
        return cls(
            feature_names=names,
            params=dict(data.get("params") or {}),
            threshold=float(data.get("threshold", 0.5)),
            booster=blob["booster"],
            best_iteration=blob.get("best_iteration", data.get("best_iteration")),
            feature_importances_=dict(data.get("feature_importances") or {}),
        )
