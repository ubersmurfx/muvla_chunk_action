"""Causal LSTM, preprocessing, checkpoints and stateful inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn

from classifiers.common.dataset import FEATURE_NAMES

CHECKPOINT_VERSION = 1
DEFAULT_HIDDEN_SIZE = 32
DEFAULT_NUM_LAYERS = 2

LSTMState = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = len(FEATURE_NAMES)
    hidden_size: int = DEFAULT_HIDDEN_SIZE
    num_layers: int = DEFAULT_NUM_LAYERS
    head_dropout: float = 0.1
    recurrent_dropout: float = 0.1


class ImportanceLSTM(nn.Module):
    """Unidirectional sequence model returning one logit per frame."""

    def __init__(
        self,
        input_dim: int = len(FEATURE_NAMES),
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        num_layers: int = DEFAULT_NUM_LAYERS,
        head_dropout: float = 0.1,
        recurrent_dropout: float = 0.1,
    ):
        super().__init__()
        if int(input_dim) != len(FEATURE_NAMES):
            raise ValueError(f"input_dim must be {len(FEATURE_NAMES)}, got {input_dim}")
        if int(hidden_size) < 1 or int(num_layers) < 1:
            raise ValueError("hidden_size and num_layers must be positive")
        if not 0.0 <= float(head_dropout) < 1.0:
            raise ValueError("head_dropout must be in [0, 1)")
        if not 0.0 <= float(recurrent_dropout) < 1.0:
            raise ValueError("recurrent_dropout must be in [0, 1)")
        self.config = ModelConfig(
            input_dim=int(input_dim),
            hidden_size=int(hidden_size),
            num_layers=int(num_layers),
            head_dropout=float(head_dropout),
            recurrent_dropout=float(recurrent_dropout),
        )
        self.lstm = nn.LSTM(
            input_size=self.config.input_dim,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            batch_first=True,
            dropout=self.config.recurrent_dropout if self.config.num_layers > 1 else 0.0,
            bidirectional=False,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(self.config.hidden_size),
            nn.Dropout(self.config.head_dropout),
            nn.Linear(self.config.hidden_size, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        state: Optional[LSTMState] = None,
    ) -> tuple[torch.Tensor, LSTMState]:
        if features.ndim != 3 or features.shape[-1] != self.config.input_dim:
            raise ValueError(
                f"expected features shape (B, T, {self.config.input_dim}), got {tuple(features.shape)}"
            )
        encoded, next_state = self.lstm(features, state)
        return self.head(encoded).squeeze(-1), next_state


@dataclass
class FeatureNormalizer:
    mean: np.ndarray
    std: np.ndarray
    feature_names: tuple[str, ...] = FEATURE_NAMES

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        feature_names: Sequence[str] = FEATURE_NAMES,
    ) -> "FeatureNormalizer":
        x = _as_feature_matrix(features)
        names = tuple(feature_names)
        _check_feature_names(names)
        finite_count = np.isfinite(x).sum(axis=0)
        if np.any(finite_count == 0):
            missing = [names[i] for i in np.flatnonzero(finite_count == 0)]
            raise ValueError(
                "training data has no finite values for "
                f"{missing}; extract all twelve metrics with importance_mlp.extract_features"
            )
        finite = np.where(np.isfinite(x), x, np.nan)
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(finite, axis=0)
            std = np.nanstd(finite, axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean.astype(np.float32), std.astype(np.float32), names)

    def transform(self, features: np.ndarray) -> np.ndarray:
        original = np.asarray(features, dtype=np.float32)
        one = original.ndim == 1
        x = _as_feature_matrix(original)
        z = (x - self.mean) / self.std
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        return z[0] if one else z

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "mean": self.mean.astype(float).tolist(),
            "std": self.std.astype(float).tolist(),
            "nan_policy": "replace_with_zero_after_train_zscore",
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FeatureNormalizer":
        names = tuple(value["feature_names"])
        _check_feature_names(names)
        mean = np.asarray(value["mean"], dtype=np.float32)
        std = np.asarray(value["std"], dtype=np.float32)
        if mean.shape != (len(FEATURE_NAMES),) or std.shape != (len(FEATURE_NAMES),):
            raise ValueError("invalid checkpoint normalizer shape")
        if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
            raise ValueError("invalid checkpoint normalizer values")
        return cls(mean, std, names)


class ImportanceLSTMPredictor:
    """Checkpoint-backed offline and stateful causal inference."""

    def __init__(
        self,
        model: ImportanceLSTM,
        normalizer: FeatureNormalizer,
        threshold: float,
        *,
        device: str = "cpu",
    ):
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.normalizer = normalizer
        self.threshold = float(threshold)
        self._state: Optional[LSTMState] = None

    def reset(self) -> None:
        self._state = None

    def predict_episode(self, features: np.ndarray, *, reset: bool = True) -> np.ndarray:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"expected episode shape (T, {len(FEATURE_NAMES)}), got {x.shape}")
        if reset:
            self.reset()
        normalized = self.normalizer.transform(x)
        tensor = torch.from_numpy(normalized).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits, state = self.model(tensor, self._state)
            probability = torch.sigmoid(logits[0]).cpu().numpy().astype(np.float32)
        self._state = _detach_state(state)
        return probability

    def predict_step(self, features: np.ndarray) -> float:
        x = np.asarray(features, dtype=np.float32)
        if x.shape != (len(FEATURE_NAMES),):
            raise ValueError(f"expected step shape ({len(FEATURE_NAMES)},), got {x.shape}")
        normalized = self.normalizer.transform(x)
        tensor = torch.from_numpy(normalized).reshape(1, 1, -1).to(self.device)
        with torch.inference_mode():
            logits, state = self.model(tensor, self._state)
            probability = float(torch.sigmoid(logits[0, 0]).cpu())
        self._state = _detach_state(state)
        return probability

    @classmethod
    def load(cls, checkpoint: str | Path, *, device: str = "cpu") -> "ImportanceLSTMPredictor":
        payload = torch.load(Path(checkpoint), map_location="cpu")
        if int(payload.get("version", -1)) != CHECKPOINT_VERSION:
            raise ValueError(f"unsupported checkpoint version: {payload.get('version')}")
        _check_feature_names(tuple(payload["feature_names"]))
        config = payload["model_config"]
        model = ImportanceLSTM(**config)
        model.load_state_dict(payload["model_state"])
        return cls(
            model,
            FeatureNormalizer.from_dict(payload["normalizer"]),
            float(payload["threshold"]),
            device=device,
        )


def make_checkpoint(
    model: ImportanceLSTM,
    normalizer: FeatureNormalizer,
    threshold: float,
    *,
    epoch: int,
    validation_metrics: Mapping[str, Any],
    training_config: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "version": CHECKPOINT_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "model_config": asdict(model.config),
        "model_state": model.state_dict(),
        "normalizer": normalizer.to_dict(),
        "threshold": float(threshold),
        "epoch": int(epoch),
        "validation_metrics": dict(validation_metrics),
        "training_config": dict(training_config),
    }


def _detach_state(state: LSTMState) -> LSTMState:
    return state[0].detach(), state[1].detach()


def _check_feature_names(names: tuple[str, ...]) -> None:
    if names != FEATURE_NAMES:
        raise ValueError(f"feature order mismatch: expected {FEATURE_NAMES}, got {names}")


def _as_feature_matrix(features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float32)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"expected shape (N, {len(FEATURE_NAMES)}), got {x.shape}")
    return x
