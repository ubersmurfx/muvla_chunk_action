"""Model, normalization and checkpoint-backed inference for frame importance."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

FEATURE_NAMES = (
    "overlap_l2_mean",
    "bid_lb",
    "vlm_l2_top",
    "causal_z_exec_l2",
    "cusum_exec_l2",
    "ema_dev_exec_l2",
    "memory_cos_dist",
    "memory_l2",
    "a7_cos_trans",
    "a14_trans",
    "a15_rot",
    "a16_grip",
)
CHECKPOINT_VERSION = 1
DEFAULT_HIDDEN_DIMS = (32, 16)


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = 12
    hidden_dims: tuple[int, int] = DEFAULT_HIDDEN_DIMS
    dropout: float = 0.1


class ImportanceMLP(nn.Module):
    """Pointwise 12 -> 1 MLP; arbitrary leading dimensions are preserved."""

    def __init__(
        self,
        input_dim: int = 12,
        hidden_dims: Sequence[int] = DEFAULT_HIDDEN_DIMS,
        dropout: float = 0.1,
    ):
        super().__init__()
        if input_dim != len(FEATURE_NAMES):
            raise ValueError(f"input_dim must be {len(FEATURE_NAMES)}, got {input_dim}")
        hidden_dims = tuple(int(value) for value in hidden_dims)
        if len(hidden_dims) != 2 or any(value < 1 for value in hidden_dims):
            raise ValueError("hidden_dims must contain two positive integers")
        first, second = hidden_dims
        self.config = ModelConfig(input_dim=input_dim, hidden_dims=hidden_dims, dropout=float(dropout))
        self.network = nn.Sequential(
            nn.Linear(input_dim, first),
            nn.LayerNorm(first),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(first, second),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(second, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim < 1 or features.shape[-1] != self.config.input_dim:
            raise ValueError(f"expected features[..., {self.config.input_dim}], got {tuple(features.shape)}")
        return self.network(features).squeeze(-1)


@dataclass
class FeatureNormalizer:
    mean: np.ndarray
    std: np.ndarray
    feature_names: tuple[str, ...] = FEATURE_NAMES

    @classmethod
    def fit(cls, features: np.ndarray, feature_names: Sequence[str] = FEATURE_NAMES) -> "FeatureNormalizer":
        x = _as_feature_matrix(features)
        names = tuple(feature_names)
        _check_feature_names(names)
        finite_count = np.isfinite(x).sum(axis=0)
        if np.any(finite_count == 0):
            missing = [names[i] for i in np.where(finite_count == 0)[0]]
            raise ValueError(f"training data has no finite values for: {missing}")
        with np.errstate(invalid="ignore"):
            mean = np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0)
            std = np.nanstd(np.where(np.isfinite(x), x, np.nan), axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean.astype(np.float32), std.astype(np.float32), names)

    def transform(self, features: np.ndarray) -> np.ndarray:
        x = _as_feature_matrix(features)
        z = (x - self.mean) / self.std
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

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
        if mean.shape != (12,) or std.shape != (12,) or np.any(std <= 0):
            raise ValueError("invalid checkpoint normalizer")
        return cls(mean, std, names)


class ImportancePredictor:
    """Hard/soft offline and step-wise inference with checkpoint preprocessing."""

    def __init__(self, model: ImportanceMLP, normalizer: FeatureNormalizer, threshold: float, *, device: str = "cpu"):
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.normalizer = normalizer
        self.threshold = float(threshold)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        original = np.asarray(features)
        one = original.ndim == 1
        x = self.normalizer.transform(original)
        with torch.inference_mode():
            logits = self.model(torch.from_numpy(x).to(self.device))
            prob = torch.sigmoid(logits).cpu().numpy()
        return prob[0] if one else prob

    def predict_episode(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features)
        if x.ndim != 2:
            raise ValueError(f"episode features must have shape (T, 12), got {x.shape}")
        return (self.predict_proba(x) >= self.threshold).astype(np.uint8)

    def predict_step(self, features: np.ndarray) -> int:
        x = np.asarray(features)
        if x.shape != (12,):
            raise ValueError(f"step features must have shape (12,), got {x.shape}")
        return int(self.predict_proba(x) >= self.threshold)

    @classmethod
    def load(cls, checkpoint: str | Path, *, device: str = "cpu") -> "ImportancePredictor":
        payload = torch.load(Path(checkpoint), map_location="cpu")
        if int(payload.get("version", -1)) != CHECKPOINT_VERSION:
            raise ValueError(f"unsupported checkpoint version: {payload.get('version')}")
        _check_feature_names(tuple(payload["feature_names"]))
        cfg = payload["model_config"]
        model = ImportanceMLP(
            input_dim=int(cfg["input_dim"]),
            hidden_dims=tuple(cfg["hidden_dims"]),
            dropout=float(cfg["dropout"]),
        )
        model.load_state_dict(payload["model_state"])
        return cls(model, FeatureNormalizer.from_dict(payload["normalizer"]), payload["threshold"], device=device)


def make_checkpoint(
    model: ImportanceMLP,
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
