"""Causal sequence classifier for frame importance over twelve chunk metrics."""

from .model import (
    DEFAULT_HIDDEN_SIZE,
    DEFAULT_NUM_LAYERS,
    FEATURE_NAMES,
    FeatureNormalizer,
    ImportanceLSTM,
    ImportanceLSTMPredictor,
)

__all__ = [
    "DEFAULT_HIDDEN_SIZE",
    "DEFAULT_NUM_LAYERS",
    "FEATURE_NAMES",
    "FeatureNormalizer",
    "ImportanceLSTM",
    "ImportanceLSTMPredictor",
]
