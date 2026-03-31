from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class PredictionResult:
    """
    Standard prediction output.

    mean: predicted mean. Usually a 1D NumPy array for batch predictions.
    std: predictive standard deviation, or None if not available.
    metadata: optional dict for diagnostics and extra information.
    """
    mean: np.ndarray
    std: np.ndarray | None = None
    metadata: dict[str, Any] | None = None


class BasePredictor(ABC):
    """
    Abstract interface for all predictive models in Fusion.

    Model-agnostic: works with PyTorch GP, sklearn GP, other sklearn models,
    or any model with or without uncertainty estimates.
    """

    def __init__(
        self,
        feature_names: list[str],
        target_name: str | None = None,
    ) -> None:
        self.feature_names = list(feature_names)
        self.target_name = target_name

    @abstractmethod
    def predict(
        self,
        features: pd.Series | pd.DataFrame | dict[str, float] | np.ndarray,
    ) -> PredictionResult:
        """Predict mean and optionally uncertainty for one or more samples."""
        raise NotImplementedError

    def predict_mean(
        self,
        features: pd.Series | pd.DataFrame | dict[str, float] | np.ndarray,
    ) -> np.ndarray:
        """Return only the predictive mean."""
        return self.predict(features).mean

    def predict_scalar(
        self,
        features: pd.Series | dict[str, float] | np.ndarray,
    ) -> float:
        """Return a scalar mean prediction for a single sample."""
        result = self.predict(features)
        mean = np.asarray(result.mean)

        if mean.ndim == 0:
            return float(mean)

        if mean.ndim == 1 and mean.shape[0] == 1:
            return float(mean[0])

        if mean.ndim == 2 and mean.shape == (1, 1):
            return float(mean[0, 0])

        raise ValueError(
            f"predict_scalar expected scalar output, got shape {mean.shape}"
        )

    def predict_scalar_with_std(
        self,
        features: pd.Series | dict[str, float] | np.ndarray,
    ) -> tuple[float, float | None]:
        """Return (mean, std) scalars for a single sample. std is None if unavailable."""
        result = self.predict(features)

        mean = np.asarray(result.mean)
        std = None if result.std is None else np.asarray(result.std)

        if mean.ndim == 0:
            mean_out = float(mean)
        elif mean.ndim == 1 and mean.shape[0] == 1:
            mean_out = float(mean[0])
        elif mean.ndim == 2 and mean.shape == (1, 1):
            mean_out = float(mean[0, 0])
        else:
            raise ValueError(
                f"predict_scalar_with_std expected scalar mean, got shape {mean.shape}"
            )

        if std is None:
            std_out = None
        elif std.ndim == 0:
            std_out = float(std)
        elif std.ndim == 1 and std.shape[0] == 1:
            std_out = float(std[0])
        elif std.ndim == 2 and std.shape == (1, 1):
            std_out = float(std[0, 0])
        else:
            raise ValueError(
                f"predict_scalar_with_std expected scalar std, got shape {std.shape}"
            )

        return mean_out, std_out

    def validate_feature_order(self, feature_names: list[str]) -> bool:
        """Return True if feature_names matches the predictor's expected order."""
        return list(feature_names) == self.feature_names