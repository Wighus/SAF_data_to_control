from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fusion.model_interface.base_predictor import BasePredictor, PredictionResult


@dataclass
class SklearnModelBundle:
    """sklearn-compatible predictor bundle with metadata."""
    model: Any
    feature_names: list[str]
    target_name: str | None = None
    x_scaler: Any | None = None
    y_scaler: Any | None = None
    metadata: dict[str, Any] | None = None


class SklearnPredictor(BasePredictor):
    """
    Predictor wrapper for sklearn-like models.

    Supports GaussianProcessRegressor, plain regressors,
    and optional X/y scaling.
    """

    def __init__(self, bundle: SklearnModelBundle) -> None:
        super().__init__(
            feature_names=bundle.feature_names,
            target_name=bundle.target_name,
        )
        self.bundle = bundle
        self.model = bundle.model
        self.x_scaler = bundle.x_scaler
        self.y_scaler = bundle.y_scaler
        self.metadata = bundle.metadata or {}

    def _build_input_array(
        self,
        features: pd.Series | pd.DataFrame | dict[str, float] | np.ndarray,
    ) -> np.ndarray:
        if isinstance(features, pd.DataFrame):
            return features.reindex(columns=self.feature_names).to_numpy(dtype=np.float64)

        if isinstance(features, pd.Series):
            return features.reindex(self.feature_names).to_numpy(dtype=np.float64)[None, :]

        if isinstance(features, dict):
            row = pd.Series(features, dtype=float)
            return row.reindex(self.feature_names).to_numpy(dtype=np.float64)[None, :]

        if isinstance(features, np.ndarray):
            x = np.asarray(features, dtype=np.float64)
            if x.ndim == 1:
                x = x[None, :]
            return x

        raise TypeError(
            "features must be a pandas Series, DataFrame, dict, or NumPy array"
        )

    def _transform_x(self, x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(x, nan=0.0)

        if self.x_scaler is not None:
            x = self.x_scaler.transform(x)

        return x

    def _inverse_transform_y(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y)

        if y.ndim == 1:
            y_2d = y.reshape(-1, 1)
        else:
            y_2d = y

        if self.y_scaler is not None:
            y_out = self.y_scaler.inverse_transform(y_2d)
        else:
            y_out = y_2d

        if y_out.shape[1] == 1:
            return y_out[:, 0]

        return y_out

    def _inverse_transform_std(self, std: np.ndarray | None) -> np.ndarray | None:
        if std is None:
            return None

        std = np.asarray(std, dtype=np.float64)

        if self.y_scaler is None:
            return std

        if hasattr(self.y_scaler, "scale_"):
            scale = np.asarray(self.y_scaler.scale_, dtype=np.float64)
            if scale.size == 1:
                return std * float(scale[0])

        return std

    def predict(
        self,
        features: pd.Series | pd.DataFrame | dict[str, float] | np.ndarray,
    ) -> PredictionResult:
        x = self._build_input_array(features)
        x_in = self._transform_x(x)

        try:
            mean, std = self.model.predict(x_in, return_std=True)
        except TypeError:
            mean = self.model.predict(x_in)
            std = None

        mean = self._inverse_transform_y(mean)
        std = self._inverse_transform_std(std)

        return PredictionResult(
            mean=np.asarray(mean),
            std=None if std is None else np.asarray(std),
            metadata=self.metadata,
        )


def _extract_bundle_fields(payload: Any) -> SklearnModelBundle:
    """Parse a loaded sklearn bundle dict into a SklearnModelBundle."""
    if isinstance(payload, dict):
        model = payload.get("model", None)
        if model is None:
            raise ValueError("Dictionary bundle must contain a 'model' key.")

        feature_names = (
            payload.get("feature_names")
            or payload.get("X_cols")
            or payload.get("input_features")
        )
        if feature_names is None:
            raise ValueError(
                "Could not determine feature names from bundle. "
                "Expected one of: 'feature_names', 'X_cols', 'input_features'."
            )

        target_name = (
            payload.get("target_name")
            or payload.get("y_col")
            or payload.get("output_name")
        )

        x_scaler = payload.get("X_scaler")
        y_scaler = payload.get("y_scaler")

        meta = {
            k: v
            for k, v in payload.items()
            if k not in {
                "model",
                "feature_names",
                "X_cols",
                "input_features",
                "target_name",
                "y_col",
                "output_name",
                "X_scaler",
                "y_scaler",
            }
        }

        return SklearnModelBundle(
            model=model,
            feature_names=list(feature_names),
            target_name=target_name,
            x_scaler=x_scaler,
            y_scaler=y_scaler,
            metadata=meta,
        )

    raise ValueError(
        "Loaded object is not a recognized sklearn bundle dict. "
        "Use load_sklearn_bundle(..., feature_names=[...]) for plain estimators."
    )


def load_sklearn_bundle(
    path: str | Path,
    feature_names: list[str] | None = None,
    target_name: str | None = None,
    x_scaler: Any | None = None,
    y_scaler: Any | None = None,
) -> SklearnModelBundle:
    """Load an sklearn model or bundle from a .joblib file."""
    path = Path(path)
    payload = joblib.load(path)

    if isinstance(payload, dict):
        bundle = _extract_bundle_fields(payload)

        if feature_names is not None:
            bundle.feature_names = list(feature_names)
        if target_name is not None:
            bundle.target_name = target_name
        if x_scaler is not None:
            bundle.x_scaler = x_scaler
        if y_scaler is not None:
            bundle.y_scaler = y_scaler

        return bundle

    if feature_names is None:
        raise ValueError(
            "The loaded file contains a plain estimator, not a dict bundle. "
            "This requires feature_names explicitly."
        )

    return SklearnModelBundle(
        model=payload,
        feature_names=list(feature_names),
        target_name=target_name,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
        metadata={"source_path": str(path)},
    )


def make_sklearn_predictor(
    path: str | Path,
    feature_names: list[str] | None = None,
    target_name: str | None = None,
    x_scaler: Any | None = None,
    y_scaler: Any | None = None,
) -> SklearnPredictor:
    """Load a .joblib bundle and return a ready-to-use SklearnPredictor."""
    bundle = load_sklearn_bundle(
        path=path,
        feature_names=feature_names,
        target_name=target_name,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
    )
    return SklearnPredictor(bundle)


__all__ = [
    "SklearnModelBundle",
    "SklearnPredictor",
    "load_sklearn_bundle",
    "make_sklearn_predictor",
]