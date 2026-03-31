from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import numpy as np
import pandas as pd


@dataclass
class TorchModelBundle:
    """
    Container for a trained PyTorch model and its metadata.

    model:
        The loaded PyTorch model in eval mode.

    feature_names:
        Ordered list of input feature names expected by the model.

    target_name:
        Name of the predicted variable.

    x_mean / x_std:
        Optional input normalization arrays.

    y_mean / y_std:
        Optional output normalization scalars/arrays.

    device:
        Device used for inference.
    """
    model: torch.nn.Module
    feature_names: list[str]
    target_name: str | None
    x_mean: np.ndarray | None
    x_std: np.ndarray | None
    y_mean: np.ndarray | None
    y_std: np.ndarray | None
    device: torch.device


class TorchModelPredictor:
    """
    Simple inference wrapper around a PyTorch model bundle.
    """

    def __init__(self, bundle: TorchModelBundle) -> None:
        self.bundle = bundle
        self.model = bundle.model
        self.device = bundle.device
        self.feature_names = bundle.feature_names

    def _build_input_array(self, features: pd.Series | dict[str, float] | pd.DataFrame) -> np.ndarray:
        """
        Convert input features into a 2D NumPy array with the exact feature order
        expected by the model.
        """
        if isinstance(features, pd.DataFrame):
            x = features.reindex(columns=self.feature_names).to_numpy(dtype=np.float32)
            return x

        if isinstance(features, pd.Series):
            x = features.reindex(self.feature_names).to_numpy(dtype=np.float32)[None, :]
            return x

        if isinstance(features, dict):
            row = pd.Series(features, dtype=float)
            x = row.reindex(self.feature_names).to_numpy(dtype=np.float32)[None, :]
            return x

        raise TypeError(
            "[ERROR]features must be a pandas Series, pandas DataFrame, or dict[str, float]"
        )

    def _normalize_x(self, x: np.ndarray) -> np.ndarray:
        if self.bundle.x_mean is None or self.bundle.x_std is None:
            return x

        x_std = np.where(self.bundle.x_std == 0.0, 1.0, self.bundle.x_std)
        return (x - self.bundle.x_mean) / x_std

    def _denormalize_y(self, y: np.ndarray) -> np.ndarray:
        if self.bundle.y_mean is None or self.bundle.y_std is None:
            return y

        return y * self.bundle.y_std + self.bundle.y_mean

    def predict(self, features: pd.Series | dict[str, float] | pd.DataFrame) -> np.ndarray:
        """
        Return model predictions as a NumPy array.
        """
        x = self._build_input_array(features)
        x = np.nan_to_num(x, nan=0.0)

        x = self._normalize_x(x)

        x_tensor = torch.tensor(x, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            y = self.model(x_tensor)

        if isinstance(y, tuple):
            y = y[0]

        y_np = y.detach().cpu().numpy()
        y_np = self._denormalize_y(y_np)

        return y_np

    def predict_scalar(self, features: pd.Series | dict[str, float]) -> float:
        """
        Convenience method for single-output models.
        """
        y = self.predict(features)

        if y.ndim == 2 and y.shape[0] == 1 and y.shape[1] == 1:
            return float(y[0, 0])

        if y.ndim == 1 and y.shape[0] == 1:
            return float(y[0])

        raise ValueError(
            f"[ERROR]predict_scalar expected a single scalar output, got shape {y.shape}"
        )


def _extract_state_dict_and_meta(payload: Any) -> tuple[Any, dict[str, Any]]:
    """
    Handle different .pt save formats.

    Supported cases:
    1. torch.save(model)
    2. torch.save({
           'model': model,
           'feature_names': ...,
           ...
       })
    3. torch.save({
           'state_dict': ...,
           'feature_names': ...,
           ...
       })
       In case 3, the caller must provide a model_class.
    """
    if isinstance(payload, dict):
        meta = dict(payload)

        if "model" in payload:
            return payload["model"], meta

        if "state_dict" in payload:
            return payload["state_dict"], meta

        return payload, meta

    return payload, {}


def load_torch_model_bundle(
    model_path: str | Path,
    model_class: type[torch.nn.Module] | None = None,
    model_kwargs: dict[str, Any] | None = None,
    feature_names: list[str] | None = None,
    target_name: str | None = None,
    device: str | torch.device = "cpu",
) -> TorchModelBundle:
    """
    Load a PyTorch model bundle from a .pt file.

    Parameters
    ----------
    model_path:
        Path to .pt file.

    model_class:
        Required only if the .pt file stores a state_dict rather than a full model.

    model_kwargs:
        Keyword args used to instantiate model_class when loading a state_dict.

    feature_names:
        Optional manual override if not stored in the .pt file.

    target_name:
        Optional manual override for target name.

    device:
        'cpu', 'cuda', etc.
    """
    model_path = Path(model_path)
    device = torch.device(device)
    model_kwargs = model_kwargs or {}

    payload = torch.load(model_path, map_location=device)
    model_or_state, meta = _extract_state_dict_and_meta(payload)

    # Case 1: full model object saved directly
    if isinstance(model_or_state, torch.nn.Module):
        model = model_or_state.to(device)
        model.eval()

    # Case 2: state_dict was saved
    elif isinstance(model_or_state, dict):
        if model_class is None:
            raise ValueError(
                "The .pt file appears to contain a state_dict. "
                "You must provide model_class and possibly model_kwargs."
            )

        model = model_class(**model_kwargs).to(device)
        model.load_state_dict(model_or_state)
        model.eval()

    else:
        raise TypeError(
            f"Unsupported object in model file: {type(model_or_state)}"
        )

    feature_names_out = (
        feature_names
        or meta.get("feature_names")
        or meta.get("X_cols")
        or meta.get("input_features")
    )

    if feature_names_out is None:
        raise ValueError(
            "Could not determine feature_names. Provide them explicitly or store "
            "them in the .pt file under 'feature_names', 'X_cols', or 'input_features'."
        )

    target_name_out = (
        target_name
        or meta.get("target_name")
        or meta.get("y_col")
        or meta.get("output_name")
    )

    x_mean = meta.get("x_mean")
    x_std = meta.get("x_std")
    y_mean = meta.get("y_mean")
    y_std = meta.get("y_std")

    if x_mean is not None:
        x_mean = np.asarray(x_mean, dtype=np.float32)
    if x_std is not None:
        x_std = np.asarray(x_std, dtype=np.float32)
    if y_mean is not None:
        y_mean = np.asarray(y_mean, dtype=np.float32)
    if y_std is not None:
        y_std = np.asarray(y_std, dtype=np.float32)

    return TorchModelBundle(
        model=model,
        feature_names=list(feature_names_out),
        target_name=target_name_out,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        device=device,
    )


def make_predictor(
    model_path: str | Path,
    model_class: type[torch.nn.Module] | None = None,
    model_kwargs: dict[str, Any] | None = None,
    feature_names: list[str] | None = None,
    target_name: str | None = None,
    device: str | torch.device = "cpu",
) -> TorchModelPredictor:
    """
    Convenience function: load bundle and return predictor.
    """
    bundle = load_torch_model_bundle(
        model_path=model_path,
        model_class=model_class,
        model_kwargs=model_kwargs,
        feature_names=feature_names,
        target_name=target_name,
        device=device,
    )
    return TorchModelPredictor(bundle)