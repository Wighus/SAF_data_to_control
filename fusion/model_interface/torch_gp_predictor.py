from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from fusion.model_interface.base_predictor import BasePredictor, PredictionResult


@dataclass
class TorchGPBundle:
    """
    Bundle for a torch-based GP or Bayesian model.

    model: loaded torch model in eval mode.
    feature_names: ordered input feature names expected by the model.
    target_name: predicted target name (optional).
    x_mean / x_std: input normalization parameters (optional).
    y_mean / y_std: output normalization parameters (optional).
    device: torch device used for inference.
    metadata: optional extra metadata.
    """
    model: torch.nn.Module
    feature_names: list[str]
    target_name: str | None = None
    x_mean: np.ndarray | None = None
    x_std: np.ndarray | None = None
    y_mean: np.ndarray | None = None
    y_std: np.ndarray | None = None
    device: torch.device | None = None
    metadata: dict[str, Any] | None = None


class TorchGPPredictor(BasePredictor):
    """
    Predictor wrapper for torch-based GP or probabilistic models.

    Supports these output styles:
    1. model(x) -> tensor (mean only)
    2. model(x) -> (mean, std)
    3. model(x) -> dict with keys "mean"/"std"/"variance"
    4. gpytorch-style object with .mean/.variance/.stddev

    std is None if the model does not provide uncertainty.
    """

    def __init__(self, bundle: TorchGPBundle) -> None:
        super().__init__(
            feature_names=bundle.feature_names,
            target_name=bundle.target_name,
        )
        self.bundle = bundle
        self.model = bundle.model
        self.device = bundle.device or torch.device("cpu")
        self.metadata = bundle.metadata or {}

        self.model.to(self.device)
        self.model.eval()

    def _build_input_array(
        self,
        features: pd.Series | pd.DataFrame | dict[str, float] | np.ndarray,
    ) -> np.ndarray:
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

        if isinstance(features, np.ndarray):
            x = np.asarray(features, dtype=np.float32)
            if x.ndim == 1:
                x = x[None, :]
            return x

        raise TypeError(
            "features must be a pandas Series, DataFrame, dict, or NumPy array"
        )

    def _normalize_x(self, x: np.ndarray) -> np.ndarray:
        x = np.nan_to_num(x, nan=0.0)

        if self.bundle.x_mean is None or self.bundle.x_std is None:
            return x

        x_std = np.where(self.bundle.x_std == 0.0, 1.0, self.bundle.x_std)
        return (x - self.bundle.x_mean) / x_std

    def _denormalize_y(self, y: np.ndarray) -> np.ndarray:
        if self.bundle.y_mean is None or self.bundle.y_std is None:
            return y

        return y * self.bundle.y_std + self.bundle.y_mean

    def _denormalize_std(self, std: np.ndarray | None) -> np.ndarray | None:
        if std is None:
            return None

        if self.bundle.y_std is None:
            return std

        y_std = np.asarray(self.bundle.y_std, dtype=np.float32)
        if y_std.size == 1:
            return std * float(y_std.reshape(-1)[0])

        return std * y_std

    @staticmethod
    def _to_numpy(x: Any) -> np.ndarray:
        if isinstance(x, np.ndarray):
            return x
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def _extract_prediction(self, output: Any) -> tuple[np.ndarray, np.ndarray | None]:
        """Extract (mean, std) from the model output. std is None if not available."""
        # Plain tensor -> mean only
        if torch.is_tensor(output):
            mean = self._to_numpy(output)
            return mean, None

        # Tuple/list -> (mean, std)
        if isinstance(output, (tuple, list)):
            if len(output) == 2:
                mean = self._to_numpy(output[0])
                std = self._to_numpy(output[1]) if output[1] is not None else None
                return mean, std

            if len(output) == 1:
                mean = self._to_numpy(output[0])
                return mean, None

        # Dict output
        if isinstance(output, dict):
            mean = None
            std = None

            for key in ("mean", "mu", "prediction", "pred"):
                if key in output:
                    mean = self._to_numpy(output[key])
                    break

            for key in ("std", "sigma", "stddev"):
                if key in output:
                    std = self._to_numpy(output[key])
                    break

            if std is None and "variance" in output:
                variance = self._to_numpy(output["variance"])
                std = np.sqrt(np.maximum(variance, 0.0))

            if mean is None:
                raise ValueError("Could not find predictive mean in dict output.")

            return mean, std

        # gpytorch-like output object
        if hasattr(output, "mean"):
            mean = self._to_numpy(output.mean)

            if hasattr(output, "stddev"):
                std = self._to_numpy(output.stddev)
                return mean, std

            if hasattr(output, "variance"):
                variance = self._to_numpy(output.variance)
                std = np.sqrt(np.maximum(variance, 0.0))
                return mean, std

            return mean, None

        raise TypeError(
            f"Unsupported model output type: {type(output)}"
        )

    def predict(
        self,
        features: pd.Series | pd.DataFrame | dict[str, float] | np.ndarray,
    ) -> PredictionResult:
        x = self._build_input_array(features)
        x = self._normalize_x(x)

        x_tensor = torch.tensor(x, dtype=torch.float32, device=self.device)

        with torch.no_grad():
            output = self.model(x_tensor)

        mean, std = self._extract_prediction(output)

        mean = np.asarray(mean, dtype=np.float32)
        if mean.ndim == 0:
            mean = mean.reshape(1)

        mean = self._denormalize_y(mean)

        if std is not None:
            std = np.asarray(std, dtype=np.float32)
            if std.ndim == 0:
                std = std.reshape(1)
            std = self._denormalize_std(std)

        return PredictionResult(
            mean=np.asarray(mean),
            std=None if std is None else np.asarray(std),
            metadata=self.metadata,
        )


def _extract_payload_meta(payload: Any) -> tuple[Any, dict[str, Any]]:
    """Extract model and metadata from a loaded .pt payload.

    Handles: raw model, dict with "model" key, dict with "state_dict" key.
    For state_dict format the caller must supply model_class.
    """
    if isinstance(payload, dict):
        meta = dict(payload)

        if "model" in payload:
            return payload["model"], meta

        if "state_dict" in payload:
            return payload["state_dict"], meta

        return payload, meta

    return payload, {}


def load_torch_gp_bundle(
    model_path: str | Path,
    model_class: type[torch.nn.Module] | None = None,
    model_kwargs: dict[str, Any] | None = None,
    feature_names: list[str] | None = None,
    target_name: str | None = None,
    device: str | torch.device = "cpu",
) -> TorchGPBundle:
    """
    Load a torch-based GP/probabilistic model bundle from a .pt file.

    model_class: required if the file stores a state_dict, not a full model.
    model_kwargs: passed to model_class when constructing from state_dict.
    feature_names: override if not stored in the file.
    target_name: override if not stored in the file.
    device: torch device string or object.
    """
    model_path = Path(model_path)
    device_obj = torch.device(device)
    model_kwargs = model_kwargs or {}

    payload = torch.load(model_path, map_location=device_obj)
    model_or_state, meta = _extract_payload_meta(payload)

    # Full model saved
    if isinstance(model_or_state, torch.nn.Module):
        model = model_or_state.to(device_obj)
        model.eval()

    # state_dict saved
    elif isinstance(model_or_state, dict):
        if model_class is None:
            raise ValueError(
                "The .pt file appears to contain a state_dict. "
                "You must provide model_class and possibly model_kwargs."
            )

        model = model_class(**model_kwargs).to(device_obj)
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
            "Could not determine feature_names. Provide them explicitly or store them "
            "in the model file under 'feature_names', 'X_cols', or 'input_features'."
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

    metadata = {
        k: v
        for k, v in meta.items()
        if k not in {
            "model",
            "state_dict",
            "feature_names",
            "X_cols",
            "input_features",
            "target_name",
            "y_col",
            "output_name",
            "x_mean",
            "x_std",
            "y_mean",
            "y_std",
        }
    }

    return TorchGPBundle(
        model=model,
        feature_names=list(feature_names_out),
        target_name=target_name_out,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        device=device_obj,
        metadata=metadata,
    )


def make_torch_gp_predictor(
    model_path: str | Path,
    model_class: type[torch.nn.Module] | None = None,
    model_kwargs: dict[str, Any] | None = None,
    feature_names: list[str] | None = None,
    target_name: str | None = None,
    device: str | torch.device = "cpu",
) -> TorchGPPredictor:
    """Load a .pt bundle and return a ready-to-use TorchGPPredictor."""
    bundle = load_torch_gp_bundle(
        model_path=model_path,
        model_class=model_class,
        model_kwargs=model_kwargs,
        feature_names=feature_names,
        target_name=target_name,
        device=device,
    )
    return TorchGPPredictor(bundle)