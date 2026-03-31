from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from fusion.model_interface.base_predictor import BasePredictor, PredictionResult


@dataclass
class GPyTorchBundle:
    """GPyTorch model + likelihood bundle."""
    model: torch.nn.Module
    likelihood: torch.nn.Module
    feature_names: list[str]
    target_name: str | None = None
    x_mean: np.ndarray | None = None
    x_std: np.ndarray | None = None
    y_mean: np.ndarray | None = None
    y_std: np.ndarray | None = None
    device: torch.device | None = None
    model_type: str | None = None
    metadata: dict[str, Any] | None = None
    # 90th-percentile predictive std over training data in original output units.
    # Used by blended fusion a_t = clip(sigma_t^2 / sigma_ref^2, 0, 1).
    # None for older bundles that predate this field.
    sigma_ref: float | None = None


class GPyTorchPredictor(BasePredictor):
    """
    Predictor for GPyTorch models with a separate likelihood.

    Prediction: pred = likelihood(model(x)); mean = pred.mean; std = sqrt(pred.variance).
    """

    def __init__(self, bundle: GPyTorchBundle) -> None:
        super().__init__(
            feature_names=bundle.feature_names,
            target_name=bundle.target_name,
        )
        self.bundle = bundle
        self.model = bundle.model
        self.likelihood = bundle.likelihood
        self.device = bundle.device or torch.device("cpu")
        self.model_type = bundle.model_type or "gpytorch"
        self.metadata = bundle.metadata or {}

        self.model.to(self.device)
        self.likelihood.to(self.device)

        self.model.eval()
        self.likelihood.eval()

    def _build_input_array(
        self,
        features: pd.Series | pd.DataFrame | dict[str, float] | np.ndarray,
    ) -> np.ndarray:
        if isinstance(features, pd.DataFrame):
            return features.reindex(columns=self.feature_names).to_numpy(dtype=np.float32)

        if isinstance(features, pd.Series):
            return features.reindex(self.feature_names).to_numpy(dtype=np.float32)[None, :]

        if isinstance(features, dict):
            row = pd.Series(features, dtype=float)
            return row.reindex(self.feature_names).to_numpy(dtype=np.float32)[None, :]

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

    def _predict_distribution(
        self,
        x_tensor: torch.Tensor,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        with torch.no_grad():
            pred = self.likelihood(self.model(x_tensor))

        mean = self._to_numpy(pred.mean)

        std = None
        if hasattr(pred, "variance"):
            var = self._to_numpy(pred.variance)
            std = np.sqrt(np.maximum(var, 0.0))
        elif hasattr(pred, "stddev"):
            std = self._to_numpy(pred.stddev)

        return mean, std

    def predict(
        self,
        features: pd.Series | pd.DataFrame | dict[str, float] | np.ndarray,
    ) -> PredictionResult:
        x = self._build_input_array(features)
        x = self._normalize_x(x)

        x_tensor = torch.tensor(x, dtype=torch.float32, device=self.device)

        mean, std = self._predict_distribution(x_tensor)

        mean = np.asarray(mean, dtype=np.float32)
        if mean.ndim == 0:
            mean = mean.reshape(1)

        mean = self._denormalize_y(mean)

        if std is not None:
            std = np.asarray(std, dtype=np.float32)
            if std.ndim == 0:
                std = std.reshape(1)
            std = self._denormalize_std(std)

        metadata = {
            "model_type": self.model_type,
            **self.metadata,
        }

        return PredictionResult(
            mean=np.asarray(mean),
            std=None if std is None else np.asarray(std),
            metadata=metadata,
        )


def _extract_bundle_payload(payload: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extract the bundle dict from a loaded .pt payload."""
    if isinstance(payload, dict):
        return payload, dict(payload)

    raise TypeError(
        "Expected a dictionary-style saved bundle for GPyTorch models. "
        "Save the model as a dict containing at least 'model' and 'likelihood'."
    )


def _register_fusion_compat_aliases() -> None:
    """Register 'Fusion.*' aliases for .pt files saved before the package was
    renamed from 'Fusion' to 'fusion'. Called once before torch.load."""
    import sys
    import fusion
    import fusion.train_models
    import fusion.train_models.svgp_model
    import fusion.train_models.gp_model
    import fusion.model_interface

    for key in list(sys.modules.keys()):
        if key == "fusion" or key.startswith("fusion."):
            alias = "Fusion" + key[6:]
            if alias not in sys.modules:
                sys.modules[alias] = sys.modules[key]


def load_gpytorch_bundle(
    model_path: str | Path,
    feature_names: list[str] | None = None,
    target_name: str | None = None,
    device: str | torch.device = "cpu",
) -> GPyTorchBundle:
    """
    Load a GPyTorch bundle from a .pt file.

    Expected keys: "model", "likelihood", "feature_names", "target_name",
    "x_mean", "x_std", "y_mean", "y_std", "model_type" ("exact_gp" or "svgp").
    """
    model_path = Path(model_path)
    device_obj = torch.device(device)

    _register_fusion_compat_aliases()
    payload = torch.load(
        model_path,
        map_location=device_obj,
        weights_only=False,
    )
    bundle_payload, meta = _extract_bundle_payload(payload)

    if "model" not in bundle_payload:
        raise ValueError("GPyTorch bundle must contain a 'model' entry.")
    if "likelihood" not in bundle_payload:
        raise ValueError("GPyTorch bundle must contain a 'likelihood' entry.")

    model = bundle_payload["model"]
    likelihood = bundle_payload["likelihood"]

    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"Loaded 'model' is not a torch.nn.Module, got {type(model)}")
    if not isinstance(likelihood, torch.nn.Module):
        raise TypeError(
            f"Loaded 'likelihood' is not a torch.nn.Module, got {type(likelihood)}"
        )

    model = model.to(device_obj)
    likelihood = likelihood.to(device_obj)
    model.eval()
    likelihood.eval()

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
    sigma_ref_raw = meta.get("sigma_ref", None)
    sigma_ref = float(sigma_ref_raw) if sigma_ref_raw is not None else None

    if x_mean is not None:
        x_mean = np.asarray(x_mean, dtype=np.float32)
    if x_std is not None:
        x_std = np.asarray(x_std, dtype=np.float32)
    if y_mean is not None:
        y_mean = np.asarray(y_mean, dtype=np.float32)
    if y_std is not None:
        y_std = np.asarray(y_std, dtype=np.float32)

    model_type = meta.get("model_type", "gpytorch")

    metadata = {
        k: v
        for k, v in meta.items()
        if k not in {
            "model",
            "likelihood",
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
            "model_type",
            "sigma_ref",
        }
    }

    return GPyTorchBundle(
        model=model,
        likelihood=likelihood,
        feature_names=list(feature_names_out),
        target_name=target_name_out,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        device=device_obj,
        model_type=model_type,
        metadata=metadata,
        sigma_ref=sigma_ref,
    )


def make_gpytorch_predictor(
    model_path: str | Path,
    feature_names: list[str] | None = None,
    target_name: str | None = None,
    device: str | torch.device = "cpu",
) -> GPyTorchPredictor:
    """Load a .pt bundle and return a ready-to-use GPyTorchPredictor."""
    bundle = load_gpytorch_bundle(
        model_path=model_path,
        feature_names=feature_names,
        target_name=target_name,
        device=device,
    )
    return GPyTorchPredictor(bundle)


__all__ = [
    "GPyTorchBundle",
    "GPyTorchPredictor",
    "load_gpytorch_bundle",
    "make_gpytorch_predictor",
]