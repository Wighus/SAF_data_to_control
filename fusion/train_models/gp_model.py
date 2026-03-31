from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import gpytorch
import numpy as np
import torch


@dataclass
class KernelSpec:
    """
    Kernel configuration for Exact GP.

    base_kernel: one of "rbf", "matern12", "matern32", "matern52".
    use_scale_kernel: wrap base kernel in ScaleKernel.
    use_white_noise_kernel: observation noise is handled by the likelihood;
        this flag is descriptive only.
    ard_num_dims: if None, infer from X_train.shape[1].
    """
    base_kernel: str = "rbf"
    use_scale_kernel: bool = True
    use_white_noise_kernel: bool = True
    ard_num_dims: int | None = None


class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.GaussianLikelihood,
        kernel_spec: KernelSpec,
    ) -> None:
        super().__init__(train_x, train_y, likelihood)

        ard_num_dims = kernel_spec.ard_num_dims or train_x.shape[1]

        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = self._build_kernel(
            base_kernel=kernel_spec.base_kernel,
            use_scale_kernel=kernel_spec.use_scale_kernel,
            ard_num_dims=ard_num_dims,
        )

    @staticmethod
    def _build_kernel(
        base_kernel: str,
        use_scale_kernel: bool,
        ard_num_dims: int,
    ) -> gpytorch.kernels.Kernel:
        base_kernel = base_kernel.lower().strip()

        if base_kernel == "rbf":
            kernel: gpytorch.kernels.Kernel = gpytorch.kernels.RBFKernel(
                ard_num_dims=ard_num_dims
            )
        elif base_kernel == "matern12":
            kernel = gpytorch.kernels.MaternKernel(
                nu=0.5,
                ard_num_dims=ard_num_dims,
            )
        elif base_kernel == "matern32":
            kernel = gpytorch.kernels.MaternKernel(
                nu=1.5,
                ard_num_dims=ard_num_dims,
            )
        elif base_kernel == "matern52":
            kernel = gpytorch.kernels.MaternKernel(
                nu=2.5,
                ard_num_dims=ard_num_dims,
            )
        else:
            raise ValueError(
                f"Unsupported base_kernel='{base_kernel}'. "
                f"Use 'rbf', 'matern12', 'matern32', or 'matern52'."
            )

        if use_scale_kernel:
            kernel = gpytorch.kernels.ScaleKernel(kernel)

        return kernel

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def _to_tensor(x: np.ndarray | torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype)
    return torch.tensor(x, dtype=dtype)


def make_gp(
    train_x: np.ndarray | torch.Tensor,
    train_y: np.ndarray | torch.Tensor,
    kernel_spec: KernelSpec | None = None,
    noise: float = 1e-3,
) -> tuple[ExactGPModel, gpytorch.likelihoods.GaussianLikelihood]:
    """
    Create an Exact GP model and Gaussian likelihood.
    """
    kernel_spec = kernel_spec or KernelSpec()

    train_x_t = _to_tensor(train_x)
    train_y_t = _to_tensor(train_y).reshape(-1)

    likelihood = gpytorch.likelihoods.GaussianLikelihood()
    likelihood.noise = noise

    model = ExactGPModel(
        train_x=train_x_t,
        train_y=train_y_t,
        likelihood=likelihood,
        kernel_spec=kernel_spec,
    )
    return model, likelihood


def train_gp(
    model: ExactGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    train_x: np.ndarray | torch.Tensor,
    train_y: np.ndarray | torch.Tensor,
    learning_rate: float = 0.1,
    training_iter: int = 200,
    verbose: bool = True,
) -> dict[str, list[float]]:
    """
    Train Exact GP by maximizing exact marginal log likelihood.
    """
    train_x_t = _to_tensor(train_x)
    train_y_t = _to_tensor(train_y).reshape(-1)

    model.train()
    likelihood.train()

    # Update model with the training data passed to this function.
    model.set_train_data(inputs=train_x_t, targets=train_y_t, strict=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)

    history: dict[str, list[float]] = {"loss": []}

    for i in range(training_iter):
        optimizer.zero_grad()
        output = model(train_x_t)
        loss = -mll(output, train_y_t)
        loss.backward()
        optimizer.step()

        loss_value = float(loss.item())
        history["loss"].append(loss_value)

        if verbose and ((i + 1) % 10 == 0 or i == 0 or i == training_iter - 1):
            print(f"[train_gp] iter={i+1}/{training_iter} loss={loss_value:.6f}")

    model.eval()
    likelihood.eval()
    return history


@torch.no_grad()
def predict_gp(
    model: ExactGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    test_x: np.ndarray | torch.Tensor,
    return_std: bool = True,
    return_confidence_region: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, tuple[np.ndarray, np.ndarray] | None]:
    """
    Predict with Exact GP. Returns mean, std, confidence_region.
    """
    model.eval()
    likelihood.eval()

    test_x_t = _to_tensor(test_x)

    with gpytorch.settings.fast_pred_var():
        pred = likelihood(model(test_x_t))

    mean = pred.mean.detach().cpu().numpy()

    std = None
    if return_std:
        if hasattr(pred, "variance"):
            std = torch.sqrt(torch.clamp(pred.variance, min=0.0)).detach().cpu().numpy()
        elif hasattr(pred, "stddev"):
            std = pred.stddev.detach().cpu().numpy()

    conf = None
    if return_confidence_region:
        lower, upper = pred.confidence_region()
        conf = (
            lower.detach().cpu().numpy(),
            upper.detach().cpu().numpy(),
        )

    return mean, std, conf


def save_gp_bundle(
    path: str | Path,
    model: ExactGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    feature_names: list[str],
    target_name: str,
    x_mean: np.ndarray | list[float] | None = None,
    x_std: np.ndarray | list[float] | None = None,
    y_mean: np.ndarray | list[float] | float | None = None,
    y_std: np.ndarray | list[float] | float | None = None,
    metadata: Optional[dict[str, Any]] = None,
) -> None:
    """
    Save a bundle compatible with fusion/model_interface/gpytorch_predictor.py.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": model.cpu(),
        "likelihood": likelihood.cpu(),
        "feature_names": list(feature_names),
        "target_name": target_name,
        "model_type": "exact_gp",
        "x_mean": None if x_mean is None else np.asarray(x_mean, dtype=np.float32),
        "x_std": None if x_std is None else np.asarray(x_std, dtype=np.float32),
        "y_mean": None if y_mean is None else np.asarray(y_mean, dtype=np.float32),
        "y_std": None if y_std is None else np.asarray(y_std, dtype=np.float32),
        "metadata": metadata or {},
    }

    torch.save(bundle, out_path)


def load_gp_bundle(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """
    Load a previously saved Exact GP bundle.
    """
    return torch.load(Path(path), map_location=map_location)


def fit_gp_bundle(
    train_x: np.ndarray | torch.Tensor,
    train_y: np.ndarray | torch.Tensor,
    feature_names: list[str],
    target_name: str,
    kernel_spec: KernelSpec | None = None,
    noise: float = 1e-3,
    learning_rate: float = 0.1,
    training_iter: int = 200,
    x_mean: np.ndarray | list[float] | None = None,
    x_std: np.ndarray | list[float] | None = None,
    y_mean: np.ndarray | list[float] | float | None = None,
    y_std: np.ndarray | list[float] | float | None = None,
    metadata: Optional[dict[str, Any]] = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """
    Create, train, and return a full bundle dictionary.
    """
    model, likelihood = make_gp(
        train_x=train_x,
        train_y=train_y,
        kernel_spec=kernel_spec,
        noise=noise,
    )

    history = train_gp(
        model=model,
        likelihood=likelihood,
        train_x=train_x,
        train_y=train_y,
        learning_rate=learning_rate,
        training_iter=training_iter,
        verbose=verbose,
    )

    bundle = {
        "model": model.cpu(),
        "likelihood": likelihood.cpu(),
        "feature_names": list(feature_names),
        "target_name": target_name,
        "model_type": "exact_gp",
        "x_mean": None if x_mean is None else np.asarray(x_mean, dtype=np.float32),
        "x_std": None if x_std is None else np.asarray(x_std, dtype=np.float32),
        "y_mean": None if y_mean is None else np.asarray(y_mean, dtype=np.float32),
        "y_std": None if y_std is None else np.asarray(y_std, dtype=np.float32),
        "metadata": metadata or {},
        "training_history": history,
    }
    return bundle