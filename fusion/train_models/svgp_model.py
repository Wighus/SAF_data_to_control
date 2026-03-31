from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gpytorch
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, r2_score
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------
# Device helper
# ---------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------
# Kernel specification
# ---------------------------------------------------------------------
@dataclass
class KernelSpec:
    """
    Kernel specification for SVGP.

    name: one of "rbf", "matern32", "matern52", "linear".
    ard: use Automatic Relevance Determination.
    add: optional kernel to add (creates an additive kernel).
    """
    name: str
    ard: bool = True
    add: Optional["KernelSpec"] = None


def _build_kernel(spec: KernelSpec, input_dim: int) -> gpytorch.kernels.Kernel:
    """
    Recursively build a GPyTorch kernel from KernelSpec.
    """
    if spec.name == "rbf":
        base = gpytorch.kernels.RBFKernel(
            ard_num_dims=input_dim if spec.ard else None
        )
    elif spec.name == "matern32":
        base = gpytorch.kernels.MaternKernel(
            nu=1.5,
            ard_num_dims=input_dim if spec.ard else None,
        )
    elif spec.name == "matern52":
        base = gpytorch.kernels.MaternKernel(
            nu=2.5,
            ard_num_dims=input_dim if spec.ard else None,
        )
    elif spec.name == "linear":
        # Note: LinearKernel in gpytorch does not use ard_num_dims in the same
        # way as RBF/Matern, but keeping this simple is fine for now.
        base = gpytorch.kernels.LinearKernel()
    else:
        raise ValueError(f"Unknown kernel type: {spec.name}")

    kernel = gpytorch.kernels.ScaleKernel(base)

    if spec.add is not None:
        kernel = kernel + _build_kernel(spec.add, input_dim)

    return kernel


# ---------------------------------------------------------------------
# SVGP Model
# ---------------------------------------------------------------------
class SVGPModel(gpytorch.models.ApproximateGP):
    """
    Sparse Variational Gaussian Process model.
    """

    def __init__(
        self,
        inducing_points: torch.Tensor,
        kernel_spec: KernelSpec,
    ) -> None:
        variational_dist = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.size(0)
        )

        variational_strategy = gpytorch.variational.VariationalStrategy(
            self,
            inducing_points,
            variational_dist,
            learn_inducing_locations=True,
        )

        super().__init__(variational_strategy)

        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = _build_kernel(
            kernel_spec, input_dim=inducing_points.size(1)
        )

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, covar)


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def _to_tensor(x: np.ndarray | torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype)
    return torch.tensor(x, dtype=dtype)


# ---------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------
def make_svgp(
    X_train: np.ndarray | torch.Tensor,
    num_inducing: int,
    kernel_spec: KernelSpec,
    device: torch.device | None = None,
    random_state: int | None = None,
) -> Tuple[SVGPModel, gpytorch.likelihoods.GaussianLikelihood]:
    """
    Create an SVGP model with inducing points sampled from training data.
    """
    device = DEVICE if device is None else device

    X_train_t = _to_tensor(X_train).to(device)

    rng = np.random.default_rng(random_state)
    n = len(X_train_t)
    m = min(num_inducing, n)
    idx = rng.choice(n, size=m, replace=False)
    Z = X_train_t[idx].clone()

    model = SVGPModel(Z, kernel_spec).to(device)
    likelihood = gpytorch.likelihoods.GaussianLikelihood().to(device)

    return model, likelihood


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------
def train_svgp(
    model: SVGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    X_train: np.ndarray | torch.Tensor,
    y_train: np.ndarray | torch.Tensor,
    X_val: Optional[np.ndarray | torch.Tensor] = None,
    y_val: Optional[np.ndarray | torch.Tensor] = None,
    *,
    epochs: int = 50,
    lr: float = 3e-3,
    batch_size: int = 512,
    eval_batch_size: int = 4096,
    early_stopping_patience: Optional[int] = 10,
    verbose: bool = True,
) -> Dict[str, List[float]]:
    """
    Train an SVGP using the Variational ELBO.
    """
    device = next(model.parameters()).device

    X_train_t = _to_tensor(X_train).to(device)
    y_train_t = _to_tensor(y_train).view(-1).to(device)

    X_val_t = None
    y_val_t = None
    if X_val is not None and y_val is not None:
        X_val_t = _to_tensor(X_val).to(device)
        y_val_t = _to_tensor(y_val).view(-1).to(device)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=batch_size,
        shuffle=True,
    )

    mll = gpytorch.mlls.VariationalELBO(
        likelihood,
        model,
        num_data=len(X_train_t),
    )

    optimizer = torch.optim.Adam(
        [{"params": model.parameters()}, {"params": likelihood.parameters()}],
        lr=lr,
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_mae": [],
        "val_r2": [],
    }

    best_mae = float("inf")
    patience = early_stopping_patience

    # Raise Cholesky jitter to 1e-3; the default 1e-6 is too tight for float32
    # during early training when the inducing-point kernel matrix is ill-conditioned.
    chol_ctx = gpytorch.settings.cholesky_jitter(1e-3)
    chol_ctx.__enter__()

    for ep in range(1, epochs + 1):
        model.train()
        likelihood.train()

        total_loss = 0.0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = -mll(model(xb), yb)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(xb)

        train_loss = total_loss / len(X_train_t)
        history["train_loss"].append(train_loss)

        if X_val_t is not None and y_val_t is not None:
            mean, _ = predict_svgp(
                model=model,
                likelihood=likelihood,
                X=X_val_t,
                batch_size=eval_batch_size,
            )

            mae = mean_absolute_error(y_val_t.detach().cpu().numpy(), mean.detach().cpu().numpy())
            r2 = r2_score(y_val_t.detach().cpu().numpy(), mean.detach().cpu().numpy())

            history["val_mae"].append(float(mae))
            history["val_r2"].append(float(r2))

            if verbose:
                print(
                    f"[SVGP] epoch {ep:03d}/{epochs} | "
                    f"loss={train_loss:.4f} | val_MAE={mae:.4f} | val_R2={r2:.4f}"
                )

            if mae < best_mae:
                best_mae = mae
                patience = early_stopping_patience
            else:
                if patience is not None:
                    patience -= 1
                    if patience <= 0:
                        if verbose:
                            print("[SVGP] early stopping")
                        break
        else:
            if verbose:
                print(f"[SVGP] epoch {ep:03d}/{epochs} | loss={train_loss:.4f}")

    chol_ctx.__exit__(None, None, None)
    model.eval()
    likelihood.eval()
    return history


# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------
@torch.no_grad()
def predict_svgp(
    model: SVGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    X: np.ndarray | torch.Tensor,
    batch_size: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Predict mean and variance for new inputs.
    """
    model.eval()
    likelihood.eval()

    device = next(model.parameters()).device
    X_t = _to_tensor(X).to(device)

    loader = DataLoader(TensorDataset(X_t), batch_size=batch_size, shuffle=False)

    means, vars_ = [], []
    for (xb,) in loader:
        pred = likelihood(model(xb))
        means.append(pred.mean.detach().cpu())
        vars_.append(pred.variance.detach().cpu())

    return torch.cat(means), torch.cat(vars_)


# ---------------------------------------------------------------------
# Bundle save/load helpers for Fusion framework
# ---------------------------------------------------------------------
def save_svgp_bundle(
    path: str | Path,
    model: SVGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    feature_names: List[str],
    target_name: str,
    x_mean=None,
    x_std=None,
    y_mean=None,
    y_std=None,
    metadata: Optional[Dict[str, Any]] = None,
    sigma_ref: Optional[float] = None,
) -> None:
    """
    Save an SVGP bundle compatible with fusion/model_interface/gpytorch_predictor.py.

    sigma_ref: 90th-percentile predictive std over the training set in original
        output units. Used by blended fusion: a_t = clip(sigma_t^2 / sigma_ref^2, 0, 1).
        Bundles saved without this field return None on load.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bundle = {
        "model": model.cpu(),
        "likelihood": likelihood.cpu(),
        "feature_names": list(feature_names),
        "target_name": target_name,
        "model_type": "svgp",
        "x_mean": None if x_mean is None else np.asarray(x_mean, dtype=np.float32),
        "x_std": None if x_std is None else np.asarray(x_std, dtype=np.float32),
        "y_mean": None if y_mean is None else np.asarray(y_mean, dtype=np.float32),
        "y_std": None if y_std is None else np.asarray(y_std, dtype=np.float32),
        "metadata": metadata or {},
        "sigma_ref": float(sigma_ref) if sigma_ref is not None else None,
    }

    torch.save(bundle, out_path)


def load_svgp_bundle(
    path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """
    Load a previously saved SVGP bundle.
    """
    return torch.load(Path(path), map_location=map_location)


def fit_svgp_bundle(
    X_train: np.ndarray | torch.Tensor,
    y_train: np.ndarray | torch.Tensor,
    feature_names: List[str],
    target_name: str,
    kernel_spec: KernelSpec,
    num_inducing: int,
    X_val: Optional[np.ndarray | torch.Tensor] = None,
    y_val: Optional[np.ndarray | torch.Tensor] = None,
    *,
    epochs: int = 50,
    lr: float = 3e-3,
    batch_size: int = 512,
    eval_batch_size: int = 4096,
    early_stopping_patience: Optional[int] = 10,
    x_mean=None,
    x_std=None,
    y_mean=None,
    y_std=None,
    metadata: Optional[Dict[str, Any]] = None,
    device: torch.device | None = None,
    random_state: int | None = None,
    verbose: bool = True,
    sigma_ref: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Create, train, and return a full bundle dict.
    """
    model, likelihood = make_svgp(
        X_train=X_train,
        num_inducing=num_inducing,
        kernel_spec=kernel_spec,
        device=device,
        random_state=random_state,
    )

    history = train_svgp(
        model=model,
        likelihood=likelihood,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        early_stopping_patience=early_stopping_patience,
        verbose=verbose,
    )

    bundle = {
        "model": model.cpu(),
        "likelihood": likelihood.cpu(),
        "feature_names": list(feature_names),
        "target_name": target_name,
        "model_type": "svgp",
        "x_mean": None if x_mean is None else np.asarray(x_mean, dtype=np.float32),
        "x_std": None if x_std is None else np.asarray(x_std, dtype=np.float32),
        "y_mean": None if y_mean is None else np.asarray(y_mean, dtype=np.float32),
        "y_std": None if y_std is None else np.asarray(y_std, dtype=np.float32),
        "metadata": metadata or {},
        "training_history": history,
        "sigma_ref": float(sigma_ref) if sigma_ref is not None else None,
    }
    return bundle