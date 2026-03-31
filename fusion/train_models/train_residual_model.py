from __future__ import annotations

import sys
import argparse
from pathlib import Path
from typing import Any

# Ensure project root is importable when run as a subprocess
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, RBF
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from fusion.train_models.active_window_selection import select_active_windows


NON_FEATURE_COLS = {
    "t_s",
    "window_id",
    "start_idx",
    "global_idx",
    "y_real",
    "y_sim",
    "y_sim_cal",
    "delta",
    "u_cmd",
    "error",
    "reference",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_csv", required=True)
    p.add_argument("--model_out", required=True)
    p.add_argument("--val_fraction", type=float, default=0.2)

    p.add_argument(
        "--model_type",
        default="exact_gp",
        choices=["exact_gp", "svgp", "gp"],
        help="exact_gp/gp = exact GP (sklearn), svgp = sparse variational GP",
    )
    p.add_argument(
        "--target_mode",
        default="residual",
        choices=["residual", "direct_output"],
        help=(
            "residual (default): train on delta = y_real - y_sim. "
            "direct_output: train on y_real directly (for blended/gp_only fusion)."
        ),
    )

    p.add_argument("--activity_quantile", type=float, default=0.0)
    p.add_argument("--top_active_windows", type=int, default=0)
    p.add_argument("--min_active_windows", type=int, default=0)
    p.add_argument("--activity_report_out", type=str, default="")

    p.add_argument("--kernel", choices=["rbf", "matern32", "matern52"], default="rbf")
    p.add_argument("--alpha", type=float, default=1e-2)
    p.add_argument("--n_restarts_optimizer", type=int, default=3)
    p.add_argument("--random_state", type=int, default=42)

    p.add_argument("--num_inducing", type=int, default=256)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--eval_batch_size", type=int, default=4096)
    p.add_argument("--early_stopping_patience", type=int, default=10)

    p.add_argument(
        "--system_config",
        type=str,
        default=None,
        help=(
            "Path to a system JSON config (e.g. configs/saf_default.json). "
            "When provided, gp_features and gp_target_mode override CLI values."
        ),
    )

    return p.parse_args()


def _build_exact_kernel(kernel_name: str, input_dim: int):
    if kernel_name == "rbf":
        base = RBF(length_scale=np.ones(input_dim), length_scale_bounds=(1e-2, 1e4))
    elif kernel_name == "matern32":
        base = Matern(nu=1.5, length_scale=np.ones(input_dim), length_scale_bounds=(1e-2, 1e4))
    elif kernel_name == "matern52":
        base = Matern(nu=2.5, length_scale=np.ones(input_dim), length_scale_bounds=(1e-2, 1e4))
    else:
        raise ValueError(f"Unknown kernel: {kernel_name}")
    return C(1.0, (1e-3, 1e3)) * base


def _standardize_train_val(X_train: np.ndarray, X_val: np.ndarray, y_train: np.ndarray, y_val: np.ndarray):
    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0)
    x_std = np.where(x_std < 1e-8, 1.0, x_std)

    y_mean = np.asarray([float(y_train.mean())], dtype=np.float32)
    y_std_scalar = float(y_train.std())
    if y_std_scalar < 1e-8:
        y_std_scalar = 1.0
    y_std = np.asarray([y_std_scalar], dtype=np.float32)

    X_train_s = ((X_train - x_mean) / x_std).astype(np.float32)
    X_val_s = ((X_val - x_mean) / x_std).astype(np.float32)
    y_train_s = ((y_train - y_mean[0]) / y_std[0]).astype(np.float32)
    y_val_s = ((y_val - y_mean[0]) / y_std[0]).astype(np.float32)

    return X_train_s, X_val_s, y_train_s, y_val_s, x_mean.astype(np.float32), x_std.astype(np.float32), y_mean, y_std


def _chronological_window_split(df: pd.DataFrame, val_fraction: float):
    if "start_idx" in df.columns:
        window_order = (
            df.groupby("window_id", as_index=False)["start_idx"]
            .min()
            .sort_values("start_idx")
        )["window_id"].to_numpy()
    else:
        window_order = np.sort(df["window_id"].unique())

    n_windows = len(window_order)
    if n_windows < 2:
        raise RuntimeError("Need at least 2 windows for train/validation split")

    n_val = max(1, int(np.ceil(n_windows * val_fraction)))
    n_train = max(1, n_windows - n_val)
    if n_train == n_windows:
        n_train = n_windows - 1
        n_val = 1

    train_windows = set(window_order[:n_train])
    val_windows = set(window_order[n_train:])

    train_mask = df["window_id"].isin(train_windows).to_numpy()
    val_mask = df["window_id"].isin(val_windows).to_numpy()

    return train_mask, val_mask, train_windows, val_windows, window_order


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "val_mse": float(mean_squared_error(y_true, y_pred)),
        "val_mae": float(mean_absolute_error(y_true, y_pred)),
        "val_r2": float(r2_score(y_true, y_pred)),
    }


def _train_exact_gp(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, float]]:
    kernel = _build_exact_kernel(args.kernel, X_train.shape[1])
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=float(args.alpha),
        normalize_y=True,
        n_restarts_optimizer=int(args.n_restarts_optimizer),
        random_state=int(args.random_state),
    )

    print("[train] exact GP...")
    gp.fit(X_train, y_train)
    y_pred = gp.predict(X_val)
    metrics = _evaluate_predictions(y_val, y_pred)
    print(f"[metrics] val_mse = {metrics['val_mse']:.6f}")
    print(f"[metrics] val_mae = {metrics['val_mae']:.6f}")
    print(f"[metrics] val_r2 = {metrics['val_r2']:.6f}")
    print(f"[metrics] kernel = {gp.kernel_}")

    target_mode = getattr(args, "target_mode", "residual")
    bundle = {
        "model": gp,
        "feature_names": args.feature_cols,
        "target_name": "y_real" if target_mode == "direct_output" else "delta",
        "model_type": "exact_gp",
        "metadata": args.bundle_metadata,
    }
    return bundle, metrics


def _train_svgp(X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, float]]:
    from fusion.train_models.svgp_model import (
        KernelSpec,
        fit_svgp_bundle,
        predict_svgp,
    )

    X_train_s, X_val_s, y_train_s, y_val_s, x_mean, x_std, y_mean, y_std = _standardize_train_val(X_train, X_val, y_train, y_val)

    if args.kernel == "rbf":
        kernel_spec = KernelSpec(name="rbf", ard=True)
    elif args.kernel == "matern32":
        kernel_spec = KernelSpec(name="matern32", ard=True)
    else:
        kernel_spec = KernelSpec(name="matern52", ard=True)

    target_mode = getattr(args, "target_mode", "residual")
    target_name = "y_real" if target_mode == "direct_output" else "delta"

    print("[train] SVGP...")
    bundle = fit_svgp_bundle(
        X_train=X_train_s,
        y_train=y_train_s,
        feature_names=args.feature_cols,
        target_name=target_name,
        kernel_spec=kernel_spec,
        num_inducing=int(args.num_inducing),
        X_val=X_val_s,
        y_val=y_val_s,
        epochs=int(args.epochs),
        lr=float(args.lr),
        batch_size=int(args.batch_size),
        eval_batch_size=int(args.eval_batch_size),
        early_stopping_patience=int(args.early_stopping_patience),
        x_mean=x_mean,
        x_std=x_std,
        y_mean=y_mean,
        y_std=y_std,
        metadata=args.bundle_metadata,
        random_state=int(args.random_state),
        verbose=True,
    )

    mean_s, _ = predict_svgp(
        model=bundle["model"],
        likelihood=bundle["likelihood"],
        X=X_val_s,
        batch_size=int(args.eval_batch_size),
    )
    y_pred = mean_s.detach().cpu().numpy().astype(float) * float(y_std[0]) + float(y_mean[0])
    metrics = _evaluate_predictions(y_val, y_pred)
    print(f"[metrics] val_mse = {metrics['val_mse']:.6f}")
    print(f"[metrics] val_mae = {metrics['val_mae']:.6f}")
    print(f"[metrics] val_r2 = {metrics['val_r2']:.6f}")
    print(f"[metrics] inducing_points = {min(int(args.num_inducing), len(X_train))}")

    # Compute sigma_ref: 90th-percentile predictive std over the training set
    # in original output units.  Used by blended fusion:
    # a_t = clip(sigma_t^2 / sigma_ref^2, 0, 1).
    # Computed on training data, not validation.
    device = next(bundle["model"].parameters()).device
    import torch as _torch
    bundle["model"].to(device)
    bundle["likelihood"].to(device)
    _, vars_train_s = predict_svgp(
        model=bundle["model"],
        likelihood=bundle["likelihood"],
        X=_torch.tensor(X_train_s, dtype=_torch.float32).to(device),
        batch_size=int(args.eval_batch_size),
    )
    stds_train_s = vars_train_s.sqrt().detach().cpu().numpy().astype(float)
    stds_train_real = stds_train_s * float(y_std[0])   # denormalise to original space
    sigma_ref = float(np.percentile(stds_train_real, 90))
    if sigma_ref <= 1e-8:
        print(f"[warn] sigma_ref={sigma_ref:.6g} is near-zero; clamping to 1.0")
        sigma_ref = 1.0
    print(f"[metrics] sigma_ref (90th-pct train std) = {sigma_ref:.6f}")
    bundle["sigma_ref"] = sigma_ref

    return bundle, metrics


def main() -> None:
    args = parse_args()
    args.model_type = "exact_gp" if args.model_type == "gp" else args.model_type

    # Apply system config overrides.
    if args.system_config:
        from fusion.systems.system_config import load_system_config
        sys_cfg = load_system_config(args.system_config)
        print(f"[info] system_config loaded: {sys_cfg.system_name}")
        # gp_target_mode in config overrides --target_mode.
        if sys_cfg.dataset.gp_target_mode:
            args.target_mode = sys_cfg.dataset.gp_target_mode
            print(f"[info] target_mode overridden by system_config → {args.target_mode}")
        # gp_features applied after dataset is loaded.
        args._sys_cfg = sys_cfg
    else:
        args._sys_cfg = None

    dataset_csv = Path(args.dataset_csv)
    model_out = Path(args.model_out)
    val_fraction = float(args.val_fraction)

    print("[load] residual dataset")
    df = pd.read_csv(dataset_csv)

    target_mode = getattr(args, "target_mode", "residual")
    if target_mode == "direct_output":
        if "y_real" not in df.columns:
            raise KeyError("target_mode=direct_output requires a 'y_real' column")
        print("[info] target_mode=direct_output, training SVGP on y_real (not delta)")
    else:
        if "delta" not in df.columns:
            raise KeyError("Expected 'delta' column")

    # Use gp_features from system_config if provided; otherwise auto-detect.
    if args._sys_cfg is not None and args._sys_cfg.dataset.gp_features:
        explicit_features = args._sys_cfg.dataset.gp_features
        missing = [c for c in explicit_features if c not in df.columns]
        if missing:
            raise KeyError(
                f"system_config gp_features lists columns missing from dataset: {missing}"
            )
        feature_cols = explicit_features
        print(f"[info] features (from system_config) = {feature_cols}")
    else:
        feature_cols = [
            c for c in df.columns
            # Exclude known non-feature columns and raw y_ targets.
            # Allow lagged y_real columns (y_real_lag1, y_real_lag2, …) —
            # these are measured plant history available at inference time.
            if c not in NON_FEATURE_COLS
            and not (c.startswith("y_") and "_lag" not in c)
        ]
        if not feature_cols:
            raise RuntimeError("No feature columns found after filtering")
        print(f"[info] features (no leakage) = {feature_cols}")

    args.feature_cols = feature_cols

    keep_cols = feature_cols + ["delta"]
    has_groups = "window_id" in df.columns
    if has_groups:
        keep_cols += ["window_id"]
    if "start_idx" in df.columns:
        keep_cols += ["start_idx"]
    if "y_real" in df.columns:
        keep_cols += ["y_real"]
    for optional_col in ["u_cmd", "error", "reference"]:
        if optional_col in df.columns and optional_col not in keep_cols:
            keep_cols += [optional_col]

    df = (
        df[keep_cols]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .reset_index(drop=True)
    )
    print(f"[info] rows before active filtering = {len(df)}")

    activity_scores = pd.DataFrame()
    selected_window_ids: list[Any] = []
    if has_groups and (args.activity_quantile > 0.0 or args.top_active_windows > 0 or args.min_active_windows > 0):
        selection = select_active_windows(
            df,
            activity_quantile=float(args.activity_quantile),
            top_active_windows=int(args.top_active_windows),
            min_active_windows=int(args.min_active_windows),
            window_col="window_id",
        )
        activity_scores = selection.scores
        selected_window_ids = selection.selected_window_ids
        df = selection.filtered_df
        print(f"[info] rows after active filtering = {len(df)}")
        print(f"[info] selected windows = {len(selected_window_ids)}")
        if not activity_scores.empty:
            print("[info] top active windows:")
            print(activity_scores[["window_id", "activity_score", "selected"]].head(10).to_string(index=False))
        if args.activity_report_out:
            activity_report_out = Path(args.activity_report_out)
            activity_report_out.parent.mkdir(parents=True, exist_ok=True)
            activity_scores.to_csv(activity_report_out, index=False)
            print(f"[save] activity report -> {activity_report_out}")

    X = df[feature_cols].to_numpy(dtype=float)
    target_col = "y_real" if target_mode == "direct_output" else "delta"
    y = df[target_col].to_numpy(dtype=float)

    if has_groups:
        train_mask, val_mask, train_windows, val_windows, window_order = _chronological_window_split(df, val_fraction)
        X_train, X_val = X[train_mask], X[val_mask]
        y_train, y_val = y[train_mask], y[val_mask]

        print("[info] chronological split by window_id")
        print(f"[info] total windows = {len(window_order)}")
        print(f"[info] train windows = {len(train_windows)}")
        print(f"[info] val windows = {len(val_windows)}")
        print(f"[info] train rows = {len(X_train)}")
        print(f"[info] val rows = {len(X_val)}")
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=val_fraction, random_state=int(args.random_state)
        )
        print("[warn] window_id not found, falling back to random row split")

    args.bundle_metadata = {
        "dataset_csv": str(dataset_csv),
        "activity_quantile": float(args.activity_quantile),
        "top_active_windows": int(args.top_active_windows),
        "min_active_windows": int(args.min_active_windows),
        "kernel": args.kernel,
        "random_state": int(args.random_state),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "selected_window_count": int(len(selected_window_ids)) if selected_window_ids else None,
    }

    if args.model_type == "exact_gp":
        bundle, metrics = _train_exact_gp(X_train, y_train, X_val, y_val, args)
        model_out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, model_out)
    else:
        bundle, metrics = _train_svgp(X_train, y_train, X_val, y_val, args)
        model_out.parent.mkdir(parents=True, exist_ok=True)
        from fusion.train_models.svgp_model import save_svgp_bundle
        save_svgp_bundle(
            path=model_out,
            model=bundle["model"],
            likelihood=bundle["likelihood"],
            feature_names=bundle["feature_names"],
            target_name=bundle["target_name"],
            x_mean=bundle.get("x_mean"),
            x_std=bundle.get("x_std"),
            y_mean=bundle.get("y_mean"),
            y_std=bundle.get("y_std"),
            metadata=bundle.get("metadata"),
            sigma_ref=bundle.get("sigma_ref"),
        )

    print(f"[save] {model_out}")

    metrics_txt = model_out.with_suffix(".metrics.txt")
    sigma_ref_val = bundle.get("sigma_ref") if args.model_type != "exact_gp" else None
    metrics_lines = [
        f"model_type={args.model_type}",
        f"target_mode={getattr(args, 'target_mode', 'residual')}",
        f"dataset_csv={dataset_csv}",
        f"rows={len(df)}",
        f"train_rows={len(X_train)}",
        f"val_rows={len(X_val)}",
        f"features={','.join(feature_cols)}",
        f"sigma_ref={sigma_ref_val if sigma_ref_val is not None else 'N/A'}",
    ] + [f"{k}={v}" for k, v in metrics.items()]
    metrics_txt.write_text("\n".join(metrics_lines), encoding="utf-8")
    print(f"[save] {metrics_txt}")


if __name__ == "__main__":
    main()
