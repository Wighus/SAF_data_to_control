"""
Short-horizon theta calibration.

Finds (alpha_y, alpha_u) by simulating each window in the short-horizon
replay dataset with measured u_cmd and minimising average MSE against y_real.

Usage:
    python fusion/experiments/calibrate_theta.py --horizon 20

Prints theta* and optionally saves a CSV of per-window losses for both
nominal and optimal theta.
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
META_ARX_ROOT = PROJECT_ROOT / "meta_arx"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(META_ARX_ROOT) not in sys.path:
    sys.path.insert(0, str(META_ARX_ROOT))

from meta_arx.run_simulation.closed_loop.arx_state import (
    ArxState,
    infer_model_io,
    load_arx_bundle,
)


MODEL_PATH = Path("meta_arx/run_simulation/models/synthetic_plant_ocsillatory.meta.joblib")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Calibrate theta via short-horizon window MSE.")
    p.add_argument("--horizon", type=int, required=True, help="Window length H")
    p.add_argument(
        "--dataset_csv",
        type=str,
        default=None,
        help="Short-horizon replay CSV (default: fusion/output/csv/closed_loop_replay_dataset_H{H}.csv)",
    )
    p.add_argument(
        "--max_windows",
        type=int,
        default=0,
        help="Limit number of windows used (0 = all)",
    )
    p.add_argument(
        "--alpha_y_min", type=float, default=0.5,
        help="Lower bound for alpha_y search (default 0.5)",
    )
    p.add_argument(
        "--alpha_y_max", type=float, default=1.5,
        help="Upper bound for alpha_y search (default 1.5)",
    )
    p.add_argument(
        "--alpha_u_min", type=float, default=0.5,
        help="Lower bound for alpha_u search (default 0.5)",
    )
    p.add_argument(
        "--alpha_u_max", type=float, default=1.5,
        help="Upper bound for alpha_u search (default 1.5)",
    )
    p.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="Where to save per-window loss comparison CSV (optional)",
    )
    return p.parse_args()


def _apply_theta(bundle: dict, alpha_y: float, alpha_u: float) -> None:
    model = bundle["model"]
    x_cols = bundle["X_cols"]
    if not hasattr(model, "coef_"):
        return
    coef = np.asarray(model.coef_).copy()
    for i, name in enumerate(x_cols):
        lname = str(name).lower()
        if "y_filt" in lname:
            coef[i] *= alpha_y
        elif "pos" in lname:
            coef[i] *= alpha_u
    model.coef_ = coef


def simulate_window_mse(
    dfi: pd.DataFrame,
    bundle_base: dict[str, Any],
    alpha_y: float,
    alpha_u: float,
) -> float:
    """Simulate one window with the given theta and measured u_cmd. Return MSE against y_real."""
    bundle = copy.deepcopy(bundle_base)
    _apply_theta(bundle, alpha_y, alpha_u)
    io_cfg = infer_model_io(bundle)

    row0 = dfi.iloc[0].copy()
    state = ArxState(row=row0, io=io_cfg)

    y_real = dfi["y_real"].to_numpy(dtype=float)
    u_cmds = dfi["u_cmd"].to_numpy(dtype=float)

    y_preds = []
    u_prev = float(state.current_u())

    for k in range(len(dfi)):
        y_pred = float(state.predict_next_y(bundle))
        y_preds.append(y_pred)

        u_cmd = float(u_cmds[k])
        state.advance(u_new=u_cmd, y_new=y_pred)
        u_prev = u_cmd

    y_pred_arr = np.array(y_preds, dtype=float)
    n = min(len(y_real), len(y_pred_arr))
    return float(np.mean((y_real[:n] - y_pred_arr[:n]) ** 2))


def mean_window_mse(
    theta_vec: np.ndarray,
    windows: list[pd.DataFrame],
    bundle_base: dict[str, Any],
) -> float:
    alpha_y, alpha_u = float(theta_vec[0]), float(theta_vec[1])
    losses = [simulate_window_mse(w, bundle_base, alpha_y, alpha_u) for w in windows]
    return float(np.mean(losses))


def main() -> None:
    args = parse_args()
    H = args.horizon

    dataset_csv = Path(
        args.dataset_csv or f"fusion/output/csv/closed_loop_replay_dataset_H{H}.csv"
    )
    if not dataset_csv.exists():
        raise FileNotFoundError(f"Short-horizon replay dataset not found: {dataset_csv}")

    print(f"[load] {dataset_csv}")
    df = pd.read_csv(dataset_csv)

    if "u_cmd" not in df.columns:
        raise KeyError(
            "Dataset is missing 'u_cmd' column. "
            "Rebuild with build_short_horizon_replay_dataset.py from a replay CSV that contains u_cmd."
        )

    window_ids = sorted(df["window_id"].unique())
    if args.max_windows > 0:
        window_ids = window_ids[: args.max_windows]

    windows = [
        df[df["window_id"] == w].sort_values("step_in_window").reset_index(drop=True)
        for w in window_ids
    ]
    print(f"[info] {len(windows)} windows, horizon={H}")

    print("[load] ARX bundle")
    bundle_base = load_arx_bundle(str(MODEL_PATH))

    # Baseline: nominal theta.
    loss_nominal = mean_window_mse(np.array([1.0, 1.0]), windows, bundle_base)
    print(f"[baseline] nominal theta (1.0, 1.0) -> mean MSE = {loss_nominal:.6f}")

    # Optimise theta.
    theta0 = np.array([1.0, 1.0])
    bounds = [
        (args.alpha_y_min, args.alpha_y_max),
        (args.alpha_u_min, args.alpha_u_max),
    ]

    print(f"[optimise] bounds: alpha_y={bounds[0]}, alpha_u={bounds[1]}")
    res = minimize(
        mean_window_mse,
        theta0,
        args=(windows, bundle_base),
        bounds=bounds,
        method="L-BFGS-B",
        options={"ftol": 1e-10, "gtol": 1e-8, "maxiter": 200},
    )

    alpha_y_star, alpha_u_star = float(res.x[0]), float(res.x[1])

    print("\n=== Calibration result ===")
    print(f"alpha_y* = {alpha_y_star:.6f}")
    print(f"alpha_u* = {alpha_u_star:.6f}")
    print(f"mean MSE (optimal) = {res.fun:.6f}")
    print(f"mean MSE (nominal) = {loss_nominal:.6f}")
    print(f"improvement        = {100.0 * (1.0 - res.fun / loss_nominal):.2f}%")
    print(f"optimiser success  = {res.success}  ({res.message})")

    if abs(res.x[0] - args.alpha_y_min) < 1e-9 and args.alpha_y_min > 0.0:
        print(f"[warn] alpha_y* hit lower bound ({res.x[0]:.6f}). "
              "THIS IS BROKEN, I AM WORKING ON A FIX" #TODO Fix outputlags always hitting lower bound.
              "consider setting --alpha_y_min 0.0 to allow full suppression.")
    elif abs(res.x[0] - args.alpha_y_max) < 1e-9:
        print(f"[warn] alpha_y* hit upper bound ({res.x[0]:.6f}). Consider widening --alpha_y_max.")
    if abs(res.x[1] - args.alpha_u_min) < 1e-9:
        print(f"[warn] alpha_u* hit lower bound ({res.x[1]:.6f}). Consider widening --alpha_u_min.")
    elif abs(res.x[1] - args.alpha_u_max) < 1e-9:
        print(f"[warn] alpha_u* hit upper bound ({res.x[1]:.6f}). Consider widening --alpha_u_max.")

    # Per-window comparison.
    if args.out_csv:
        rows = []
        for w_id, w_df in zip(window_ids, windows):
            mse_nom = simulate_window_mse(w_df, bundle_base, 1.0, 1.0)
            mse_opt = simulate_window_mse(w_df, bundle_base, alpha_y_star, alpha_u_star)
            rows.append({"window_id": int(w_id), "mse_nominal": mse_nom, "mse_optimal": mse_opt})
        out_df = pd.DataFrame(rows)
        out_path = Path(args.out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        print(f"\n[save] per-window losses -> {out_path}")

    print(
        "\nUse these values in evaluate_short_horizon.py with:\n"
        f"  --fused_alpha_y {alpha_y_star:.6f} --fused_alpha_u {alpha_u_star:.6f}"
    )
    print(
        "And in build_short_horizon_replay_dataset.py with:\n"
        f"  --theta_alpha_y {alpha_y_star:.6f} --theta_alpha_u {alpha_u_star:.6f}"
    )


if __name__ == "__main__":
    main()
