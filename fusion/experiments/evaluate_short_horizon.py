from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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
from meta_arx.run_simulation.closed_loop.controller_registry import make_controller

from fusion.train_models.active_window_selection import select_active_windows
from fusion.systems.simulator_interface import SimulatorInterface
from fusion.systems.saf_simulator import SaFARXSimulator


MODEL_PATH = Path("meta_arx/run_simulation/models/synthetic_plant_ocsillatory.meta.joblib")
PID_CONFIG = Path("meta_arx/run_simulation/init_data/PID_params.csv")

# Rollout mode identifiers
ROLLOUT_OPEN_LOOP = "open_loop"
ROLLOUT_RECURSIVE = "corrected"
ROLLOUT_SINGLE    = "one_step"

# Fusion mode identifiers
FUSION_RESIDUAL = "additive"   # y_fused = y_sim + GP(x); GP trained on residual delta
FUSION_BLENDED  = "blended"    # y_fused = alpha*y_sim + (1-alpha)*GP(x); GP trained on y_real directly
FUSION_DIRECT   = "gp_only"    # y_fused = GP(x); special case of blended with alpha=0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--gp_model", type=str, default=None)
    p.add_argument("--activity_quantile", type=float, default=0.0)
    p.add_argument("--top_active_windows", type=int, default=0)
    p.add_argument("--min_active_windows", type=int, default=0)
    p.add_argument("--activity_report_out", type=str, default="")
    p.add_argument("--max_windows", type=int, default=0)
    p.add_argument(
        "--system_config",
        type=str,
        default=None,
        help=(
            "Path to a system JSON config (e.g. configs/saf_default.json). "
            "When provided, simulator type and column names come from the config. "
            "When omitted, defaults to the SAF ARX simulator."
        ),
    )
    p.add_argument(
        "--dataset_csv",
        type=str,
        default=None,
        help=(
            "Path to the short-horizon replay dataset CSV. "
            "Defaults to fusion/output/csv/closed_loop_replay_dataset_H{horizon}.csv."
        ),
    )
    p.add_argument(
        "--fused_alpha_y",
        type=float,
        default=1.0,
        help=(
            "alpha_y theta scaling for the fused simulation. "
            "Must match the value used in build_short_horizon_replay_dataset.py --theta_alpha_y. "
            "Default 1.0 = nominal."
        ),
    )
    p.add_argument(
        "--fused_alpha_u",
        type=float,
        default=1.0,
        help=(
            "alpha_u theta scaling for the fused simulation. "
            "Must match the value used in build_short_horizon_replay_dataset.py --theta_alpha_u. "
            "Default 1.0 = nominal."
        ),
    )
    p.add_argument(
        "--fusion_mode",
        default=FUSION_RESIDUAL,
        choices=[FUSION_RESIDUAL, FUSION_BLENDED, FUSION_DIRECT],
        help=(
            f"{FUSION_RESIDUAL} (default): y_fused = y_sim + GP(x); GP trained on residual delta. "
            f"{FUSION_BLENDED}: y_fused = alpha*y_sim + (1-alpha)*GP(x); GP trained on y_real "
            "directly (requires --target_mode direct_output). alpha set via --blend_alpha. "
            f"{FUSION_DIRECT}: y_fused = GP(x); equivalent to blended with alpha=0."
        ),
    )
    p.add_argument(
        "--blend_alpha",
        type=float,
        default=0.5,
        help=(
            "Blending weight for --fusion_mode blended: "
            "y_fused = alpha*y_sim + (1-alpha)*GP(x). "
            "0.0 = trust GP fully (same as gp_only), 1.0 = trust simulator fully. "
            "Default 0.5."
        ),
    )
    p.add_argument(
        "--rollout_mode",
        default=ROLLOUT_OPEN_LOOP,
        choices=[ROLLOUT_OPEN_LOOP, ROLLOUT_RECURSIVE, ROLLOUT_SINGLE],
        help=(
            f"{ROLLOUT_OPEN_LOOP}: simulator advances on raw y_sim; GP correction is applied "
            "but not fed back. y_real_lag context uses y_fused. "
            f"{ROLLOUT_RECURSIVE}: y_fused is fed back into the simulator each step; "
            "correction errors accumulate. "
            f"{ROLLOUT_SINGLE}: state re-initialised from the measured row every step; "
            "no rollout error (upper bound on GP quality)."
        ),
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def mse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean((y_true - y_pred) ** 2))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mse(y_true, y_pred)))


def nll(y_true: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray) -> float:
    """Gaussian negative log-likelihood. Lower is better.

    NLL = 0.5 * mean[ (y - mu)^2 / sigma^2 + log(2*pi*sigma^2) ]
    """
    eps    = 1e-6
    sigma2 = np.maximum(y_std ** 2, eps ** 2)
    return float(0.5 * np.mean((y_true - y_mean) ** 2 / sigma2 + np.log(2.0 * np.pi * sigma2)))


def _fused_std(
    fusion_mode: str,
    gp_std: float,
    a_t: float,
    sigma_ref: float | None = None,
) -> float:
    """Propagate GP uncertainty to the fused output.

    additive/gp_only: GP std passes through.
    blended: std_fused = (1 - a_t) * sigma_gp  (y_sim treated as deterministic).
    """
    if fusion_mode == FUSION_BLENDED:
        return float((1.0 - a_t) * gp_std)
    return float(gp_std)


# Legacy SAF helpers, used when --system_config is not used.

def apply_theta_scaling(
    bundle: dict[str, Any],
    alpha_y: float = 1.0,
    alpha_u: float = 1.0,
) -> dict[str, Any]:
    model = bundle["model"]
    x_cols = bundle["X_cols"]

    if not hasattr(model, "coef_"):
        raise AttributeError("ARX model has no coef_ attribute, cannot apply theta scaling.")

    coef_scaled = np.asarray(model.coef_).copy()
    for i, name in enumerate(x_cols):
        lname = str(name).lower()
        if "y_filt" in lname:
            coef_scaled[i] *= alpha_y
        elif "pos" in lname:
            coef_scaled[i] *= alpha_u

    model.coef_ = coef_scaled
    return bundle


# GP predictor loader.

def _load_gp_predictor(gp_model_path: str | None):
    """Return (feature_names, predict_fn, sigma_ref).

    sigma_ref is the 90th-percentile predictive std over training data in
    original output units. Used by blended fusion. None for sklearn bundles
    or old .pt files.
    """
    if not gp_model_path:
        return None, None, None

    path = Path(gp_model_path)
    if not path.exists():
        raise FileNotFoundError(f"GP model not found: {path}")

    if path.suffix.lower() == ".pt":
        from fusion.model_interface.gpytorch_predictor import make_gpytorch_predictor

        predictor = make_gpytorch_predictor(
            model_path=path,
            feature_names=None,
            target_name=None,
            device="cpu",
        )
        feature_names = list(predictor.feature_names)
        sigma_ref = predictor.bundle.sigma_ref  # None for old bundles

        def predict_fn(x: np.ndarray) -> tuple[float, float]:
            pred = predictor.predict(x)
            mean = float(np.asarray(pred.mean).reshape(-1)[0])
            std = 0.0
            if pred.std is not None:
                std = float(np.asarray(pred.std).reshape(-1)[0])
            return mean, std

        return feature_names, predict_fn, sigma_ref

    loaded = joblib.load(path)
    if isinstance(loaded, dict) and "model" in loaded:
        model = loaded["model"]
        feature_names = loaded.get("feature_names", None)
    else:
        model = loaded
        feature_names = None

    def predict_fn(x: np.ndarray) -> tuple[float, float]:
        mean, std = model.predict(x, return_std=True)
        return float(np.asarray(mean).reshape(-1)[0]), float(np.asarray(std).reshape(-1)[0])

    return feature_names, predict_fn, None  # sklearn bundles have no sigma_ref.


# Window selection.

def _select_eval_windows(
    df: pd.DataFrame,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[pd.DataFrame, list[int], pd.DataFrame]:
    window_ids = sorted(df["window_id"].unique())
    if not window_ids:
        raise RuntimeError("No windows found")

    activity_scores = pd.DataFrame()
    if args.activity_quantile > 0.0 or args.top_active_windows > 0 or args.min_active_windows > 0:
        selection = select_active_windows(
            df,
            activity_quantile=float(args.activity_quantile),
            top_active_windows=int(args.top_active_windows),
            min_active_windows=int(args.min_active_windows),
            window_col="window_id",
        )
        df = selection.filtered_df.reset_index(drop=True)
        activity_scores = selection.scores.copy()

        report_path = (
            Path(args.activity_report_out)
            if args.activity_report_out
            else out_dir / "active_window_scores.csv"
        )
        report_path.parent.mkdir(parents=True, exist_ok=True)
        activity_scores.to_csv(report_path, index=False)
        print(f"[save] activity report -> {report_path}")

        selected = sorted(df["window_id"].unique())
        print(f"[info] evaluating active windows only: {len(selected)} / {len(window_ids)}")
        return df, selected, activity_scores

    return df, window_ids, activity_scores


# Core simulation loop.

def _simulate_window(
    dfi: pd.DataFrame,
    simulator: SimulatorInterface,
    gp_feature_names: list[str] | None,
    gp_predict_fn,
    rollout_mode: str = ROLLOUT_OPEN_LOOP,
    fusion_mode: str = FUSION_RESIDUAL,
    sigma_ref: float | None = None,
    blend_alpha: float = 0.5,
) -> pd.DataFrame:
    """Simulate one window under the given rollout and fusion mode.

    Returns a DataFrame with per-step columns:

    ================  ====================================================
    y_real            Plant ground-truth
    y_sim             Raw simulator prediction
    y_fused           GP-corrected output (= y_fused_mean)
    y_delta           Raw GP prediction (residual or absolute)
    y_std             GP predictive std
    y_vw_alpha        Variance-weighted blending weight a_t (NaN otherwise)
    u_cmd             Control input at this step
    error             Reference tracking error
    y_svgp_mean       GP posterior mean (same as y_delta)
    y_svgp_std        GP posterior std (same as y_std)
    y_fused_mean      Fused output mean (same as y_fused)
    y_fused_std       Propagated fused output uncertainty
    ================  ====================================================
    """
    # Use measured u_cmd from the replay dataset when available.
    use_measured_u = "u_cmd" in dfi.columns
    controller = None
    if not use_measured_u and rollout_mode != ROLLOUT_SINGLE:
        controller = make_controller("pid", str(PID_CONFIG), dt=1.0)
        if hasattr(controller, "reset"):
            controller.reset()

    ref    = dfi["reference"].to_numpy(dtype=float)
    y_real = dfi["y_real"].to_numpy(dtype=float)

    rows   = []
    u_prev = 0.0

    # open_loop / corrected: init once from the first row.
    # one_step: state rebuilt from the measured row inside the loop.
    if rollout_mode != ROLLOUT_SINGLE:
        state  = simulator.initialize_state(dfi.iloc[0])
        u_prev = simulator.current_u(state)

    # y_real history buffer: [y_{t-2}, y_{t-1}].
    _get_lag = lambda col: (
        float(dfi.iloc[0][col]) if col in dfi.columns and pd.notna(dfi.iloc[0][col]) else np.nan
    )
    y_real_hist = [_get_lag("y_real_lag2"), _get_lag("y_real_lag1")]

    for k in range(len(dfi)):
        # one_step: reinit from measured row every step.
        if rollout_mode == ROLLOUT_SINGLE:
            state = simulator.initialize_state(dfi.iloc[k])
        else:
            # Inject measured exogenous features (position, current, voltage)
            # so the simulator's position lags stay anchored to real plant
            # values instead of drifting from the stored u_cmd signal.
            if use_measured_u:
                simulator.inject_measured_inputs(state, dfi.iloc[k])

            # Inject y_real lag features so the GP sees an up-to-date context.
            feat_row = simulator.get_feature_row(state)
            if "y_real_lag1" in feat_row.index:
                simulator.set_feature(state, "y_real_lag1", y_real_hist[-1])
            if "y_real_lag2" in feat_row.index:
                simulator.set_feature(state, "y_real_lag2", y_real_hist[-2])

        y_pred = simulator.predict_next(state)

        # GP prediction (mean + std).
        delta = 0.0
        std   = 0.0
        a_t   = float("nan")
        if gp_predict_fn is not None:
            cols = gp_feature_names
            if cols is None:
                raise RuntimeError("GP predictor loaded but feature names are missing.")
            feat_row = simulator.get_feature_row(state)
            missing = [c for c in cols if c not in feat_row.index]
            if missing:
                raise KeyError("State row missing GP feature columns:\n" + "\n".join(missing))
            x = feat_row.reindex(cols).to_numpy(dtype=float).reshape(1, -1)
            delta, std = gp_predict_fn(x)

        # Compute the fused output.
        # gp_only: GP is the full output (a_t = 0).
        # blended: GP predicts y_real; weight is variance-weighted.
        # additive: GP predicts the residual delta.
        if fusion_mode == FUSION_DIRECT:
            a_t = 0.0
            y_corrected = delta
        elif fusion_mode == FUSION_BLENDED:
            # Minimum-variance blending:
            #   y_fused = a_t * y_sim + (1 - a_t) * y_gp
            #   a_t = sigma_gp^2 / (sigma_ref^2 + sigma_gp^2)
            # Low sigma_gp → a_t → 0 (trust GP). High sigma_gp → a_t → 1 (trust sim).
            # sigma_ref is the GP's 90th-pct training std, used as sigma_sim proxy.
            # Falls back to blend_alpha when unavailable.
            if sigma_ref is not None and std > 0.0:
                sig_sim2 = float(sigma_ref) ** 2
                sig_gp2  = float(std) ** 2
                a_t = float(np.clip(sig_gp2 / (sig_sim2 + sig_gp2), 0.0, 1.0))
            else:
                a_t = float(np.clip(blend_alpha, 0.0, 1.0))
            y_corrected = a_t * y_pred + (1.0 - a_t) * delta
        else:
            # additive (default): y_fused = y_sim + delta_GP.
            a_t = float("nan")
            y_corrected = y_pred + delta

        # Propagate GP uncertainty to the fused output.
        std_fused = _fused_std(fusion_mode, std, a_t if np.isfinite(a_t) else 0.0, sigma_ref)

        # Control input for this step.
        if use_measured_u:
            u_cmd = float(dfi.iloc[k]["u_cmd"])
            err   = float(ref[k] - y_pred) if np.isfinite(ref[k]) else 0.0
        elif rollout_mode == ROLLOUT_SINGLE:
            u_cmd = simulator.current_u(state)
            err   = float(ref[k] - y_pred) if np.isfinite(ref[k]) else 0.0
        else:
            u_cmd, err = controller.step(reference=float(ref[k]), y_pred=y_pred, u_prev=u_prev)

        rows.append(
            {
                "y_real":       float(y_real[k]),
                "y_sim":        float(y_pred),
                "y_fused":      float(y_corrected),
                "y_delta":      float(delta),
                "y_std":        float(std),
                "y_vw_alpha":   float(a_t),
                "u_cmd":        float(u_cmd),
                "error":        float(err),
                # Explicit uncertainty columns
                "y_svgp_mean":  float(delta),
                "y_svgp_std":   float(std),
                "y_fused_mean": float(y_corrected),
                "y_fused_std":  float(std_fused),
            }
        )

        # Advance state (skip for one_step mode).
        if rollout_mode != ROLLOUT_SINGLE:
            use_corrected_feedback = (
                rollout_mode == ROLLOUT_RECURSIVE
                or fusion_mode == FUSION_DIRECT
            )
            if use_corrected_feedback:
                simulator.advance(state, float(u_cmd), float(y_corrected))
                y_real_hist.append(float(y_corrected))
            else:
                # open_loop: advance on raw y_pred.
                # y_real_hist uses y_corrected so y_real_lag features stay
                # in the right scale without leaking future ground truth.
                simulator.advance(state, float(u_cmd), float(y_pred))
                y_real_hist.append(float(y_corrected))
            y_real_hist = y_real_hist[-2:]
            u_prev = float(u_cmd)

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    H = args.horizon

    # Load system config if provided; defaults to SAF ARX behaviour.
    sys_cfg = None
    if args.system_config:
        from fusion.systems.system_config import load_system_config
        sys_cfg = load_system_config(args.system_config)
        print(f"[info] system_config loaded: {sys_cfg.system_name}")

    replay_csv = Path(
        args.dataset_csv
        if args.dataset_csv
        else f"fusion/output/csv/closed_loop_replay_dataset_H{H}.csv"
    )
    gp_model_path = args.gp_model or f"fusion/output/models/residual_gp_H{H}.joblib"
    if gp_model_path.endswith(".joblib") and not Path(gp_model_path).exists():
        svgp_candidate = Path(f"fusion/output/models/residual_svgp_H{H}.pt")
        if svgp_candidate.exists():
            gp_model_path = str(svgp_candidate)

    df = pd.read_csv(replay_csv)
    if "window_id" not in df.columns:
        raise KeyError("Expected window_id in replay dataset")

    rollout_mode = args.rollout_mode
    fusion_mode  = args.fusion_mode
    if rollout_mode == ROLLOUT_OPEN_LOOP and fusion_mode == FUSION_RESIDUAL:
        out_dir = Path(f"fusion/output/eval/H{H}")
    else:
        out_dir = Path(f"fusion/output/eval/H{H}_{rollout_mode}_{fusion_mode}")
    plot_dir = out_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    df, window_ids, activity_scores = _select_eval_windows(df, args, out_dir)

    if args.max_windows > 0:
        window_ids = window_ids[: args.max_windows]
        df = df[df["window_id"].isin(window_ids)].copy()

    print(f"[info] evaluating {len(window_ids)} windows for H={H}")

    # ------------------------------------------------------------------
    # Build simulators, one per theta configuration
    # ------------------------------------------------------------------
    if sys_cfg is not None:
        from fusion.systems.system_config import build_simulator
        nom_sim   = build_simulator(sys_cfg, alpha_y=1.0,                alpha_u=1.0)
        cal_sim   = build_simulator(sys_cfg, alpha_y=0.8,                alpha_u=0.5)
        fused_sim = build_simulator(sys_cfg, alpha_y=args.fused_alpha_y, alpha_u=args.fused_alpha_u)
    else:
        nom_sim   = SaFARXSimulator(MODEL_PATH, alpha_y=1.0,                alpha_u=1.0)
        cal_sim   = SaFARXSimulator(MODEL_PATH, alpha_y=0.8,                alpha_u=0.5)
        fused_sim = SaFARXSimulator(MODEL_PATH, alpha_y=args.fused_alpha_y, alpha_u=args.fused_alpha_u)

    gp_features, gp_fn, sigma_ref = _load_gp_predictor(gp_model_path)

    if gp_features is None:
        print("[info] no GP feature names available")
    else:
        print(f"[info] GP feature names = {gp_features}")
    if fusion_mode == FUSION_BLENDED:
        print(f"[info] blend_alpha = {args.blend_alpha:.4f}  "
              f"(y_fused = {args.blend_alpha:.2f}*y_sim + {1-args.blend_alpha:.2f}*GP(x); "
              "GP must be trained with --target_mode direct_output)")

    traj_rows = []
    rows = []
    err_nom_by_step   = [[] for _ in range(H)]
    err_cal_by_step   = [[] for _ in range(H)]
    err_fused_by_step = [[] for _ in range(H)]

    if not activity_scores.empty:
        score_map = activity_scores.set_index("window_id")["activity_score"].to_dict()
        example_windows = [
            int(w)
            for w in activity_scores.loc[activity_scores["selected"], "window_id"].tolist()[
                : min(5, len(window_ids))
            ]
        ]
    else:
        score_map = {}
        example_windows = list(window_ids[: min(5, len(window_ids))])

    print(f"[info] fused theta: alpha_y={args.fused_alpha_y}, alpha_u={args.fused_alpha_u}")
    print(f"[info] rollout mode: {rollout_mode}")
    print(f"[info] fusion mode:  {fusion_mode}")

    for i, w in enumerate(window_ids, start=1):
        dfi = df[df["window_id"] == w].sort_values("step_in_window").reset_index(drop=True)

        nom   = _simulate_window(dfi, nom_sim,   None,        None,   rollout_mode, FUSION_RESIDUAL, None)
        cal   = _simulate_window(dfi, cal_sim,   None,        None,   rollout_mode, FUSION_RESIDUAL, None)
        fused = _simulate_window(dfi, fused_sim, gp_features, gp_fn,  rollout_mode, fusion_mode, sigma_ref,
                                 blend_alpha=args.blend_alpha)

        y       = nom["y_real"].to_numpy(dtype=float)
        y_nom   = nom["y_sim"].to_numpy(dtype=float)
        y_cal   = cal["y_sim"].to_numpy(dtype=float)
        y_fused = fused["y_fused"].to_numpy(dtype=float)
        y_fstd  = fused["y_fused_std"].to_numpy(dtype=float)

        n = min(len(y), len(y_nom), len(y_cal), len(y_fused))
        y       = y[:n]
        y_nom   = y_nom[:n]
        y_cal   = y_cal[:n]
        y_fused = y_fused[:n]
        y_fstd  = y_fstd[:n]

        def _safe_metric(fn, a, b):
            valid = np.isfinite(a) & np.isfinite(b)
            return fn(a[valid], b[valid]) if valid.any() else float("nan")

        def _safe_nll(yt, ym, ys):
            valid = np.isfinite(yt) & np.isfinite(ym) & np.isfinite(ys) & (ys > 0)
            return nll(yt[valid], ym[valid], ys[valid]) if valid.any() else float("nan")

        rows.append(
            {
                "window_id":      int(w),
                "start_idx":      int(dfi["start_idx"].iloc[0]),
                "activity_score": float(score_map.get(w, np.nan)),
                "mse_nominal":    mse(y, y_nom),
                "mse_calibrated": mse(y, y_cal),
                "mse_fused":      mse(y, y_fused),
                "mae_nominal":    mae(y, y_nom),
                "mae_calibrated": mae(y, y_cal),
                "mae_fused":      mae(y, y_fused),
                "rmse_nominal":   rmse(y, y_nom),
                "rmse_calibrated": rmse(y, y_cal),
                "rmse_fused":     rmse(y, y_fused),
                "nll_fused":      _safe_nll(y, y_fused, y_fstd),
                "mean_blend_alpha": float(fused["y_vw_alpha"].mean())
                                    if fusion_mode == FUSION_BLENDED else float("nan"),
            }
        )

        start_idx_val = int(dfi["start_idx"].iloc[0])
        for k in range(n):
            traj_rows.append({
                "global_idx":     int(dfi["global_idx"].iloc[k]) if "global_idx" in dfi.columns else start_idx_val + k,
                "window_id":      int(w),
                "step_in_window": k,
                "y_real":         float(y[k]),
                "y_sim":          float(y_nom[k]),      # nominal (unscaled ARX)
                "y_cal":          float(y_cal[k]),      # calibrated ARX
                "y_fused":        float(y_fused[k]),    # fused output
                "y_fused_std":    float(y_fstd[k]),
            })

        for k in range(min(H, n)):
            err_nom_by_step[k].append(abs(y[k] - y_nom[k]))
            err_cal_by_step[k].append(abs(y[k] - y_cal[k]))
            err_fused_by_step[k].append(abs(y[k] - y_fused[k]))

        if int(w) in example_windows:
            t = np.arange(n)
            fig, ax1 = plt.subplots(figsize=(10, 5))
            ax1.plot(t, y,       label="Ground truth", linewidth=1.5)
            ax1.plot(t, y_nom,   label="Nominal",      linewidth=1.0)
            ax1.plot(t, y_cal,   label="Calibrated",   linewidth=1.0)
            ax1.plot(t, y_fused, label="Fused (GP)",   linewidth=1.5)

            # Uncertainty band (±2σ) around the fused output
            if np.any(y_fstd > 0):
                ax1.fill_between(
                    t,
                    y_fused - 2.0 * y_fstd,
                    y_fused + 2.0 * y_fstd,
                    alpha=0.25,
                    color="C3",
                    label="Fused ±2σ",
                )

            if fusion_mode == FUSION_BLENDED:
                ax2 = ax1.twinx()
                ax2.plot(t, fused["y_vw_alpha"].to_numpy()[:n],
                         label="a_t (sim weight)", color="gray",
                         linestyle=":", alpha=0.6)
                ax2.set_ylabel("a_t  (1=sim, 0=SVGP)", fontsize=8)
                ax2.set_ylim(-0.05, 1.05)
                ax2.legend(loc="upper right", fontsize=7)

            ax1.set_xlabel("Step in window")
            ax1.set_ylabel("Output")
            title = f"Window {w} (start_idx={int(dfi['start_idx'].iloc[0])})"
            if int(w) in score_map:
                title += f" | activity={score_map[int(w)]:.3f}"
            ax1.set_title(title)
            ax1.grid(True)
            ax1.legend(loc="upper left")
            plt.tight_layout()
            plt.savefig(plot_dir / f"window_{w}_comparison.pdf")
            plt.close()

        if i % 25 == 0 or i == len(window_ids):
            print(f"[progress] {i}/{len(window_ids)} windows")

    metrics_df = pd.DataFrame(rows)
    if not metrics_df.empty:
        metrics_df = metrics_df.sort_values(["activity_score", "window_id"], ascending=[False, True])

    metrics_csv = out_dir / "window_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    # --- Merged continuous timeline ---
    if traj_rows:
        traj_df = pd.DataFrame(traj_rows).sort_values(["global_idx", "step_in_window"])
        # Non-overlapping slice: for each global_idx keep only the row from the
        # window that starts earliest (smallest window_id with that global_idx).
        # This gives one prediction per timestep from the window it belongs to
        # at step_in_window = k where k = global_idx - start_idx.
        traj_df = (
            traj_df.sort_values(["global_idx", "window_id"])
            .drop_duplicates(subset=["global_idx"], keep="first")
            .reset_index(drop=True)
        )
        traj_df.to_csv(out_dir / "timeline.csv", index=False)

        fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
        gidx = traj_df["global_idx"].to_numpy()

        ax = axes[0]
        ax.plot(gidx, traj_df["y_real"].to_numpy(),   color="black",   lw=1.0, label="Plant (measured)")
        ax.plot(gidx, traj_df["y_sim"].to_numpy(),    color="#4477AA", lw=0.8, alpha=0.7, label="Nominal ARX")
        ax.plot(gidx, traj_df["y_cal"].to_numpy(),    color="#EE6677", lw=0.8, alpha=0.7, label="Calibrated ARX")
        ax.plot(gidx, traj_df["y_fused"].to_numpy(),  color="#228833", lw=1.0, label="Fused (GP)")
        std = traj_df["y_fused_std"].to_numpy()
        if np.any(std > 0):
            fused_vals = traj_df["y_fused"].to_numpy()
            ax.fill_between(gidx, fused_vals - 2*std, fused_vals + 2*std,
                            color="#228833", alpha=0.15, label="Fused ±2σ")
        ax.set_ylabel("Resistance (mΩ)")
        ax.set_title(f"Merged evaluation timeline  |  H={H}  |  {rollout_mode} / {fusion_mode}")
        ax.legend(fontsize=8, ncol=5)
        ax.grid(True, alpha=0.3)

        # residual panel
        ax = axes[1]
        ax.plot(gidx, traj_df["y_real"].to_numpy() - traj_df["y_cal"].to_numpy(),
                color="#EE6677", lw=0.7, alpha=0.8, label="Residual (cal)")
        ax.plot(gidx, traj_df["y_real"].to_numpy() - traj_df["y_fused"].to_numpy(),
                color="#228833", lw=0.7, alpha=0.8, label="Residual (fused)")
        ax.axhline(0, color="black", lw=0.5, linestyle="--")
        ax.set_ylabel("Error (mΩ)")
        ax.set_xlabel("Plant data index")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(plot_dir / "timeline_merged.pdf", bbox_inches="tight")
        fig.savefig(plot_dir / "timeline_merged.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[done] merged timeline -> {plot_dir / 'timeline_merged.pdf'}")

    def _col_mean(col):
        return float(metrics_df[col].mean()) if not metrics_df.empty else float("nan")

    summary = {
        "horizon":              H,
        "n_windows":            int(len(metrics_df)),
        "avg_mse_nominal":      _col_mean("mse_nominal"),
        "avg_mse_calibrated":   _col_mean("mse_calibrated"),
        "avg_mse_fused":        _col_mean("mse_fused"),
        "avg_mae_nominal":      _col_mean("mae_nominal"),
        "avg_mae_calibrated":   _col_mean("mae_calibrated"),
        "avg_mae_fused":        _col_mean("mae_fused"),
        "avg_rmse_nominal":     _col_mean("rmse_nominal"),
        "avg_rmse_calibrated":  _col_mean("rmse_calibrated"),
        "avg_rmse_fused":       _col_mean("rmse_fused"),
        "avg_nll_fused":        _col_mean("nll_fused"),
    }

    mae_nom_step   = [np.mean(v) if v else np.nan for v in err_nom_by_step]
    mae_cal_step   = [np.mean(v) if v else np.nan for v in err_cal_by_step]
    mae_fused_step = [np.mean(v) if v else np.nan for v in err_fused_by_step]

    step_mae_df = pd.DataFrame({
        "step":           np.arange(H),
        "mae_nominal":    mae_nom_step,
        "mae_calibrated": mae_cal_step,
        "mae_fused":      mae_fused_step,
    })
    step_mae_df.to_csv(out_dir / "step_mae.csv", index=False)

    plt.figure(figsize=(10, 5))
    plt.plot(np.arange(H), mae_nom_step,   label="Nominal")
    plt.plot(np.arange(H), mae_cal_step,   label="Calibrated")
    plt.plot(np.arange(H), mae_fused_step, label="Fused (GP)")
    plt.xlabel("Step in window")
    plt.ylabel("Mean absolute error")
    plt.title(f"Mean absolute error vs horizon step (H={H})")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / "mae_vs_horizon_step.pdf")
    plt.close()

    if not metrics_df.empty:
        plt.figure(figsize=(10, 5))
        plt.hist(metrics_df["mse_nominal"],    bins=25, alpha=0.6, label="Nominal")
        plt.hist(metrics_df["mse_calibrated"], bins=25, alpha=0.6, label="Calibrated")
        plt.hist(metrics_df["mse_fused"],      bins=25, alpha=0.6, label="Fused (GP)")
        plt.xlabel("Window MSE")
        plt.ylabel("Count")
        plt.title(f"Window MSE distribution (H={H})")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(plot_dir / "window_mse_distribution.pdf")
        plt.close()

    txt_path = out_dir / "evaluation_summary.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Short-horizon evaluation summary\n")
        f.write(f"Horizon: {summary['horizon']}\n")
        f.write(f"Rollout mode: {rollout_mode}\n")
        f.write(f"Fusion mode:  {fusion_mode}\n")
        if args.system_config:
            f.write(f"System config: {args.system_config}\n")
        if sys_cfg:
            f.write(f"System name: {sys_cfg.system_name}\n")
        if fusion_mode == FUSION_BLENDED:
            f.write(f"sigma_ref:    {sigma_ref if sigma_ref is not None else 'N/A'}\n")
        f.write(f"Number of windows: {summary['n_windows']}\n")
        f.write(f"Fused theta: alpha_y={args.fused_alpha_y}, alpha_u={args.fused_alpha_u}\n")
        if not activity_scores.empty:
            f.write(f"Activity quantile: {args.activity_quantile}\n")
            f.write(f"Selected active windows: {len(window_ids)}\n")
        f.write("\nAverage metrics across windows\n")
        f.write(f"Nominal MSE:    {summary['avg_mse_nominal']:.6f}\n")
        f.write(f"Calibrated MSE: {summary['avg_mse_calibrated']:.6f}\n")
        f.write(f"Fused MSE:      {summary['avg_mse_fused']:.6f}\n")
        f.write(f"\nNominal MAE:    {summary['avg_mae_nominal']:.6f}\n")
        f.write(f"Calibrated MAE: {summary['avg_mae_calibrated']:.6f}\n")
        f.write(f"Fused MAE:      {summary['avg_mae_fused']:.6f}\n")
        f.write(f"\nNominal RMSE:    {summary['avg_rmse_nominal']:.6f}\n")
        f.write(f"Calibrated RMSE: {summary['avg_rmse_calibrated']:.6f}\n")
        f.write(f"Fused RMSE:      {summary['avg_rmse_fused']:.6f}\n")
        f.write(f"\nFused NLL (uncertainty calibration): {summary['avg_nll_fused']:.6f}\n")
        

    print(f"[done] metrics csv saved to {metrics_csv}")
    print(f"[done] summary txt saved to {txt_path}")
    print(f"[done] plots saved to {plot_dir}")


if __name__ == "__main__":
    main()
