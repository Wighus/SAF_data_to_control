"""
Fused SAF simulator. Runs the calibrated simulator + GP in closed-loop with a PID.
No real plant data is needed.

Usage (minimal):
    python fusion/experiments/run_fused_sim.py \\
        --reference 2.1 \\
        --n_steps 500

Usage (full):
    python fusion/experiments/run_fused_sim.py \\
        --theta fusion/output/pipeline/H20/calibration/theta_star.json \\
        --gp_model fusion/output/pipeline/H20/models/residual_svgp_H20.pt \\
        --reference meta_arx/run_simulation/init_data/reference.csv \\
        --n_steps 1000 \\
        --out_csv fusion/output/fused_sim/run.csv \\
        --plot

Compare against a plant segment:
    python fusion/experiments/run_fused_sim.py \\
        --reference 2.0 --n_steps 500 \\
        --plant_csv fusion/data/raw/PI-data.csv \\
        --plant_start_row 58000 --plant_end_row 58500 \\
        --plot
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
META_ARX_ROOT = PROJECT_ROOT / "meta_arx"
for _p in (str(PROJECT_ROOT), str(META_ARX_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from meta_arx.run_simulation.closed_loop.arx_state import (
    ArxState,
    infer_model_io,
    load_arx_bundle,
    load_initial_state,
)
from meta_arx.run_simulation.closed_loop.controller_registry import make_controller

DEFAULT_MODEL      = "meta_arx/run_simulation/models/synthetic_plant_ocsillatory.meta.joblib"
DEFAULT_HIST       = "meta_arx/run_simulation/init_data/synthetic_plant_ocsillatory_init.csv"
DEFAULT_PID        = "meta_arx/run_simulation/init_data/PID_params.csv"
DEFAULT_REF        = "meta_arx/run_simulation/init_data/reference.csv"
DEFAULT_MAP        = "fusion/data/metadata/raw_to_readable_clean.json"
DEFAULT_PLANT_CSV  = "fusion/data/raw/PI-data.csv"
DEFAULT_THETA_JSON = "fusion/output/pipeline/H20/calibration/theta_star.json"
DEFAULT_GP_MODEL   = "fusion/output/pipeline/H20/models/residual_svgp_H20.pt"


# Actuator limits, must match build_closed_loop_replay_dataset.py.

def _apply_actuator_limits(u_des: float, u_prev: float) -> float:
    du_max = 0.01
    u_min  = 0.0
    u_max  = 2.0
    du = np.clip(u_des - u_prev, -du_max, du_max)
    return float(np.clip(u_prev + du, u_min, u_max))


# Theta scaling.

def _apply_theta(bundle: dict, alpha_y: float, alpha_u: float) -> None:
    model  = bundle["model"]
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


# GP loading.

def _load_gp(path: str | None):
    """Return (feature_names, predict_fn) or (None, None) if no model."""
    if not path:
        return None, None
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"GP model not found: {p}")

    if p.suffix.lower() == ".pt":
        from fusion.model_interface.gpytorch_predictor import make_gpytorch_predictor
        predictor     = make_gpytorch_predictor(model_path=p, feature_names=None,
                                                target_name=None, device="cpu")
        feature_names = list(predictor.feature_names)

        def predict_fn(x: np.ndarray) -> tuple[float, float]:
            pred = predictor.predict(x)
            mean = float(np.asarray(pred.mean).reshape(-1)[0])
            std  = float(np.asarray(pred.std).reshape(-1)[0]) if pred.std is not None else 0.0
            return mean, std

        return feature_names, predict_fn

    import joblib
    loaded = joblib.load(p)
    model  = loaded["model"] if isinstance(loaded, dict) and "model" in loaded else loaded
    feat   = loaded.get("feature_names", None) if isinstance(loaded, dict) else None

    def predict_fn_sk(x: np.ndarray) -> tuple[float, float]:
        mean, std = model.predict(x, return_std=True)
        return float(np.asarray(mean).reshape(-1)[0]), float(np.asarray(std).reshape(-1)[0])

    return feat, predict_fn_sk


# Reference loading.

def _load_reference(ref_arg: str, n_steps: int) -> np.ndarray:
    """Load reference signal. Accepts a float constant or a CSV path. Returns array of length n_steps."""
    try:
        val = float(ref_arg)
        return np.full(n_steps, val, dtype=float)
    except ValueError:
        pass

    p = Path(ref_arg)
    if not p.exists():
        raise FileNotFoundError(f"Reference not found: {p}")
    df = pd.read_csv(p)
    for col in ("reference", "r"):
        if col in df.columns:
            arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            break
    else:
        num_cols = df.select_dtypes(include=["number"]).columns.tolist()
        if not num_cols:
            raise KeyError(f"No numeric column in reference CSV: {p}")
        arr = pd.to_numeric(df[num_cols[0]], errors="coerce").to_numpy(dtype=float)

    if len(arr) == 0:
        raise RuntimeError("Reference CSV is empty")
    # Tile to desired length.
    reps = int(np.ceil(n_steps / len(arr)))
    return np.tile(arr, reps)[:n_steps]


# Optional plant data loader.

def _load_plant_segment(plant_csv: str, start_row: int, end_row: int) -> np.ndarray | None:
    """Load a slice of the PI-data resistance column. Returns None on error."""
    import json as _json
    map_path = Path(DEFAULT_MAP)
    if not map_path.exists():
        print("[warn] metadata mapping not found, skipping plant comparison")
        return None
    with open(map_path, encoding="utf-8") as f:
        mapping = _json.load(f)

    # Find the resistance column raw name.
    target_readable = "Electrode resistance El.1"
    raw_col = None
    for raw, readable in mapping.items():
        if readable == target_readable:
            raw_col = raw
            break

    try:
        # Detect separator.
        with open(plant_csv, "r", encoding="utf-8-sig") as fh:
            sample = fh.read(4096)
        sep = ";" if sample.count(";") > sample.count(",") else ","

        df = pd.read_csv(plant_csv, sep=sep, encoding="utf-8-sig", engine="python",
                         skiprows=start_row, nrows=(end_row - start_row), dtype=str)
        # Try raw col, then normalised.
        for candidate in ([raw_col] if raw_col else []) + [target_readable]:
            if candidate and candidate in df.columns:
                return pd.to_numeric(df[candidate], errors="coerce").to_numpy(dtype=float)
        print(f"[warn] could not find resistance column in plant CSV, skipping comparison")
    except Exception as exc:
        print(f"[warn] failed to load plant segment: {exc}")
    return None


# Argument parsing.

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fused SAF simulator (calibrated ARX + GP, closed-loop PID).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--model",     default=DEFAULT_MODEL,
                   help="ARX bundle (.meta.joblib)")
    p.add_argument("--hist_csv",  default=DEFAULT_HIST,
                   help="Initial ARX state CSV")
    p.add_argument("--pid_csv",   default=DEFAULT_PID,
                   help="PID parameters CSV (kp, ki, kd)")
    p.add_argument("--theta",     default=DEFAULT_THETA_JSON,
                   help="Path to theta_star.json (alpha_y, alpha_u). "
                        "Pass 'none' to use nominal (1.0, 1.0).")
    p.add_argument("--gp_model",  default=DEFAULT_GP_MODEL,
                   help="Path to trained GP model (.pt or .joblib). "
                        "Pass 'none' to run as plain calibrated ARX (no GP).")
    p.add_argument("--reference", default=DEFAULT_REF,
                   help="Reference signal: a float constant (e.g. 2.1) or a CSV path.")
    p.add_argument("--n_steps",   type=int, default=1000,
                   help="Number of simulation steps.")
    p.add_argument("--dt",        type=float, default=1.0,
                   help="Timestep in seconds (informational; ARX runs at step=1).")
    p.add_argument("--out_csv",   default="fusion/output/fused_sim/run.csv",
                   help="Output CSV path.")
    p.add_argument("--plot",      action="store_true",
                   help="Generate and save a summary plot alongside the CSV.")
    # Optional plant comparison
    p.add_argument("--plant_csv",       default=DEFAULT_PLANT_CSV,
                   help="PI-data CSV for optional overlay comparison.")
    p.add_argument("--plant_start_row", type=int, default=None,
                   help="Start row in PI-data for comparison (0-indexed).")
    p.add_argument("--plant_end_row",   type=int, default=None,
                   help="End row (exclusive) in PI-data for comparison.")
    return p.parse_args()


# Main simulation loop.

def main() -> None:
    args = parse_args()

    # Load ARX bundle.
    bundle_path = Path(args.model)
    if not bundle_path.exists():
        raise FileNotFoundError(f"ARX bundle not found: {bundle_path}")
    bundle      = load_arx_bundle(str(bundle_path))
    feature_cols = list(bundle["X_cols"])
    io_cfg       = infer_model_io(bundle)

    # Load and apply theta.
    alpha_y, alpha_u = 1.0, 1.0
    theta_path = Path(args.theta)
    if args.theta.lower() != "none" and theta_path.exists():
        with open(theta_path, encoding="utf-8") as f:
            theta = json.load(f)
        alpha_y = float(theta.get("alpha_y", 1.0))
        alpha_u = float(theta.get("alpha_u", 1.0))
        print(f"[info] theta loaded: alpha_y={alpha_y}, alpha_u={alpha_u}")
    else:
        print("[info] theta not loaded, using nominal (1.0, 1.0)")
    _apply_theta(bundle, alpha_y, alpha_u)

    # Load GP.
    gp_path = None if args.gp_model.lower() == "none" else args.gp_model
    gp_features, gp_fn = _load_gp(gp_path)
    if gp_fn is not None:
        print(f"[info] GP loaded: {gp_path}")
        print(f"[info] GP features: {gp_features}")
    else:
        print("[info] no GP model, running as calibrated ARX only")

    # Load initial state.
    hist_path = Path(args.hist_csv)
    if not hist_path.exists():
        raise FileNotFoundError(f"Initial state CSV not found: {hist_path}")
    state = load_initial_state(str(hist_path), bundle, io_cfg=io_cfg)

    # Load controller.
    pid_path = Path(args.pid_csv)
    if not pid_path.exists():
        raise FileNotFoundError(f"PID config not found: {pid_path}")
    controller = make_controller("pid", str(pid_path), dt=float(args.dt))
    if hasattr(controller, "reset"):
        controller.reset()

    # Load reference.
    n_steps   = int(args.n_steps)
    reference = _load_reference(args.reference, n_steps)
    print(f"[info] reference: min={reference.min():.4f}  max={reference.max():.4f}  "
          f"mean={reference.mean():.4f}")

    # Optionally load plant data for comparison.
    y_plant: np.ndarray | None = None
    if (args.plant_start_row is not None and args.plant_end_row is not None
            and Path(args.plant_csv).exists()):
        y_plant = _load_plant_segment(args.plant_csv,
                                      args.plant_start_row, args.plant_end_row)
        if y_plant is not None:
            y_plant = y_plant[:n_steps]
            print(f"[info] plant comparison loaded: {len(y_plant)} rows, "
                  f"mean={np.nanmean(y_plant):.4f}")

    # Seed y_real lag history from the initial state row, or from y_sim.
    def _get_initial_lag(col: str, fallback: float) -> float:
        if col in state.row.index and pd.notna(state.row[col]):
            return float(state.row[col])
        return fallback
    y0 = float(state.predict_next_y(bundle))
    y_real_hist = [_get_initial_lag("y_real_lag2", y0),
                   _get_initial_lag("y_real_lag1", y0)]

    # Pre-allocate output arrays.
    y_sim_arr    = np.empty(n_steps, dtype=float)
    y_fused_arr  = np.empty(n_steps, dtype=float)
    y_std_arr    = np.empty(n_steps, dtype=float)
    delta_arr    = np.empty(n_steps, dtype=float)
    u_cmd_arr    = np.empty(n_steps, dtype=float)
    ref_arr      = np.empty(n_steps, dtype=float)
    feat_data    = np.empty((n_steps, len(feature_cols)), dtype=float)

    u_prev   = float(state.current_u())
    _print_every = max(1, n_steps // 20)

    print(f"[run] simulating {n_steps} steps ...")
    for k in range(n_steps):
        if k % _print_every == 0 or k == n_steps - 1:
            pct = 100.0 * k / max(n_steps - 1, 1)
            print(f"[progress] step {k}/{n_steps}  ({pct:.0f}%)", flush=True)

        # Inject y_real lag context into state for the GP.
        if "y_real_lag1" in state.row.index:
            state.row["y_real_lag1"] = y_real_hist[-1]
        if "y_real_lag2" in state.row.index:
            state.row["y_real_lag2"] = y_real_hist[-2]

        # Record feature snapshot.
        feat_data[k] = state.row.reindex(feature_cols).to_numpy(dtype=float)

        # Simulator prediction.
        y_pred = float(state.predict_next_y(bundle))

        # GP correction.
        delta = 0.0
        std   = 0.0
        if gp_fn is not None and gp_features is not None:
            x = state.row.reindex(gp_features).to_numpy(dtype=float).reshape(1, -1)
            delta, std = gp_fn(x)
        y_fused = y_pred + delta

        ref_k  = float(reference[k]) if np.isfinite(reference[k]) else float(reference[0])

        # Controller uses the fused output as the measured signal.
        u_cmd, _ = controller.step(reference=ref_k, y_pred=y_fused, u_prev=u_prev)
        u_cmd    = _apply_actuator_limits(u_cmd, u_prev)

        # Record.
        y_sim_arr[k]   = y_pred
        y_fused_arr[k] = y_fused
        y_std_arr[k]   = std
        delta_arr[k]   = delta
        u_cmd_arr[k]   = u_cmd
        ref_arr[k]     = ref_k

        # Advance simulator with corrected output so position lags stay consistent.
        state.advance(u_new=u_cmd, y_new=y_fused)
        y_real_hist.append(y_fused)
        y_real_hist = y_real_hist[-2:]
        u_prev = u_cmd

    # Build output dataframe.
    df = pd.DataFrame(feat_data, columns=feature_cols)
    df["step"]    = np.arange(n_steps, dtype=int)
    df["t_s"]     = np.arange(n_steps, dtype=float) * float(args.dt)
    df["reference"] = ref_arr
    df["y_sim"]   = y_sim_arr
    df["delta"]   = delta_arr
    df["y_fused"] = y_fused_arr
    df["y_std"]   = y_std_arr
    df["u_cmd"]   = u_cmd_arr
    if y_plant is not None:
        pad = n_steps - len(y_plant)
        df["y_plant"] = np.concatenate([y_plant, np.full(pad, np.nan)])

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"[done] saved {out_path}  ({len(df)} rows)")

    # Summary stats.
    print(f"[stats] y_sim   mean={y_sim_arr.mean():.4f}  std={y_sim_arr.std():.4f}")
    print(f"[stats] y_fused mean={y_fused_arr.mean():.4f}  std={y_fused_arr.std():.4f}")
    print(f"[stats] delta   mean={delta_arr.mean():.4f}  std={delta_arr.std():.4f}")
    if y_plant is not None and np.isfinite(y_plant).any():
        valid  = np.isfinite(y_plant[:n_steps])
        mae_sim   = float(np.mean(np.abs(y_sim_arr[valid]   - y_plant[:n_steps][valid])))
        mae_fused = float(np.mean(np.abs(y_fused_arr[valid] - y_plant[:n_steps][valid])))
        print(f"[stats] vs plant, MAE sim={mae_sim:.4f} mΩ  MAE fused={mae_fused:.4f} mΩ")

    # Optional plot.
    if args.plot:
        try:
            import matplotlib.pyplot as plt
            t = df["t_s"].to_numpy()
            fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
            fig.suptitle("Fused SAF Simulator", fontsize=12, fontweight="bold")

            ax = axes[0]
            ax.plot(t, ref_arr,      color="grey",    linestyle="--", lw=1,   label="Reference")
            ax.plot(t, y_sim_arr,    color="#4477AA",                 lw=1,   label="ARX (calibrated)")
            ax.plot(t, y_fused_arr,  color="#228833",                 lw=1.2, label="Fused")
            if y_plant is not None:
                ax.plot(t[:len(y_plant)], y_plant, color="black", lw=0.8, alpha=0.6, label="Plant (measured)")
            if gp_fn is not None:
                ax.fill_between(t, y_fused_arr - 2 * y_std_arr, y_fused_arr + 2 * y_std_arr,
                                color="#228833", alpha=0.15, label="±2σ GP")
            ax.set_ylabel("Resistance (mΩ)")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

            ax = axes[1]
            ax.plot(t, delta_arr, color="#EE6677", lw=1, label="GP correction (delta)")
            ax.fill_between(t, delta_arr - 2 * y_std_arr, delta_arr + 2 * y_std_arr,
                            color="#EE6677", alpha=0.15)
            ax.axhline(0, color="black", lw=0.5, linestyle="--")
            ax.set_ylabel("GP correction (mΩ)")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

            ax = axes[2]
            ax.plot(t, u_cmd_arr, color="#AA3377", lw=1, label="u_cmd (electrode pos, m)")
            ax.set_ylabel("Control (m)")
            ax.set_xlabel("Time (s)")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

            fig.tight_layout()
            plot_path = out_path.with_suffix(".png")
            fig.savefig(plot_path, dpi=150, bbox_inches="tight")
            fig.savefig(plot_path.with_suffix(".pdf"), bbox_inches="tight")
            plt.close(fig)
            print(f"[done] plot saved to {plot_path}")
        except ImportError:
            print("[warn] matplotlib not available, skipping plot")


if __name__ == "__main__":
    main()
