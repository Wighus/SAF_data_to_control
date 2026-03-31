from __future__ import annotations

import argparse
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
    load_arx_bundle,
    ArxState,
    infer_model_io,
)


def _apply_theta(bundle: dict, alpha_y: float, alpha_u: float) -> None:
    """Scale ARX model coefficients in-place.

    alpha_y scales output-memory terms (columns containing 'y_filt').
    alpha_u scales control/input terms (columns containing 'pos').
    """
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


DEFAULT_MODEL = "meta_arx/run_simulation/models/synthetic_plant_ocsillatory.meta.joblib"
DEFAULT_MEASURED_STATE_CSV = "fusion/output/csv/closed_loop_replay_dataset.csv"


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    raise FileNotFoundError(path_str)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build a continuous-rollout training dataset for the residual GP. "
            "Runs the simulator continuously using the plant's recorded u_cmd but advances "
            "on its own y_pred (never resetting from plant measurements). "
            "The GP then learns to correct accumulated rollout drift."
        )
    )
    p.add_argument("--measured_state_csv", default=DEFAULT_MEASURED_STATE_CSV)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--horizon", type=int, required=True,
                   help="Window length H.")
    p.add_argument("--stride", type=int, default=1,
                   help="Window stride when slicing the continuous trajectory.")
    p.add_argument(
        "--context_window",
        type=int,
        default=20,
        help="Steps of prior y_real to average for the y_real_local_mean feature. 0 = disable.",
    )
    p.add_argument(
        "--theta_alpha_y",
        type=float,
        default=1.0,
        help="Scale factor for ARX output-memory coefficients (y_filt terms). Default 1.0 = no scaling.",
    )
    p.add_argument(
        "--theta_alpha_u",
        type=float,
        default=1.0,
        help="Scale factor for ARX control-input coefficients (pos terms). Default 1.0 = no scaling.",
    )
    p.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="Output CSV path. Defaults to fusion/output/csv/continuous_rollout_dataset_H{horizon}.csv.",
    )
    p.add_argument(
        "--max_windows",
        type=int,
        default=0,
        help="Max output windows (0 = all).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("[load] bundle")
    bundle = load_arx_bundle(str(resolve_path(args.model)))
    feature_cols = list(bundle["X_cols"])
    io_cfg = infer_model_io(bundle)

    if args.theta_alpha_y != 1.0 or args.theta_alpha_u != 1.0:
        _apply_theta(bundle, args.theta_alpha_y, args.theta_alpha_u)
        print(
            f"[info] theta applied: alpha_y={args.theta_alpha_y}, alpha_u={args.theta_alpha_u}"
        )

    print("[load] measured state dataset")
    df = pd.read_csv(resolve_path(args.measured_state_csv))

    if "u_cmd" not in df.columns:
        raise KeyError(
            "[ERROR]The replay CSV is missing the required 'u_cmd' column. "
            "Rebuild the replay dataset with a controller that records u_cmd."
        )

    required_cols = feature_cols + ["y_real", "u_cmd"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(
            "[ERROR]Measured state CSV is missing required columns:\n" + "\n".join(missing)
        )

    df = df.reset_index(drop=True)
    n_total = len(df)

    H = int(args.horizon)
    stride = max(1, int(args.stride))
    cw = max(0, int(args.context_window))

    print(
        "[info] continuous rollout settings =",
        {
            "n_rows": n_total,
            "horizon": H,
            "stride": stride,
            "context_window": cw,
            "theta_alpha_y": args.theta_alpha_y,
            "theta_alpha_u": args.theta_alpha_u,
        },
    )

    # Phase 1: run the ARX continuously for all rows, advancing on y_pred.
    # u_cmd is taken from the plant's recorded actions to match plant inputs exactly.
    state = ArxState(row=df.iloc[0], io=io_cfg)

    step_records: list[dict] = []

    for k in range(n_total):
        meas_row = df.iloc[k]

        # Collect feature values from the current ARX state.
        feat_dict: dict[str, float] = {}
        for c in feature_cols:
            feat_dict[c] = float(state.row[c]) if c in state.row.index else np.nan

        # ARX one-step prediction.
        y_pred = float(state.predict_next_y(bundle))

        # Plant's recorded control action drives the ARX forward.
        u_cmd = float(meas_row["u_cmd"])

        # Ground-truth plant output at this step.
        y_real = (
            float(meas_row["y_real"])
            if "y_real" in meas_row.index and pd.notna(meas_row["y_real"])
            else np.nan
        )

        # Residual: plant minus ARX rollout.
        delta = y_real - y_pred if np.isfinite(y_real) else np.nan

        # y_real lag features from plant data (available at inference time).
        y_real_lag1 = float(df.iloc[k - 1]["y_real"]) if k >= 1 else np.nan
        y_real_lag2 = float(df.iloc[k - 2]["y_real"]) if k >= 2 else np.nan

        # Operating-point context: mean of recent plant y_real.
        if cw > 0:
            ctx_start = max(0, k - cw)
            ctx_vals = df.iloc[ctx_start:k]["y_real"].to_numpy(dtype=float)
            y_real_local_mean = float(np.nanmean(ctx_vals)) if len(ctx_vals) > 0 else np.nan
        else:
            y_real_local_mean = np.nan

        global_idx_value = (
            int(meas_row["global_idx"])
            if "global_idx" in meas_row.index and pd.notna(meas_row["global_idx"])
            else k
        )

        rec: dict = {
            "step": k,
            "global_idx": global_idx_value,
            "y_sim": y_pred,
            "y_real": y_real,
            "delta": delta,
            "u_cmd": u_cmd,
            "y_real_lag1": y_real_lag1,
            "y_real_lag2": y_real_lag2,
        }
        if cw > 0:
            rec["y_real_local_mean"] = y_real_local_mean
        rec.update(feat_dict)

        step_records.append(rec)

        # Advance ARX on its own prediction (unlike the windowed builder
        # which resets from plant measurements at each window start).
        state.advance(u_new=u_cmd, y_new=y_pred)

    # Phase 2: slice the continuous trajectory into H-step windows.
    available_start_max = n_total - H
    if available_start_max < 0:
        raise RuntimeError(
            f"[ERROR]Horizon {H} is longer than the continuous trajectory ({n_total} rows)."
        )

    starts = list(range(0, available_start_max + 1, stride))
    if args.max_windows > 0:
        starts = starts[: args.max_windows]

    print(
        "[info] windowing settings =",
        {
            "available_start_max": available_start_max,
            "candidate_windows": len(starts),
        },
    )

    rows: list[dict] = []
    for w, local_start_idx in enumerate(starts):
        start_idx_value = step_records[local_start_idx]["global_idx"]
        for k in range(H):
            src = step_records[local_start_idx + k].copy()
            src["window_id"] = int(w)
            src["start_idx"] = int(start_idx_value)
            src["step_in_window"] = int(k)
            rows.append(src)

    df_out = pd.DataFrame(rows)
    df_out = df_out.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    out_path = Path(
        args.out_csv
        if args.out_csv
        else f"fusion/output/csv/continuous_rollout_dataset_H{H}.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)

    print(f"[done] saved {out_path}")
    print(f"[info] rows={len(df_out)} windows={len(starts)} horizon={H}")
    if len(df_out):
        print(
            "[info] y_real stats =",
            {
                "y_real_mean": float(df_out["y_real"].mean()),
                "y_real_std": float(df_out["y_real"].std()),
                "y_real_min": float(df_out["y_real"].min()),
                "y_real_max": float(df_out["y_real"].max()),
                "y_real_range": float(df_out["y_real"].max() - df_out["y_real"].min()),
            },
        )
        print(
            "[info] delta stats =",
            {
                "mean": float(df_out["delta"].mean()),
                "std": float(df_out["delta"].std()),
                "min": float(df_out["delta"].min()),
                "max": float(df_out["delta"].max()),
            },
        )
    else:
        print("[warn] output dataset is empty after cleaning.")


if __name__ == "__main__":
    main()
