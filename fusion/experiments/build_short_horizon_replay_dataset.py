from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
META_ARX_ROOT = PROJECT_ROOT / "meta_arx"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(META_ARX_ROOT) not in sys.path:
    sys.path.insert(0, str(META_ARX_ROOT))

from meta_arx.run_simulation.closed_loop.arx_state import (
    load_arx_bundle,
    ArxState,
    infer_model_io,
)
from meta_arx.run_simulation.closed_loop.controller_registry import make_controller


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
DEFAULT_PID = "meta_arx/run_simulation/init_data/PID_params.csv"
DEFAULT_REF = "meta_arx/run_simulation/init_data/reference.csv"


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    raise FileNotFoundError(path_str)


def load_reference(path: str) -> np.ndarray:
    df = pd.read_csv(resolve_path(path))
    if "reference" in df.columns:
        return pd.to_numeric(df["reference"], errors="coerce").to_numpy(dtype=float)
    if "r" in df.columns:
        return pd.to_numeric(df["r"], errors="coerce").to_numpy(dtype=float)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if not num_cols:
        raise KeyError("[ERROR]Reference CSV must contain a numeric column")
    return pd.to_numeric(df[num_cols[0]], errors="coerce").to_numpy(dtype=float)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Build short-horizon replay windows from the closed-loop replay dataset. "
            "Uses y_real from the replay CSV directly."
        )
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--measured_state_csv", default=DEFAULT_MEASURED_STATE_CSV)
    p.add_argument("--controller_name", default="pid")
    p.add_argument("--controller_config", default=DEFAULT_PID)
    p.add_argument(
        "--ref_csv",
        default=DEFAULT_REF,
        help="Fallback reference CSV. Used only if the replay CSV has no 'reference' column.",
    )
    p.add_argument("--horizon", type=int, required=True)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--max_windows", type=int, default=0)
    p.add_argument(
        "--start_row",
        type=int,
        default=0,
        help="First row to use from the replay CSV.",
    )
    p.add_argument(
        "--end_row",
        type=int,
        default=None,
        help="Exclusive end row in the replay CSV.",
    )
    p.add_argument(
        "--theta_alpha_y",
        type=float,
        default=1.0,
        help="Scale factor for ARX output-memory coefficients (y_filt terms). "
             "Must match the value used in evaluate_short_horizon.py (default 1.0 = no scaling).",
    )
    p.add_argument(
        "--theta_alpha_u",
        type=float,
        default=1.0,
        help="Scale factor for ARX control-input coefficients (pos terms). "
             "Must match the value used in evaluate_short_horizon.py (default 1.0 = no scaling).",
    )
    p.add_argument(
        "--out_csv",
        type=str,
        default=None,
        help="Output CSV path. Defaults to fusion/output/csv/closed_loop_replay_dataset_H{horizon}.csv.",
    )
    p.add_argument(
        "--context_window",
        type=int,
        default=20,
        help="Steps of prior y_real to average for the y_real_local_mean feature. 0 = disable.",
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
    df_state = pd.read_csv(resolve_path(args.measured_state_csv))

    required_state_cols = feature_cols + ["y_real"]
    missing = [c for c in required_state_cols if c not in df_state.columns]
    if missing:
        raise KeyError(
            "Measured state CSV is missing required columns:\n" + "\n".join(missing)
        )

    # Use the reference stored in the replay dataset if available.
    if "reference" in df_state.columns:
        reference = pd.to_numeric(df_state["reference"], errors="coerce").to_numpy(dtype=float)
        ref_source = "measured_state_csv.reference"
    else:
        print("[load] fallback reference")
        reference = load_reference(args.ref_csv)
        ref_source = str(resolve_path(args.ref_csv))

    start_row = max(0, int(args.start_row))
    end_row = len(df_state) if args.end_row is None else min(int(args.end_row), len(df_state))
    if end_row <= start_row:
        raise RuntimeError(
            f"Invalid row range after clipping: start_row={start_row}, end_row={end_row}"
        )

    df_state = df_state.iloc[start_row:end_row].reset_index(drop=True)
    if len(reference) < len(df_state):
        raise RuntimeError(
            f"Reference length ({len(reference)}) is shorter than measured-state length "
            f"after slicing ({len(df_state)})."
        )

    H = int(args.horizon)
    stride = max(1, int(args.stride))
    n_total = len(df_state)
    available_start_max = n_total - H

    if available_start_max < 0:
        raise RuntimeError(
            f"Horizon {H} is longer than the available measured-state segment ({n_total} rows)."
        )

    starts = list(range(0, available_start_max + 1, stride))
    if args.max_windows > 0:
        starts = starts[: args.max_windows]

    # Use measured u_cmd from the replay dataset if available.
    # A fresh controller starts with zero integral history, so its commands
    # diverge from the plant's actual inputs. Using measured commands keeps
    # delta as pure model error.
    use_measured_u = "u_cmd" in df_state.columns
    if use_measured_u:
        print("[info] using measured u_cmd from replay dataset inside windows")
    else:
        print("[warn] u_cmd not found in replay dataset, falling back to per-window controller")

    print(
        "[info] replay window range =",
        {
            "requested_start_row": int(args.start_row),
            "requested_end_row": None if args.end_row is None else int(args.end_row),
            "effective_first_row": start_row,
            "effective_last_row": end_row - 1,
            "available_start_max": int(available_start_max),
            "candidate_windows": len(starts),
            "horizon": H,
            "stride": stride,
            "reference_source": ref_source,
            "use_measured_u": use_measured_u,
            "context_window": int(args.context_window),
        },
    )

    rows: list[dict[str, float | int]] = []
    n_windows = len(starts)
    _print_every = max(1, n_windows // 20)  # print progress ~20 times total

    for w, local_start_idx in enumerate(starts):
        if w % _print_every == 0 or w == n_windows - 1:
            pct = 100.0 * w / max(n_windows - 1, 1)
            print(f"[progress] window {w}/{n_windows}  ({pct:.0f}%)", flush=True)
        row0 = df_state.iloc[local_start_idx].copy()
        state = ArxState(row=row0, io=io_cfg)

        # Create a controller only when measured u_cmd is unavailable.
        if not use_measured_u:
            controller = make_controller(
                name=args.controller_name,
                config_path=str(resolve_path(args.controller_config)),
                dt=1.0,
            )
            if hasattr(controller, "reset"):
                controller.reset()

        u_prev = float(state.current_u())

        start_idx_value = (
            int(row0["start_idx"])
            if "start_idx" in row0.index and pd.notna(row0["start_idx"])
            else int(start_row + local_start_idx)
        )

        for k in range(H):
            local_t_idx = local_start_idx + k
            meas_row = df_state.iloc[local_t_idx]

            global_idx_value = (
                int(meas_row["global_idx"])
                if "global_idx" in meas_row.index and pd.notna(meas_row["global_idx"])
                else int(start_row + local_t_idx)
            )

            row = {
                "window_id": int(w),
                "start_idx": start_idx_value,
                "step_in_window": int(k),
                "global_idx": global_idx_value,
            }

            if "t_s" in meas_row.index and pd.notna(meas_row["t_s"]):
                row["t_s"] = float(meas_row["t_s"])

            for c in feature_cols:
                row[c] = float(state.row[c]) if c in state.row.index else np.nan

            y_pred = float(state.predict_next_y(bundle))
            ref_k = float(reference[local_t_idx]) if np.isfinite(reference[local_t_idx]) else np.nan

            if use_measured_u:
                # Use the actual plant control action. Delta then reflects
                # pure model error, not a mix of model and input error.
                raw_u = meas_row.get("u_cmd", np.nan) if hasattr(meas_row, "get") else meas_row["u_cmd"]
                u_cmd = float(raw_u) if pd.notna(raw_u) else u_prev
                err = float(ref_k - y_pred) if np.isfinite(ref_k) else 0.0
            else:
                u_cmd, err = controller.step(
                    reference=ref_k,
                    y_pred=y_pred,
                    u_prev=u_prev,
                )

            y_real = (
                float(meas_row["y_real"])
                if "y_real" in meas_row.index and pd.notna(meas_row["y_real"])
                else np.nan
            )

            row["y_sim"] = y_pred
            row["y_real"] = y_real
            row["delta"] = y_real - y_pred if np.isfinite(y_real) else np.nan
            row["u_cmd"] = float(u_cmd)
            row["error"] = float(err)
            row["reference"] = ref_k

            # y_real lag features from measured plant data.
            # These give the GP access to recent plant output history.
            for _lag, _lag_step in (("y_real_lag1", 1), ("y_real_lag2", 2)):
                _prev = local_t_idx - _lag_step
                row[_lag] = float(df_state.iloc[_prev]["y_real"]) if _prev >= 0 else np.nan

            # y_real_local_mean: operating-point context feature.
            cw = max(0, int(args.context_window))
            if cw > 0:
                ctx_start = max(0, local_t_idx - cw)
                ctx_vals = df_state.iloc[ctx_start:local_t_idx]["y_real"].to_numpy(dtype=float)
                row["y_real_local_mean"] = float(np.nanmean(ctx_vals)) if len(ctx_vals) > 0 else np.nan

            rows.append(row)

            state.advance(u_new=float(u_cmd), y_new=y_pred)
            u_prev = float(u_cmd)

    df = pd.DataFrame(rows)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    out_path = Path(
        args.out_csv
        if args.out_csv
        else f"fusion/output/csv/closed_loop_replay_dataset_H{H}.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"[done] saved {out_path}")
    print(f"[info] rows={len(df)} windows={len(starts)} horizon={H}")
    if len(df):
        print(
            "[info] y_real stats =",
            {
                "y_real_mean": float(df["y_real"].mean()),
                "y_real_std": float(df["y_real"].std()),
                "y_real_min": float(df["y_real"].min()),
                "y_real_max": float(df["y_real"].max()),
                "y_real_range": float(df["y_real"].max() - df["y_real"].min()),
            },
        )
        print(
            "[info] delta stats =",
            {
                "mean": float(df["delta"].mean()),
                "std": float(df["delta"].std()),
                "min": float(df["delta"].min()),
                "max": float(df["delta"].max()),
            },
        )
    else:
        print("[warn] output dataset is empty after cleaning.")


if __name__ == "__main__":
    main()
