
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
META_ARX_ROOT = PROJECT_ROOT / "meta_arx"
if str(META_ARX_ROOT) not in sys.path:
    sys.path.insert(0, str(META_ARX_ROOT))

from fusion.alignment.time_alignment import TimeAligner
from meta_arx.run_simulation.closed_loop.arx_state import (
    infer_model_io,
    load_arx_bundle,
    load_initial_state,
)
from meta_arx.run_simulation.closed_loop.controller_registry import make_controller


def apply_actuator_limits(u_des: float, u_prev: float) -> float:
    """Clip the desired electrode position to actuator limits.

    Max step per timestep: 0.01 m. Absolute range: [0, 2.0] m.
    """
    du_max = 0.01
    u_min = 0.0
    u_max = 2.0
    du = np.clip(u_des - u_prev, -du_max, du_max)
    return float(np.clip(u_prev + du, u_min, u_max))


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
DEFAULT_HIST = "meta_arx/run_simulation/init_data/synthetic_plant_ocsillatory_init.csv"
DEFAULT_PID = "meta_arx/run_simulation/init_data/PID_params.csv"
DEFAULT_REF = "meta_arx/run_simulation/init_data/reference.csv"
DEFAULT_PLANT = "fusion/data/raw/PI-data.csv"
DEFAULT_MAP = "fusion/data/metadata/raw_to_readable_clean.json"
DEFAULT_OUT = "fusion/output/csv/closed_loop_replay_dataset.csv"


def resolve_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    raise FileNotFoundError(f"Path not found: {p}")


def normalize_header(text: str) -> str:
    return (
        str(text)
        .replace("\ufeff", "")
        .replace('"', "")
        .replace("'", "")
        .replace("\\\\", "\\")
        .strip()
        .lower()
    )


def detect_csv_format(path: Path) -> dict[str, str]:
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin1"]
    seps = [",", ";", "\t"]
    best: dict[str, str] | None = None
    best_cols = -1

    for enc in encodings:
        for sep in seps:
            try:
                with open(path, "r", encoding=enc, newline="") as f:
                    sample = f.read(8192)
                reader = csv.reader(sample.splitlines(), delimiter=sep)
                first = next(reader, [])
                n_cols = len(first)
                if n_cols > best_cols:
                    best_cols = n_cols
                    best = {"encoding": enc, "sep": sep}
                if n_cols > 1:
                    return {"encoding": enc, "sep": sep}
            except Exception:
                continue

    if best is None:
        raise RuntimeError(f"Could not detect CSV format for {path}")
    return best


def read_csv_header(path: Path, encoding: str, sep: str) -> list[str]:
    df = pd.read_csv(path, nrows=0, encoding=encoding, sep=sep, engine="python")
    return [str(c) for c in df.columns]


def load_mapping(mapping_json: Path) -> dict[str, str]:
    with open(mapping_json, "r", encoding="utf-8") as f:
        return json.load(f)


def find_column_index(
    headers: list[str],
    mapping: dict[str, str],
    desired_name: str,
) -> tuple[int, str, str]:
    """Return (column_index, raw_header_name, mode).

    desired_name can be a readable name or a raw PI-data.csv name.
    """
    norm_headers = [normalize_header(h) for h in headers]
    desired_norm = normalize_header(desired_name)

    # first match exact raw/readable
    for i, h in enumerate(headers):
        if h == desired_name or normalize_header(h) == desired_norm:
            return i, h, "direct"

    # readable -> raw key candidates
    raw_candidates = [raw for raw, readable in mapping.items() if readable == desired_name]
    # also if desired_name is raw itself
    if desired_name not in raw_candidates:
        raw_candidates.append(desired_name)

    # normalized raw match
    norm_to_idx = {normalize_header(h): idx for idx, h in enumerate(headers)}
    for raw in raw_candidates:
        nraw = normalize_header(raw)
        if nraw in norm_to_idx:
            idx = norm_to_idx[nraw]
            return idx, headers[idx], "mapped_raw_key"

    # readable name is already in header
    for i, h in enumerate(headers):
        if mapping.get(h) == desired_name:
            return i, h, "mapped_direct"

    # error column missing
    raise KeyError(
        f"Could not resolve column '{desired_name}'. "
        f"First headers: {headers[:10]}"
    )


def parse_time_series(series: pd.Series, dt_fallback: float) -> pd.Series:
    # check datetime first
    dt = pd.to_datetime(series, errors="coerce")
    if dt.notna().sum() >= max(2, len(series) // 10):
        secs = (dt - dt.iloc[0]).dt.total_seconds()
        return pd.to_numeric(secs, errors="coerce")

    # numeric fallback
    num = pd.to_numeric(series, errors="coerce")
    if num.notna().sum() >= max(2, len(series) // 10):
        # normalize to start at zero if monotone enough
        first_valid = num.dropna().iloc[0]
        return num - first_valid

    # plain row-time fallback
    return pd.Series(np.arange(len(series), dtype=float) * float(dt_fallback), index=series.index)


def load_plant_segment(
    plant_csv: str,
    mapping_json: str,
    target_col: str,
    timestamp_col: str,
    reference_col: str | None,
    start_idx: int,
    end_idx: int | None,
    chunksize: int,
    dt_fallback: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    plant_path = resolve_path(plant_csv)
    mapping = load_mapping(resolve_path(mapping_json))
    fmt = detect_csv_format(plant_path)
    headers = read_csv_header(plant_path, fmt["encoding"], fmt["sep"])

    target_idx, target_raw, target_mode = find_column_index(headers, mapping, target_col)
    time_idx, time_raw, time_mode = find_column_index(headers, mapping, timestamp_col)

    ref_idx = None
    ref_raw = None
    ref_mode = None
    if reference_col:
        try:
            ref_idx, ref_raw, ref_mode = find_column_index(headers, mapping, reference_col)
        except KeyError:
            ref_idx = None
            ref_raw = None
            ref_mode = None

    usecols_idx = sorted({target_idx, time_idx} | ({ref_idx} if ref_idx is not None else set()))

    collected = []
    start_idx = max(0, int(start_idx))
    stop_idx = None if end_idx is None else max(start_idx, int(end_idx))
    rows_seen = 0

    reader = pd.read_csv(
        plant_path,
        sep=fmt["sep"],
        encoding=fmt["encoding"],
        engine="python",
        chunksize=int(chunksize),
        dtype=str,
        usecols=usecols_idx,
    )

    for chunk in reader:
        n_chunk = len(chunk)
        chunk_start = rows_seen
        chunk_end = rows_seen + n_chunk

        keep_from = max(start_idx, chunk_start)
        keep_to = chunk_end if stop_idx is None else min(stop_idx, chunk_end)

        if keep_from < keep_to:
            local_from = keep_from - chunk_start
            local_to = keep_to - chunk_start
            chunk_slice = chunk.iloc[local_from:local_to].copy()
            collected.append(chunk_slice)

        rows_seen = chunk_end
        if stop_idx is not None and rows_seen >= stop_idx:
            break

    if not collected:
        raise RuntimeError(
            f"No usable rows found in the tested plant range. start_idx={start_idx}, end_idx={end_idx}"
        )

    df = pd.concat(collected, ignore_index=True)

    rename_map = {
        df.columns[list(df.columns).index(target_raw)] if target_raw in df.columns else target_raw: "plant_target_raw",
        df.columns[list(df.columns).index(time_raw)] if time_raw in df.columns else time_raw: "plant_time_raw",
    }
    if ref_raw is not None:
        rename_map[df.columns[list(df.columns).index(ref_raw)] if ref_raw in df.columns else ref_raw] = "plant_reference_raw"

    # The chunked usecols read preserves original header names
    df = df.rename(columns=rename_map)

    df["plant_time_s"] = parse_time_series(df["plant_time_raw"], dt_fallback)
    df["plant_target"] = pd.to_numeric(
        df["plant_target_raw"].astype(str).str.replace(",", ".", regex=False),
        errors="coerce",
    )
    if "plant_reference_raw" in df.columns:
        df["plant_reference"] = pd.to_numeric(
            df["plant_reference_raw"].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
    else:
        df["plant_reference"] = np.nan

    info = {
        "plant_read_strategy": f"engine=python, sep={fmt['sep']!r}, encoding={fmt['encoding']}",
        "plant_len_loaded_segment": int(len(df)),
        "requested_start_idx": int(start_idx),
        "requested_end_idx": None if end_idx is None else int(end_idx),
        "target_column_raw": target_raw,
        "target_resolution_mode": target_mode,
        "time_column_raw": time_raw,
        "time_resolution_mode": time_mode,
        "reference_column_raw": ref_raw,
        "reference_resolution_mode": ref_mode,
    }
    return df, info


def load_reference_csv(path: str) -> np.ndarray:
    df = pd.read_csv(resolve_path(path))
    if "reference" in df.columns:
        return pd.to_numeric(df["reference"], errors="coerce").to_numpy(dtype=float)
    if "r" in df.columns:
        return pd.to_numeric(df["r"], errors="coerce").to_numpy(dtype=float)

    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    if not num_cols:
        raise KeyError(f"Reference CSV has no numeric columns: {list(df.columns)}")
    return pd.to_numeric(df[num_cols[0]], errors="coerce").to_numpy(dtype=float)


def align_plant_to_sim_time(
    plant_df: pd.DataFrame,
    n_steps: int,
    dt: float,
    method: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    sim_df = pd.DataFrame({"t_s": np.arange(n_steps, dtype=float) * float(dt)})

    aligner = TimeAligner(time_unit="s")
    right_df = plant_df[["plant_time_s", "plant_target", "plant_reference"]].copy()

    if method == "exact":
        result = aligner.align_exact(sim_df, right_df, "t_s", "plant_time_s", left_prefix="sim", right_prefix="plant")
    elif method == "nearest":
        result = aligner.align_nearest(sim_df, right_df, "t_s", "plant_time_s", left_prefix="sim", right_prefix="plant", direction="nearest", dropna=False)
    elif method == "interpolate":
        result = aligner.align_interpolated(sim_df, right_df, "t_s", "plant_time_s", left_prefix="sim", right_prefix="plant", numeric_only=True)
    else:
        result = aligner.auto_align(sim_df, right_df, "t_s", "plant_time_s", left_prefix="sim", right_prefix="plant")

    out = result.data.copy()
    # normalize columns
    if "plant__plant_target" not in out.columns:
        out["plant__plant_target"] = np.nan
    if "plant__plant_reference" not in out.columns:
        out["plant__plant_reference"] = np.nan

    meta = {
        "method": result.method,
        "n_left": result.n_left,
        "n_right": result.n_right,
        "n_output": result.n_output,
        "dropped_rows": result.dropped_rows,
        **(result.metadata or {}),
    }
    return out, meta


def tile_reference(base_ref: np.ndarray, n: int) -> np.ndarray:
    base_ref = np.asarray(base_ref, dtype=float)
    if len(base_ref) == 0:
        raise RuntimeError("[ERROR]Reference CSV is empty")
    reps = int(np.ceil(n / len(base_ref)))
    return np.tile(base_ref, reps)[:n]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build closed-loop replay dataset with plant time alignment.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--hist_csv", default=DEFAULT_HIST)
    p.add_argument("--controller_name", default="pid")
    p.add_argument("--controller_config", default=DEFAULT_PID)
    p.add_argument("--ref_csv", default=DEFAULT_REF)
    p.add_argument("--plant_csv", default=DEFAULT_PLANT)
    p.add_argument("--mapping_json", default=DEFAULT_MAP)
    p.add_argument("--plant_target_col", default="Electrode resistance El.1")
    p.add_argument("--plant_reference_col", default="Electrode resistance setpoint El.1")
    p.add_argument("--plant_time_col", default="timestamp")
    p.add_argument("--out_csv", default=DEFAULT_OUT)
    p.add_argument("--dt", type=float, default=1.0)
    p.add_argument("--start_idx", type=int, default=0)
    p.add_argument("--end_idx", type=int, default=None)
    p.add_argument("--chunksize", type=int, default=50000)
    p.add_argument("--repeat_reference", action="store_true")
    p.add_argument("--use_plant_reference", action="store_true", default=True)
    p.add_argument("--no_use_plant_reference", dest="use_plant_reference", action="store_false")
    p.add_argument("--align_method", choices=["auto", "exact", "nearest", "interpolate"], default="auto")
    p.add_argument("--plant_target_scale", type=float, default=1.0,
                   help="Scale factor for plant target values. "
                        "PI-data resistance is already in mOhm, default 1.0 (no scaling).")
    p.add_argument("--plant_reference_scale", type=float, default=None)
    p.add_argument("--report_only", action="store_true")
    p.add_argument(
        "--theta_alpha_y",
        type=float,
        default=1.0,
        help="Scale factor for ARX output-lag coefficients (y_filt terms). "
             "Must match the value used in evaluate_short_horizon.py (default 1.0 = no scaling).",
    )
    p.add_argument(
        "--theta_alpha_u",
        type=float,
        default=1.0,
        help="Scale factor for ARX control-input coefficients (pos terms). "
             "Must match the value used in evaluate_short_horizon.py (default 1.0 = no scaling).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("[load] bundle")
    bundle = load_arx_bundle(str(resolve_path(args.model)))
    feature_cols = list(bundle["X_cols"])
    print(f"[info] features = {feature_cols}")

    if args.theta_alpha_y != 1.0 or args.theta_alpha_u != 1.0:
        _apply_theta(bundle, args.theta_alpha_y, args.theta_alpha_u)
        print(
            f"[info] theta applied: alpha_y={args.theta_alpha_y}, alpha_u={args.theta_alpha_u}"
        )

    print("[load] state")
    io_cfg = infer_model_io(bundle)
    state = load_initial_state(str(resolve_path(args.hist_csv)), bundle, io_cfg=io_cfg)

    print("[load] controller")
    controller = make_controller(
        name=args.controller_name,
        config_path=str(resolve_path(args.controller_config)),
        dt=float(args.dt),
    )
    if hasattr(controller, "reset"):
        controller.reset()

    print("[load] reference")
    base_reference = load_reference_csv(args.ref_csv)

    print("[load] plant")
    plant_df, plant_info = load_plant_segment(
        plant_csv=args.plant_csv,
        mapping_json=args.mapping_json,
        target_col=args.plant_target_col,
        timestamp_col=args.plant_time_col,
        reference_col=args.plant_reference_col if args.use_plant_reference else None,
        start_idx=args.start_idx,
        end_idx=args.end_idx,
        chunksize=args.chunksize,
        dt_fallback=float(args.dt),
    )
    print("[info] plant read strategy =", plant_info["plant_read_strategy"])
    print("[info] resolved plant target column =", plant_info["target_column_raw"])
    if plant_info["reference_column_raw"] is not None:
        print("[info] resolved plant reference column =", plant_info["reference_column_raw"])

    target_scale = float(args.plant_target_scale)
    ref_scale = target_scale if args.plant_reference_scale is None else float(args.plant_reference_scale)
    plant_df["plant_target"] = plant_df["plant_target"] * target_scale
    if "plant_reference" in plant_df.columns:
        plant_df["plant_reference"] = plant_df["plant_reference"] * ref_scale

    print("[info] applied plant target scale =", target_scale)
    if args.use_plant_reference:
        print("[info] applied plant reference scale =", ref_scale)

    n_steps = len(plant_df)
    aligned_plant, align_meta = align_plant_to_sim_time(
        plant_df=plant_df,
        n_steps=n_steps,
        dt=float(args.dt),
        method=args.align_method,
    )
    print("[info] alignment =", align_meta)

    y_real = pd.to_numeric(aligned_plant["plant__plant_target"], errors="coerce").to_numpy(dtype=float)

    if args.use_plant_reference:
        ref_from_plant = pd.to_numeric(aligned_plant["plant__plant_reference"], errors="coerce").to_numpy(dtype=float)
        valid_ref = np.isfinite(ref_from_plant)
        if valid_ref.sum() > 0:
            # fill short gaps with nearest valid values
            ref_series = pd.Series(ref_from_plant)
            ref_series = ref_series.interpolate(limit_direction="both")
            reference = ref_series.to_numpy(dtype=float)
            reference_source = "plant_reference_aligned"
        else:
            reference = tile_reference(base_reference, n_steps) if args.repeat_reference else base_reference[:n_steps]
            reference_source = "ref_csv_fallback"
    else:
        reference = tile_reference(base_reference, n_steps) if args.repeat_reference else base_reference[:n_steps]
        reference_source = "ref_csv"

    n = min(len(reference), len(y_real))
    if n <= 0:
        raise RuntimeError("[ERROR]No usable aligned samples found.")

    coverage = {
        "plant_segment_len": int(len(plant_df)),
        "aligned_n": int(len(aligned_plant)),
        "usable_n": int(n),
        "y_real_non_nan": int(np.isfinite(y_real[:n]).sum()),
        "reference_non_nan": int(np.isfinite(reference[:n]).sum()),
        "reference_source": reference_source,
    }
    print("[info] coverage =", coverage)
    y_stats = pd.Series(y_real[:n]).describe(percentiles=[]).to_dict()
    print("[info] y_real stats in aligned segment =", {
        "mean": float(y_stats.get("mean", np.nan)),
        "std": float(pd.Series(y_real[:n]).std()),
        "min": float(np.nanmin(y_real[:n])),
        "max": float(np.nanmax(y_real[:n])),
    })

    if args.report_only:
        return

    # Preallocate arrays for speed.
    n_feat = len(feature_cols)
    feat_data  = np.empty((n, n_feat),  dtype=np.float64)
    y_sim_arr  = np.empty(n,            dtype=np.float64)
    u_cmd_arr  = np.empty(n,            dtype=np.float64)
    err_arr    = np.empty(n,            dtype=np.float64)
    ref_arr    = np.empty(n,            dtype=np.float64)
    y_real_arr = np.empty(n,            dtype=np.float64)

    u_prev = float(state.current_u())
    _print_every = max(1, n // 20)  # ~20 progress lines total

    for k in range(n):
        if k % _print_every == 0 or k == n - 1:
            print(f"[progress] step {k}/{n}  ({100. * k / max(n - 1, 1):.0f}%)", flush=True)

        feat_data[k] = state.row.reindex(feature_cols).to_numpy(dtype=float)

        y_pred   = float(state.predict_next_y(bundle))
        ref_k    = float(reference[k]) if np.isfinite(reference[k]) else np.nan
        u_cmd, err = controller.step(reference=ref_k, y_pred=y_pred, u_prev=u_prev)
        y_real_k = float(y_real[k]) if np.isfinite(y_real[k]) else np.nan

        # Apply actuator limits. Without this the first-step error drives
        # u_des to insane values, corrupting all following points.
        u_limited = apply_actuator_limits(u_cmd, u_prev)

        y_sim_arr[k]  = y_pred
        u_cmd_arr[k]  = u_limited
        err_arr[k]    = err
        ref_arr[k]    = ref_k
        y_real_arr[k] = y_real_k

        state.advance(u_new=u_limited, y_new=y_pred)
        u_prev = u_limited

    delta_arr = y_real_arr - y_sim_arr
    delta_arr[~np.isfinite(y_real_arr)] = np.nan

    df = pd.DataFrame(feat_data, columns=feature_cols)
    df["global_idx"]        = np.arange(args.start_idx, args.start_idx + n, dtype=int)
    df["segment_idx"]       = np.arange(n, dtype=int)
    df["t_s"]               = np.arange(n, dtype=float) * float(args.dt)
    df["y_sim_closed_loop"] = y_sim_arr
    df["u_cmd"]             = u_cmd_arr
    df["e"]                 = err_arr
    df["reference"]         = ref_arr
    df["reference_source"]  = reference_source
    df["y_real"]            = y_real_arr
    df["delta"]             = delta_arr
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)

    out_path = resolve_path(".") / args.out_csv if not Path(args.out_csv).is_absolute() else Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(f"[done] saved to {out_path}")
    print(f"[info] rows={len(df)} (before dropna={n})")
    print(f"[info] features={len(feature_cols)}")
    print(
        "[info] delta stats =",
        {
            "mean": float(df["delta"].mean()),
            "std": float(df["delta"].std()),
            "min": float(df["delta"].min()),
            "max": float(df["delta"].max()),
        },
    )


if __name__ == "__main__":
    main()
