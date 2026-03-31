"""
End-to-end SAF simulator fusion pipeline.

Runs all six stages and writes a summary report with metrics and plots.

Stages:
  1  closed_loop   Build closed-loop replay dataset from plant data
  2  calibrate     Find theta (alpha_y, alpha_u) that minimise short-horizon MSE
  3  train_dataset Rebuild short-horizon windows with calibrated theta
  4  train_gp      Train the residual GP/SVGP model
  5  evaluate      Evaluate nominal / calibrated / fused over H-step windows
  6  report        Compile summary figure and metrics table

Resume from a stage (all earlier outputs must exist):
    python fusion/experiments/run_pipeline.py --horizon 20 --start_from calibrate

Example full run:
    python fusion/experiments/run_pipeline.py \\
        --horizon 20 \\
        --model_type svgp \\
        --epochs 60 \\
        --num_inducing 256 \\
        --kernel matern32

Alternative training source: build_continuous_rollout_dataset.py runs the ARX
continuously on its own y_pred so the GP learns to correct rollout drift.
Build that dataset manually and pass its path via --start_from train_gp.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

STAGE_NAMES = ["closed_loop", "calibrate", "train_dataset", "train_gp", "evaluate", "report"]
STAGE_IDX = {name: i for i, name in enumerate(STAGE_NAMES)}


# Helpers.

def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _banner(msg: str) -> None:
    bar = "=" * 60
    print(f"\n{bar}")
    print(f"  [{_ts()}]  {msg}")
    print(f"{bar}")


def _info(msg: str) -> None:
    print(f"  [{_ts()}] {msg}")


def _run(cmd: list[str], log_path: Path, capture: bool = False) -> str:
    """Run a subprocess, write output to log_path, and optionally return stdout.

    Raises RuntimeError on non-zero exit.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    captured: list[str] = []

    with open(log_path, "w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(PROJECT_ROOT),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write("    " + line)
            log_fh.write(line)
            if capture:
                captured.append(line)
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}):\n  {' '.join(cmd)}\n"
            f"  Full log: {log_path}"
        )

    return "".join(captured)


def _python(*args: str) -> list[str]:
    # -u disables output buffering so print() lines arrive immediately.
    return [sys.executable, "-u"] + list(args)


# Argument parsing.

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="End-to-end SAF simulator fusion pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Stages: closed_loop -> calibrate -> train_dataset -> train_gp -> evaluate -> report
            Use --start_from <stage_name> to skip earlier stages.
        """),
    )

    # Core.
    p.add_argument("--horizon", type=int, required=True, help="Prediction horizon H")
    p.add_argument(
        "--start_from",
        choices=STAGE_NAMES,
        default="closed_loop",
        help="Resume pipeline from this stage (all earlier outputs must exist)",
    )

    # Dataset building.
    p.add_argument(
        "--replay_start_row", type=int, default=50000,
        help=(
            "First plant row for the closed-loop replay (0-indexed). "
            "Default 50000 skips the first 50 k rows."
        ),
    )
    p.add_argument(
        "--replay_max_rows", type=int, default=50000,
        help=(
            "Total plant rows to use (training + evaluation). "
            "The last --eval_rows are held out. Use 0 for all remaining rows."
        ),
    )
    p.add_argument(
        "--eval_rows", type=int, default=2000,
        help=(
            "Rows at the end of the replay region held out as a test set. "
            "Set to 0 to disable (evaluation reuses training data, giving optimistic metrics)."
        ),
    )
    p.add_argument("--stride", type=int, default=1,
                   help="Window stride for the short-horizon builder")
    p.add_argument("--max_windows_calibrate", type=int, default=500,
                   help="Max windows used for theta calibration (0 = all)")
    p.add_argument("--alpha_y_min", type=float, default=0.0,
                   help="Lower bound for alpha_y search. 0.0 allows full AR-memory suppression.")
    p.add_argument("--alpha_y_max", type=float, default=2.0)
    p.add_argument("--alpha_u_min", type=float, default=0.5)
    p.add_argument("--alpha_u_max", type=float, default=1.5)

    # GP model.
    p.add_argument("--model_type", choices=["exact_gp", "svgp"], default="svgp")
    p.add_argument("--kernel", choices=["rbf", "matern32", "matern52"], default="matern32")
    p.add_argument("--num_inducing", type=int, default=256,
                   help="SVGP: number of inducing points")
    p.add_argument("--epochs", type=int, default=60,
                   help="SVGP: training epochs")
    p.add_argument("--lr", type=float, default=3e-3,
                   help="SVGP: learning rate")
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--early_stopping_patience", type=int, default=10)
    p.add_argument("--activity_quantile", type=float, default=0.0,
                   help="Activity quantile filter for GP training windows")

    # Evaluation.
    p.add_argument("--max_eval_windows", type=int, default=0,
                   help="Limit evaluation to this many windows (0 = all)")
    p.add_argument("--eval_activity_quantile", type=float, default=0.0)
    p.add_argument(
        "--eval_start_row", type=int, default=None,
        help=(
            "If set, build a separate test dataset from this raw-data start row. "
            "--eval_end_row must also be set."
        ),
    )
    p.add_argument(
        "--eval_end_row", type=int, default=None,
        help="Raw-data end row for the separate evaluation dataset (used with --eval_start_row).",
    )
    p.add_argument(
        "--rollout_mode",
        choices=["open_loop", "corrected", "one_step"],
        default="open_loop",
        help=(
            "open_loop: simulator advances on y_sim; GP correction not fed back. "
            "corrected: y_fused fed back each step (production-like). "
            "one_step: state reinit from measured row every step (oracle upper bound)."
        ),
    )
    p.add_argument(
        "--fusion_mode",
        choices=["additive", "blended", "gp_only"],
        default="additive",
        help=(
            "additive: y_fused = y_sim + GP(x); GP trained on residual delta (default). "
            "blended: y_fused = alpha*y_sim + (1-alpha)*GP(x); GP trained on y_real. "
            "gp_only: y_fused = GP(x); equivalent to blended with alpha=0."
        ),
    )
    p.add_argument(
        "--blend_alpha",
        type=float,
        default=0.5,
        help="Blending weight for --fusion_mode blended. 0.0 = GP only, 1.0 = simulator only.",
    )
    p.add_argument(
        "--target_mode",
        choices=["residual", "direct_output"],
        default="residual",
        help=(
            "residual: SVGP trained on delta = y_real - y_sim (default). "
            "direct_output: SVGP trained on y_real directly (required for blended/gp_only)."
        ),
    )
    p.add_argument(
        "--system_config",
        type=str,
        default=None,
        help=(
            "Path to a system JSON config (e.g. configs/saf_default.json). "
            "When omitted the pipeline uses the SAF defaults."
        ),
    )

    p.add_argument(
        "--context_window",
        type=int,
        default=20,
        help="Steps of prior y_real to average for y_real_local_mean feature. 0 = disable.",
    )

    # Output.
    p.add_argument(
        "--out_dir", type=str, default=None,
        help="Pipeline output root (default: fusion/output/pipeline/H{H})",
    )

    return p.parse_args()


# Stage runners.

def stage_closed_loop(out_dir: Path, log_dir: Path, args: argparse.Namespace) -> Path:
    _banner("Stage 1 / 6, Build closed-loop replay dataset")
    replay_csv = out_dir / "csv" / "closed_loop_replay_dataset.csv"
    replay_csv.parent.mkdir(parents=True, exist_ok=True)

    start    = args.replay_start_row
    total    = args.replay_max_rows
    holdout  = args.eval_rows if args.eval_rows > 0 else 0
    train_rows = (total - holdout) if total > 0 else None  # None = all
    end      = (start + train_rows) if train_rows is not None else None

    cmd = _python(
        "fusion/experiments/build_closed_loop_replay_dataset.py",
        "--out_csv",    str(replay_csv),
        "--start_idx",  str(start),
    )
    if end is not None:
        cmd += ["--end_idx", str(end)]

    _info(
        f"Training rows: {start} – {end if end is not None else 'end'}  "
        f"({train_rows if train_rows is not None else 'all'} rows, "
        f"{holdout} held out for evaluation)"
    )

    _run(cmd, log_dir / "01_closed_loop.log")
    _info(f"Output: {replay_csv}")
    return replay_csv


def stage_calibrate(
    H: int,
    replay_csv: Path,
    out_dir: Path,
    log_dir: Path,
    args: argparse.Namespace,
) -> tuple[float, float]:
    _banner("Stage 2 / 6, Calibrate theta on short-horizon windows")

    # The short-horizon builder always writes to this fixed path.
    default_h_csv = Path(f"fusion/output/csv/closed_loop_replay_dataset_H{H}.csv")
    nominal_csv   = out_dir / "csv" / f"closed_loop_replay_dataset_H{H}_nominal.csv"
    nominal_csv.parent.mkdir(parents=True, exist_ok=True)

    _info("Building nominal short-horizon windows (theta=1.0, 1.0).")
    _run(
        _python(
            "fusion/experiments/build_short_horizon_replay_dataset.py",
            "--measured_state_csv", str(replay_csv),
            "--horizon", str(H),
            "--stride", str(args.stride),
            "--theta_alpha_y", "1.0",
            "--theta_alpha_u", "1.0",
            "--context_window", str(args.context_window),
        ),
        log_dir / "02a_nominal_windows.log",
    )
    shutil.copy2(default_h_csv, nominal_csv)
    _info(f"Nominal windows saved: {nominal_csv}")

    per_window_csv = out_dir / "calibration" / "theta_calibration_windows.csv"
    theta_json     = out_dir / "calibration" / "theta_star.json"
    per_window_csv.parent.mkdir(parents=True, exist_ok=True)

    _info("Optimising theta.")
    calibrate_out = _run(
        _python(
            "fusion/experiments/calibrate_theta.py",
            "--horizon", str(H),
            "--dataset_csv", str(nominal_csv),
            "--max_windows", str(args.max_windows_calibrate),
            "--alpha_y_min", str(args.alpha_y_min),
            "--alpha_y_max", str(args.alpha_y_max),
            "--alpha_u_min", str(args.alpha_u_min),
            "--alpha_u_max", str(args.alpha_u_max),
            "--out_csv", str(per_window_csv),
        ),
        log_dir / "02b_calibrate_theta.log",
        capture=True,
    )

    m_y = re.search(r"alpha_y\*\s*=\s*([\d.eE+\-]+)", calibrate_out)
    m_u = re.search(r"alpha_u\*\s*=\s*([\d.eE+\-]+)", calibrate_out)
    if not m_y or not m_u:
        raise RuntimeError(
            "Could not parse calibrated theta from calibrate_theta.py output.\n"
            f"See log: {log_dir / '02b_calibrate_theta.log'}"
        )
    alpha_y = float(m_y.group(1))
    alpha_u = float(m_u.group(1))

    theta_json.write_text(
        json.dumps({"alpha_y": alpha_y, "alpha_u": alpha_u}, indent=2),
        encoding="utf-8",
    )
    _info(f"theta*  alpha_y={alpha_y:.6f}  alpha_u={alpha_u:.6f}")
    _info(f"Saved:  {theta_json}")
    return alpha_y, alpha_u


def stage_train_dataset(
    H: int,
    replay_csv: Path,
    alpha_y: float,
    alpha_u: float,
    log_dir: Path,
    args: argparse.Namespace,
) -> Path:
    _banner("Stage 3 / 6, Build short-horizon dataset with calibrated theta")
    _run(
        _python(
            "fusion/experiments/build_short_horizon_replay_dataset.py",
            "--measured_state_csv", str(replay_csv),
            "--horizon", str(H),
            "--stride", str(args.stride),
            "--theta_alpha_y", str(alpha_y),
            "--theta_alpha_u", str(alpha_u),
            "--context_window", str(args.context_window),
        ),
        log_dir / "03_train_dataset.log",
    )
    dataset_csv = Path(f"fusion/output/csv/closed_loop_replay_dataset_H{H}.csv")
    _info(f"Output: {dataset_csv}")
    return dataset_csv


def stage_train_gp(
    H: int,
    dataset_csv: Path,
    out_dir: Path,
    log_dir: Path,
    args: argparse.Namespace,
) -> Path:
    _banner("Stage 4 / 6, Train residual GP model")
    suffix   = "pt" if args.model_type == "svgp" else "joblib"
    model_out = out_dir / "models" / f"residual_{args.model_type}_H{H}.{suffix}"
    model_out.parent.mkdir(parents=True, exist_ok=True)

    cmd = _python(
        "fusion/train_models/train_residual_model.py",
        "--dataset_csv", str(dataset_csv),
        "--model_out",   str(model_out),
        "--model_type",  args.model_type,
        "--kernel",      args.kernel,
    )
    if args.model_type == "svgp":
        cmd += [
            "--num_inducing",           str(args.num_inducing),
            "--epochs",                 str(args.epochs),
            "--lr",                     str(args.lr),
            "--batch_size",             str(args.batch_size),
            "--early_stopping_patience", str(args.early_stopping_patience),
        ]
    if args.activity_quantile > 0:
        cmd += ["--activity_quantile", str(args.activity_quantile)]
    cmd += ["--target_mode", args.target_mode]
    if args.system_config:
        cmd += ["--system_config", args.system_config]

    _run(cmd, log_dir / "04_train_gp.log")
    _info(f"Model saved: {model_out}")
    return model_out


def stage_evaluate(
    H: int,
    model_out: Path,
    alpha_y: float,
    alpha_u: float,
    replay_csv: Path,
    log_dir: Path,
    args: argparse.Namespace,
) -> Path:
    """Return the directory that evaluate_short_horizon.py wrote results into."""
    _banner("Stage 5 / 6, Short-horizon evaluation")

    eval_dataset_csv: Path | None = None

    # Determine the eval region.
    # Explicit --eval_start_row/--eval_end_row takes priority.
    # Otherwise auto-compute from the held-out tail of the replay region.
    _eval_start: int | None = args.eval_start_row
    _eval_end:   int | None = args.eval_end_row

    if _eval_start is None and args.eval_rows > 0 and args.replay_max_rows > 0:
        _total_end  = args.replay_start_row + args.replay_max_rows
        _eval_start = _total_end - args.eval_rows
        _eval_end   = _total_end
        _info(
            f"Auto held-out eval region: raw rows {_eval_start}–{_eval_end} "
            f"({args.eval_rows} rows)"
        )

    # Build a separate dataset from the eval region.
    if _eval_start is not None and _eval_end is not None:
        _info(f"Building separate test dataset: rows {_eval_start}–{_eval_end}.")
        eval_replay_csv = Path("fusion/output/csv/eval_replay_dataset.csv")

        # Step A: closed-loop replay for the test region.
        cl_cmd = _python(
            "fusion/experiments/build_closed_loop_replay_dataset.py",
            "--out_csv",   str(eval_replay_csv),
            "--start_idx", str(_eval_start),
            "--end_idx",   str(_eval_end),
        )
        _run(cl_cmd, log_dir / "05a_eval_closed_loop.log")

        # Step B: short-horizon windows from the test replay.
        _run(
            _python(
                "fusion/experiments/build_short_horizon_replay_dataset.py",
                "--measured_state_csv", str(eval_replay_csv),
                "--horizon",            str(H),
                "--stride",             str(args.stride),
                "--theta_alpha_y",      str(alpha_y),
                "--theta_alpha_u",      str(alpha_u),
                "--out_csv", f"fusion/output/csv/eval_replay_dataset_H{H}.csv",
                "--context_window",     str(args.context_window),
            ),
            log_dir / "05b_eval_windows.log",
        )
        eval_dataset_csv = Path(
            f"fusion/output/csv/eval_replay_dataset_H{H}.csv"
        )
        _info(f"Test dataset: {eval_dataset_csv}")

    cmd = _python(
        "fusion/experiments/evaluate_short_horizon.py",
        "--horizon",       str(H),
        "--gp_model",      str(model_out),
        "--fused_alpha_y", str(alpha_y),
        "--fused_alpha_u", str(alpha_u),
        "--rollout_mode",  args.rollout_mode,
        "--fusion_mode",   args.fusion_mode,
        "--blend_alpha",   str(args.blend_alpha),
    )
    if eval_dataset_csv is not None:
        cmd += ["--dataset_csv", str(eval_dataset_csv)]
    if args.max_eval_windows > 0:
        cmd += ["--max_windows", str(args.max_eval_windows)]
    if args.eval_activity_quantile > 0:
        cmd += ["--activity_quantile", str(args.eval_activity_quantile)]
    if args.system_config:
        cmd += ["--system_config", args.system_config]

    _run(cmd, log_dir / "05_evaluate.log")

    # Mirror evaluate_short_horizon.py output dir logic.
    rollout = args.rollout_mode
    fusion  = args.fusion_mode
    if rollout == "open_loop" and fusion == "additive":
        eval_h_dir = Path(f"fusion/output/eval/H{H}")
    else:
        eval_h_dir = Path(f"fusion/output/eval/H{H}_{rollout}_{fusion}")
    _info(f"Evaluation results: {eval_h_dir}")
    return eval_h_dir


# Summary report.

def stage_report(
    H: int,
    alpha_y: float,
    alpha_u: float,
    eval_h_dir: Path,       # fusion/output/eval/H{H}
    out_dir: Path,
    dataset_csv: Path,
    args: argparse.Namespace,
) -> None:
    _banner("Stage 6 / 6, Generate summary report")

    report_dir = out_dir / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    metrics_csv = eval_h_dir / "window_metrics.csv"
    if not metrics_csv.exists():
        _info(f"[warn] {metrics_csv} not found, skipping report.")
        return

    df_metrics  = pd.read_csv(metrics_csv)
    df_dataset  = pd.read_csv(dataset_csv) if dataset_csv.exists() else pd.DataFrame()

    # Aggregate scalars.
    agg: dict[str, dict[str, float]] = {}
    for metric in ("mse", "mae", "rmse"):
        agg[metric] = {
            "nominal":    float(df_metrics[f"{metric}_nominal"].mean()),
            "calibrated": float(df_metrics[f"{metric}_calibrated"].mean()),
            "fused":      float(df_metrics[f"{metric}_fused"].mean()),
        }

    improvement_pct = (
        (df_metrics["mse_calibrated"] - df_metrics["mse_fused"])
        / (df_metrics["mse_calibrated"].abs() + 1e-12)
        * 100.0
    )
    pct_better_mse = float((df_metrics["mse_fused"] < df_metrics["mse_calibrated"]).mean() * 100)
    pct_better_mae = float((df_metrics["mae_fused"] < df_metrics["mae_calibrated"]).mean() * 100)

    # Colour scheme.
    C = {"Nominal": "#4477AA", "Calibrated": "#EE6677", "Fused (GP)": "#228833"}
    METHODS = ["Nominal", "Calibrated", "Fused (GP)"]
    COLS    = ["nominal", "calibrated", "fused"]

    fig = plt.figure(figsize=(18, 14))
    fig.suptitle(
        f"SAF Fusion Pipeline, H={H}  |  "
        f"α_y={alpha_y:.4f}, α_u={alpha_u:.4f}  |  "
        f"{args.model_type} / {args.kernel}  |  {args.rollout_mode}",
        fontsize=13, fontweight="bold",
    )
    gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35)

    def _bar_panel(ax, metric_key: str, title: str) -> None:
        vals = [agg[metric_key][c] for c in COLS]
        bars = ax.bar(
            METHODS, vals,
            color=[C[m] for m in METHODS],
            width=0.55, edgecolor="k", linewidth=0.5,
        )
        ax.set_title(title)
        ax.set_ylabel(metric_key.upper())
        ax.tick_params(axis="x", labelsize=8)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v * 1.02, f"{v:.4f}",
                ha="center", va="bottom", fontsize=7,
            )

    # Panels 1–3: bar charts.
    _bar_panel(fig.add_subplot(gs[0, 0]), "mse",  "Mean window MSE")
    _bar_panel(fig.add_subplot(gs[0, 1]), "mae",  "Mean window MAE")
    _bar_panel(fig.add_subplot(gs[0, 2]), "rmse", "Mean window RMSE")

    # Panel 4: MAE vs horizon step.
    ax4 = fig.add_subplot(gs[1, :2])
    step_csv = eval_h_dir / "step_mae.csv"
    if step_csv.exists():
        df_step = pd.read_csv(step_csv)
        ax4.plot(df_step["step"], df_step["mae_nominal"],    label="Nominal",    color=C["Nominal"])
        ax4.plot(df_step["step"], df_step["mae_calibrated"], label="Calibrated", color=C["Calibrated"])
        ax4.plot(df_step["step"], df_step["mae_fused"],      label="Fused (GP)", color=C["Fused (GP)"])
    else:
        for col, method in zip(COLS, METHODS):
            ax4.axhline(agg["mae"][col], label=f"{method} (window avg)",
                        color=C[method], linestyle="--")
        ax4.text(0.5, 0.92, "step_mae.csv not found, showing window averages",
                 transform=ax4.transAxes, ha="center", fontsize=8, color="gray")
    ax4.set_xlabel("Step in window")
    ax4.set_ylabel("Mean absolute error")
    ax4.set_title(f"MAE vs horizon step  (H={H})")
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.4)

    # Panel 5: window MSE box plot.
    ax5 = fig.add_subplot(gs[1, 2])
    bp = ax5.boxplot(
        [df_metrics[f"mse_{c}"].dropna().to_numpy() for c in COLS],
        labels=["Nominal", "Cal.", "Fused"],
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.5),
        showfliers=False,
    )
    for patch, col in zip(bp["boxes"], COLS):
        patch.set_facecolor(C[{"nominal": "Nominal", "calibrated": "Calibrated", "fused": "Fused (GP)"}[col]])
        patch.set_alpha(0.7)
    ax5.set_title("Window MSE distribution (no outliers)")
    ax5.set_ylabel("MSE")
    ax5.grid(True, axis="y", alpha=0.4)

    # Panel 6: residual (delta) distribution.
    ax6 = fig.add_subplot(gs[2, 0])
    if not df_dataset.empty and "delta" in df_dataset.columns:
        delta = df_dataset["delta"].dropna().to_numpy()
        ax6.hist(delta, bins=60, color=C["Fused (GP)"], alpha=0.7, edgecolor="none")
        ax6.axvline(0, color="black", linewidth=0.8, linestyle="--")
        mu, sigma = float(np.mean(delta)), float(np.std(delta))
        ax6.set_title(f"Training residuals (delta)\nμ={mu:.4f}, σ={sigma:.4f}")
        ax6.set_xlabel("delta = y_real − y_sim")
        ax6.set_ylabel("Count")
        ax6.grid(True, alpha=0.4)
    else:
        ax6.text(0.5, 0.5, "Training dataset not found\n(run from stage train_dataset or earlier)",
                 ha="center", va="center", transform=ax6.transAxes, fontsize=9)
        ax6.set_axis_off()

    # Panel 7: per-window improvement histogram.
    ax7 = fig.add_subplot(gs[2, 1])
    ax7.hist(improvement_pct.dropna().to_numpy(), bins=40,
             color="#AA3377", alpha=0.7, edgecolor="none")
    ax7.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax7.set_title("Per-window MSE improvement\n(Fused vs Calibrated, positive = better)")
    ax7.set_xlabel("Relative improvement (%)")
    ax7.set_ylabel("Count")
    ax7.grid(True, alpha=0.4)
    ax7.text(
        0.97, 0.95,
        f"{pct_better_mse:.1f}% of windows\nimproved",
        transform=ax7.transAxes, ha="right", va="top", fontsize=8,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    # Panel 8: theta calibration per-window loss comparison.
    ax8 = fig.add_subplot(gs[2, 2])
    cal_csv = out_dir / "calibration" / "theta_calibration_windows.csv"
    if cal_csv.exists():
        df_cal = pd.read_csv(cal_csv).sort_values("window_id").reset_index(drop=True)
        x = np.arange(len(df_cal))
        ax8.plot(x, df_cal["mse_nominal"].to_numpy(),
                 label="Nominal", color=C["Nominal"], alpha=0.8)
        ax8.plot(x, df_cal["mse_optimal"].to_numpy(),
                 label="Calibrated θ*", color=C["Calibrated"], alpha=0.8)
        ax8.set_title("Theta calibration: per-window MSE\n(nominal vs θ*)")
        ax8.set_xlabel("Window index")
        ax8.set_ylabel("MSE")
        ax8.legend(fontsize=8)
        ax8.grid(True, alpha=0.4)
    else:
        ax8.text(0.5, 0.5, "Calibration window CSV not found\n(run from stage calibrate or earlier)",
                 ha="center", va="center", transform=ax8.transAxes, fontsize=9)
        ax8.set_axis_off()

    # Save figure.
    fig_path = report_dir / f"pipeline_summary_H{H}.pdf"
    fig.savefig(fig_path, bbox_inches="tight")
    fig.savefig(fig_path.with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    _info(f"Summary figure: {fig_path}")

    # Text metrics table.
    txt_path = report_dir / f"pipeline_metrics_H{H}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 62 + "\n")
        f.write(f"  SAF Fusion Pipeline Summary  |  H={H}\n")
        f.write("=" * 62 + "\n\n")
        f.write(f"  Calibrated theta : alpha_y={alpha_y:.6f}  alpha_u={alpha_u:.6f}\n")
        f.write(f"  GP model type    : {args.model_type}\n")
        f.write(f"  Kernel           : {args.kernel}\n")
        f.write(f"  Windows evaluated: {len(df_metrics)}\n\n")
        f.write(f"  {'Metric':<8}  {'Nominal':>12}  {'Calibrated':>12}  {'Fused (GP)':>12}\n")
        f.write(f"  {'-'*8}  {'-'*12}  {'-'*12}  {'-'*12}\n")
        for metric in ("mse", "mae", "rmse"):
            v = agg[metric]
            f.write(
                f"  {metric.upper():<8}  "
                f"{v['nominal']:>12.6f}  "
                f"{v['calibrated']:>12.6f}  "
                f"{v['fused']:>12.6f}\n"
            )
        f.write("\n")
        f.write("  Fused vs Calibrated:\n")
        f.write(f"    % windows with lower MSE : {pct_better_mse:.1f}%\n")
        f.write(f"    % windows with lower MAE : {pct_better_mae:.1f}%\n")
        f.write(f"    Mean relative MSE change : {float(improvement_pct.mean()):+.2f}%\n")

    _info(f"Metrics table: {txt_path}")
    print()
    print(open(txt_path, encoding="utf-8").read())


# Main------------------------------------------------------------------------------------------

def main() -> None:
    t0   = time.time()
    args = parse_args()
    H    = args.horizon
    start_idx = STAGE_IDX[args.start_from]

    out_dir = Path(args.out_dir) if args.out_dir else Path(f"fusion/output/pipeline/H{H}")
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    _banner(f"SAF Fusion Pipeline  |  H={H}  |  start_from={args.start_from}")
    _info(f"Output root : {out_dir.resolve()}")

    # These are set/loaded at each stage and passed forward.
    replay_csv   = out_dir / "csv" / "closed_loop_replay_dataset.csv"
    dataset_csv  = Path(f"fusion/output/csv/closed_loop_replay_dataset_H{H}.csv")
    theta_json   = out_dir / "calibration" / "theta_star.json"
    model_suffix = "pt" if args.model_type == "svgp" else "joblib"
    model_out    = out_dir / "models" / f"residual_{args.model_type}_H{H}.{model_suffix}"
    eval_h_dir   = Path(f"fusion/output/eval/H{H}")
    alpha_y, alpha_u = 1.0, 1.0

    # Stage 1 closed-loop replay.
    if start_idx <= STAGE_IDX["closed_loop"]:
        replay_csv = stage_closed_loop(out_dir, log_dir, args)
    else:
        fallback = Path("fusion/output/csv/closed_loop_replay_dataset.csv")
        replay_csv = replay_csv if replay_csv.exists() else fallback
        _info(f"[skip] closed_loop , using {replay_csv}")

    # Stage 2: calibrate theta.
    if start_idx <= STAGE_IDX["calibrate"]:
        alpha_y, alpha_u = stage_calibrate(H, replay_csv, out_dir, log_dir, args)
    else:
        if theta_json.exists():
            obj = json.loads(theta_json.read_text(encoding="utf-8"))
            alpha_y, alpha_u = float(obj["alpha_y"]), float(obj["alpha_u"])
            _info(f"[skip] calibrate , loaded from {theta_json}: alpha_y={alpha_y}, alpha_u={alpha_u}")
        else:
            _info("[skip] calibrate , theta_star.json not found, using alpha_y=1.0 alpha_u=1.0")

    # Stage 3 Training dataset.
    if start_idx <= STAGE_IDX["train_dataset"]:
        dataset_csv = stage_train_dataset(H, replay_csv, alpha_y, alpha_u, log_dir, args)
    else:
        _info(f"[skip] train_dataset, using {dataset_csv}")

    # Stage 4 train GP.
    if start_idx <= STAGE_IDX["train_gp"]:
        model_out = stage_train_gp(H, dataset_csv, out_dir, log_dir, args)
    else:
        _info(f"[skip] train_gp , using {model_out}")

    # Stage 5 Evaluate.
    if start_idx <= STAGE_IDX["evaluate"]:
        eval_h_dir = stage_evaluate(H, model_out, alpha_y, alpha_u, replay_csv, log_dir, args)
    else:
        _info(f"[skip] evaluate , reading from {eval_h_dir}")

    # Stage 6 report.
    stage_report(H, alpha_y, alpha_u, eval_h_dir, out_dir, dataset_csv, args)

    elapsed = time.time() - t0
    _banner(f"Pipeline complete in {elapsed:.1f}s  |  outputs in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
