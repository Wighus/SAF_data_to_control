"""
Generate comparison plots for the fusion analysis.

Reads evaluation results from fusion/output/eval/ and produces:
  1. step_mae_comparison.pdf   MAE vs horizon step for all modes
  2. step_mae_relative.pdf     MAE normalised by calibrated-simulator MAE
  3. window_rmse_boxplot.pdf   per-window RMSE distribution
  4. window_mae_cdf.pdf        empirical CDF of per-window MAE
  5. timeline_merged.pdf       merged evaluation timeline
  6. method_<name>.pdf         per-method MAE + RMSE CDF (one per mode)

Plots are saved to fusion/output/plots/.

Usage:
    python fusion/experiments/generate_fusion_plots.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

# Config.

EVAL_ROOT = Path("fusion/output/eval")
PLOT_OUT  = Path("fusion/output/plots")

# (directory-suffix, legend label, colour, linestyle)
MODES = [
    ("H20_one_step_additive",   "Additive GP (single-step reset)",           "#1f77b4", "-"),
    ("H20_open_loop_gp_only",   "GP-only (open-loop)",                       "#ff7f0e", "--"),
    ("H20_corrected_additive",  "Additive GP (open-loop)",                   "#2ca02c", "-."),
    ("H20_open_loop_blended",   "Variance-weighted blended (open-loop)",     "#9467bd", (0,(4,2))),
]

TIMELINE_DIR = EVAL_ROOT / "H20"

plt.rcParams.update({
    "font.family":     "sans-serif",
    "font.size":       9,
    "axes.titlesize":  10,
    "axes.labelsize":  9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


def _cm(x: float) -> float:
    return x / 2.54


def _load_step_mae(dirpath: Path) -> pd.DataFrame | None:
    p = dirpath / "step_mae.csv"
    return pd.read_csv(p) if p.exists() else None


def _load_window_metrics(dirpath: Path) -> pd.DataFrame | None:
    p = dirpath / "window_metrics.csv"
    return pd.read_csv(p) if p.exists() else None


def _load_timeline(dirpath: Path) -> pd.DataFrame | None:
    p = dirpath / "timeline.csv"
    return pd.read_csv(p) if p.exists() else None


# Plot 1: Absolute MAE vs horizon step.

def plot_step_mae(out_dir: Path, eval_root: Path = EVAL_ROOT) -> None:
    fig, ax = plt.subplots(figsize=(_cm(13), _cm(8)))

    # Baseline from first available mode.
    cal_plotted = False
    for suffix, _, _, _ in MODES:
        df = _load_step_mae(eval_root / suffix)
        if df is not None and not cal_plotted:
            ax.plot(df["step"], df["mae_calibrated"],
                    color="#888888", ls=":", lw=1.4, label="Calibrated ARX (baseline)")
            cal_plotted = True
            break

    for suffix, label, color, ls in MODES:
        df = _load_step_mae(eval_root / suffix)
        if df is None:
            print(f"[warn] step_mae.csv not found: {suffix}")
            continue
        ax.plot(df["step"], df["mae_fused"], label=label, color=color, ls=ls, lw=1.8)

    ax.set_xlabel("Horizon step $k$")
    ax.set_ylabel("MAE (m$\\Omega$)")
    ax.set_title("Prediction MAE vs. horizon step")
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout()

    out_path = out_dir / "step_mae_comparison.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out_path}")


# Plot 2: MAE relative to calibrated-ARX baseline.

def plot_step_mae_relative(out_dir: Path, eval_root: Path = EVAL_ROOT) -> None:
    """Plot each method's fused MAE divided by calibrated-ARX MAE.

    1.0 = no improvement. 0.5 = half the simulator error.
    """
    fig, ax = plt.subplots(figsize=(_cm(13), _cm(8)))

    ax.axhline(1.0, color="#888888", ls=":", lw=1.4, label="Calibrated ARX (reference = 1.0)")

    for suffix, label, color, ls in MODES:
        df = _load_step_mae(eval_root / suffix)
        if df is None:
            continue
        rel = df["mae_fused"] / df["mae_calibrated"].replace(0, np.nan)
        ax.plot(df["step"], rel, label=label, color=color, ls=ls, lw=1.8)

    ax.set_xlabel("Horizon step $k$")
    ax.set_ylabel("MAE / calibrated-ARX MAE  (lower is better)")
    ax.set_title("Fusion gain relative to the calibrated simulator")
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.1))
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout()

    out_path = out_dir / "step_mae_relative.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out_path}")


# Plot 3: Per-window RMSE boxplot.

def plot_window_rmse_boxplot(out_dir: Path, eval_root: Path = EVAL_ROOT) -> None:
    data, tick_labels, colors = [], [], []

    for suffix, _, _, _ in MODES:
        df = _load_window_metrics(eval_root / suffix)
        if df is not None:
            data.append(df["rmse_calibrated"].dropna().to_numpy())
            tick_labels.append("Calibrated\nARX")
            colors.append("#cccccc")
            break

    for suffix, label, color, _ in MODES:
        df = _load_window_metrics(eval_root / suffix)
        if df is None:
            continue
        data.append(df["rmse_fused"].dropna().to_numpy())
        tick_labels.append(label.replace(" (", "\n("))
        colors.append(color)

    if not data:
        print("[warn] No data for boxplot")
        return

    fig, ax = plt.subplots(figsize=(_cm(16), _cm(9)))
    bp = ax.boxplot(data, tick_labels=tick_labels, patch_artist=True,
                    showfliers=False,
                    medianprops=dict(color="black", lw=1.5),
                    whiskerprops=dict(lw=0.8),
                    capprops=dict(lw=0.8))

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_ylabel("Per-window RMSE (m$\\Omega$)")
    ax.set_title("Distribution of per-window RMSE across test windows")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.tight_layout()

    out_path = out_dir / "window_rmse_boxplot.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out_path}")


# Plot 4: Per-window MAE empirical CDF.

def plot_window_mae_cdf(out_dir: Path, eval_root: Path = EVAL_ROOT) -> None:
    fig, ax = plt.subplots(figsize=(_cm(13), _cm(8)))

    for suffix, _, _, _ in MODES:
        df = _load_window_metrics(eval_root / suffix)
        if df is not None:
            vals = np.sort(df["mae_calibrated"].dropna().to_numpy())
            ax.plot(vals, np.arange(1, len(vals)+1)/len(vals),
                    color="#888888", ls=":", lw=1.4, label="Calibrated ARX")
            break

    for suffix, label, color, ls in MODES:
        df = _load_window_metrics(eval_root / suffix)
        if df is None:
            continue
        vals = np.sort(df["mae_fused"].dropna().to_numpy())
        ax.plot(vals, np.arange(1, len(vals)+1)/len(vals),
                label=label, color=color, ls=ls, lw=1.8)

    ax.set_xlabel("Per-window MAE (m$\\Omega$)")
    ax.set_ylabel("Empirical CDF")
    ax.set_title("Empirical CDF of per-window MAE")
    ax.legend()
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()

    out_path = out_dir / "window_mae_cdf.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out_path}")


# Plot 5: Merged timeline.

def plot_timeline(out_dir: Path, timeline_dir: Path = TIMELINE_DIR) -> None:
    df = _load_timeline(timeline_dir)
    if df is None:
        print(f"[warn] timeline.csv not found in {timeline_dir}")
        return

    df = (
        df.sort_values(["global_idx", "window_id"])
        .drop_duplicates(subset=["global_idx"], keep="first")
        .reset_index(drop=True)
    )

    t       = df["global_idx"].to_numpy()
    y_real  = df["y_real"].to_numpy(float)
    y_cal   = df["y_cal"].to_numpy(float)
    y_fused = df["y_fused"].to_numpy(float)
    has_std = "y_fused_std" in df.columns
    y_std   = df["y_fused_std"].to_numpy(float) if has_std else None

    fig, axes = plt.subplots(2, 1, figsize=(_cm(18), _cm(13)), sharex=True)

    ax = axes[0]
    ax.plot(t, y_real,  color="black",   lw=0.9, label="Measured", zorder=3)
    ax.plot(t, y_cal,   color="#888888", lw=0.9, ls="--", label="Calibrated ARX", alpha=0.8)
    ax.plot(t, y_fused, color="#1f77b4", lw=1.1, label="GP-fused", zorder=4)
    if y_std is not None:
        ax.fill_between(t, y_fused - 2*y_std, y_fused + 2*y_std,
                        color="#1f77b4", alpha=0.15, label="$\\pm2\\sigma$")
    ax.set_ylabel("Resistance (m$\\Omega$)")
    ax.legend(loc="upper right")
    ax.grid(alpha=0.2, lw=0.5)
    ax.set_title("GP-fused prediction vs. measured resistance over the evaluation region")

    ax2 = axes[1]
    ax2.plot(t, y_cal   - y_real, color="#888888", lw=0.8, ls="--",
             label="Calibrated ARX error", alpha=0.8)
    ax2.plot(t, y_fused - y_real, color="#1f77b4", lw=0.8,
             label="GP-fused error", alpha=0.9)
    ax2.axhline(0, color="black", lw=0.5)
    ax2.set_xlabel("Global timestep index")
    ax2.set_ylabel("Error (m$\\Omega$)")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.2, lw=0.5)

    fig.tight_layout()
    fig.savefig(out_dir / "timeline_merged.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[save] {out_dir / 'timeline_merged.pdf'}")


# Plot 6: Per-method detail panels.

def plot_method_windows(out_dir: Path, eval_root: Path = EVAL_ROOT) -> None:
    for suffix, label, color, ls in MODES:
        step_df = _load_step_mae(eval_root / suffix)
        wm_df   = _load_window_metrics(eval_root / suffix)
        if step_df is None or wm_df is None:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(_cm(18), _cm(7)))

        ax = axes[0]
        ax.plot(step_df["step"], step_df["mae_calibrated"],
                color="#888888", lw=1.2, ls=":", label="Calibrated ARX")
        ax.plot(step_df["step"], step_df["mae_fused"],
                color=color, lw=1.8, ls=ls, label=label)
        ax.set_xlabel("Horizon step $k$")
        ax.set_ylabel("MAE (m$\\Omega$)")
        ax.set_title("MAE vs. step")
        ax.legend()
        ax.grid(axis="y", alpha=0.25, lw=0.5)

        ax2 = axes[1]
        cal_rmse = np.sort(wm_df["rmse_calibrated"].dropna().to_numpy())
        ax2.plot(cal_rmse, np.arange(1, len(cal_rmse)+1)/len(cal_rmse),
                 color="#888888", lw=1.2, ls=":", label="Calibrated ARX")
        fused_rmse = np.sort(wm_df["rmse_fused"].dropna().to_numpy())
        ax2.plot(fused_rmse, np.arange(1, len(fused_rmse)+1)/len(fused_rmse),
                 color=color, lw=1.8, ls=ls, label=label)
        ax2.set_xlabel("Per-window RMSE (m$\\Omega$)")
        ax2.set_ylabel("Empirical CDF")
        ax2.set_title("RMSE CDF")
        ax2.legend()
        ax2.grid(alpha=0.25, lw=0.5)

        fig.suptitle(label, fontsize=10)
        fig.tight_layout()

        safe_name = suffix.replace("H20_", "")
        out_path = out_dir / f"method_{safe_name}.pdf"
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        print(f"[save] {out_path}")


# Main.

def main() -> None:
    p = argparse.ArgumentParser(description="Generate fusion comparison plots.")
    p.add_argument("--eval_root", type=str, default=str(EVAL_ROOT))
    p.add_argument("--out_dir",   type=str, default=str(PLOT_OUT))
    args = p.parse_args()

    eval_root    = Path(args.eval_root)
    plot_out     = Path(args.out_dir)
    timeline_dir = eval_root / "H20"

    plot_out.mkdir(parents=True, exist_ok=True)

    plot_step_mae(plot_out, eval_root)
    plot_step_mae_relative(plot_out, eval_root)
    plot_window_rmse_boxplot(plot_out, eval_root)
    plot_window_mae_cdf(plot_out, eval_root)
    plot_timeline(plot_out, timeline_dir)
    plot_method_windows(plot_out, eval_root)

    print(f"\nAll plots saved to {plot_out}")


if __name__ == "__main__":
    main()
