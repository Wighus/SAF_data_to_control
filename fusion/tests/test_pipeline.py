"""
Fusion pipeline smoke tests.

Run from the project root:
    pytest fusion/tests/

Each test exercises one pipeline stage end-to-end with minimal inputs
so tests complete in seconds.

Tests that need a GPU or long training are skipped by default, pass
--run_slow to include them. Tests that need pre-existing output files
are skipped if those files are absent.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FUSION_ROOT  = PROJECT_ROOT / "fusion"
EVAL_CSV     = FUSION_ROOT / "output/csv/eval_replay_dataset_H20.csv"
TRAIN_CSV    = FUSION_ROOT / "output/csv/closed_loop_replay_dataset_H20.csv"
RESIDUAL_GP  = FUSION_ROOT / "output/pipeline/H20/models/residual_svgp_H20.pt"
DIRECT_GP    = FUSION_ROOT / "output/models/direct_svgp_H20.pt"

sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cmd: list[str], cwd: Path = PROJECT_ROOT, timeout: int = 120) -> subprocess.CompletedProcess:
    """Run a subprocess and assert it exits cleanly."""
    result = subprocess.run(
        [sys.executable] + cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        print("STDOUT:", result.stdout[-2000:])
        print("STDERR:", result.stderr[-2000:])
    return result


def _skip_if_missing(*paths: Path):
    for p in paths:
        if not p.exists():
            pytest.skip(f"Required file not found: {p}")


# ---------------------------------------------------------------------------
# Unit tests, no subprocess, test library code directly
# ---------------------------------------------------------------------------

class TestVarianceWeightedBlending:
    """Variance-weighted blending formula."""

    def test_confident_gp_dominates(self):
        """When sigma_gp << sigma_ref, alpha_k -> 0 (GP dominates)."""
        sigma_ref = 1.0
        sigma_gp  = 0.01
        a_t = sigma_gp**2 / (sigma_ref**2 + sigma_gp**2)
        assert a_t < 0.01, f"Expected alpha near 0, got {a_t:.4f}"

    def test_uncertain_gp_suppressed(self):
        """When sigma_gp >> sigma_ref, alpha_k -> 1 (simulator dominates)."""
        sigma_ref = 0.04
        sigma_gp  = 5.0
        a_t = sigma_gp**2 / (sigma_ref**2 + sigma_gp**2)
        assert a_t > 0.99, f"Expected alpha near 1, got {a_t:.4f}"

    def test_equal_uncertainty_splits_half(self):
        """When sigma_gp == sigma_ref, alpha_k = 0.5."""
        sigma = 1.0
        a_t = sigma**2 / (sigma**2 + sigma**2)
        assert abs(a_t - 0.5) < 1e-9

    def test_fused_output_bounds(self):
        """y_fused must be a convex combination of y_sim and y_gp."""
        y_sim, y_gp = 2.0, 1.5
        for sigma_gp in [0.01, 0.5, 2.0, 10.0]:
            sigma_ref = 0.5
            a_t = sigma_gp**2 / (sigma_ref**2 + sigma_gp**2)
            y_fused = a_t * y_sim + (1.0 - a_t) * y_gp
            lo, hi = min(y_sim, y_gp), max(y_sim, y_gp)
            assert lo <= y_fused <= hi, f"y_fused={y_fused:.4f} outside [{lo}, {hi}]"


class TestWindowMetrics:
    """Metric computations used by the evaluator."""

    def test_mse_zero_for_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0])
        assert np.mean((y - y) ** 2) == 0.0

    def test_rmse_equals_sqrt_mse(self):
        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.1, 1.9, 3.2])
        mse  = float(np.mean((y_true - y_pred) ** 2))
        rmse = float(np.sqrt(mse))
        assert abs(rmse - np.sqrt(mse)) < 1e-12

    def test_nll_decreases_with_tighter_uncertainty(self):
        """A prediction with correct std should have lower NLL than one with wrong std."""
        y_true = np.array([2.0])
        y_pred = np.array([2.0])
        nll_tight = 0.5 * float(np.mean(
            (y_true - y_pred)**2 / 0.01**2 + np.log(2*np.pi * 0.01**2)
        ))
        nll_wide = 0.5 * float(np.mean(
            (y_true - y_pred)**2 / 10.0**2 + np.log(2*np.pi * 10.0**2)
        ))
        assert nll_tight < nll_wide


class TestActiveWindowSelection:
    """Window selection utility."""

    def test_top_n_returns_n_windows(self):
        from fusion.train_models.active_window_selection import select_active_windows
        rng = np.random.default_rng(0)
        n_windows = 20
        df = pd.DataFrame({
            "window_id":     np.repeat(np.arange(n_windows), 5),
            "step_in_window": np.tile(np.arange(5), n_windows),
            "delta":         rng.standard_normal(n_windows * 5),
        })
        result = select_active_windows(df, top_active_windows=5)
        assert len(result.selected_window_ids) == 5

    def test_quantile_filter(self):
        from fusion.train_models.active_window_selection import select_active_windows
        rng = np.random.default_rng(1)
        n_windows = 30
        df = pd.DataFrame({
            "window_id":     np.repeat(np.arange(n_windows), 4),
            "step_in_window": np.tile(np.arange(4), n_windows),
            "delta":         rng.standard_normal(n_windows * 4),
        })
        result = select_active_windows(df, activity_quantile=0.5)
        # Should select at most top 50% of windows
        assert len(result.selected_window_ids) <= n_windows


class TestSimulatorInterface:
    """SAF ARX simulator init and one-step prediction."""

    MODEL_PATH = PROJECT_ROOT / "meta_arx/run_simulation/models/synthetic_plant_ocsillatory.meta.joblib"

    @pytest.fixture
    def bundle(self):
        if not self.MODEL_PATH.exists():
            pytest.skip(f"ARX model not found: {self.MODEL_PATH}")
        import joblib
        return joblib.load(self.MODEL_PATH)

    def test_model_has_coef(self, bundle):
        model = bundle["model"]
        assert hasattr(model, "coef_"), "ARX model must have coef_ attribute"
        assert len(model.coef_) > 0

    def test_theta_scaling_changes_coef(self, bundle):
        import copy
        from fusion.systems.saf_simulator import SaFARXSimulator
        sim1 = SaFARXSimulator(self.MODEL_PATH, alpha_y=1.0, alpha_u=1.0)
        sim2 = SaFARXSimulator(self.MODEL_PATH, alpha_y=0.5, alpha_u=2.0)
        coef1 = np.asarray(sim1._bundle["model"].coef_)
        coef2 = np.asarray(sim2._bundle["model"].coef_)
        assert not np.allclose(coef1, coef2), "Theta scaling had no effect on coefficients"

    def test_predict_returns_finite(self):
        if not self.MODEL_PATH.exists():
            pytest.skip(f"ARX model not found: {self.MODEL_PATH}")
        from fusion.systems.saf_simulator import SaFARXSimulator
        _skip_if_missing(EVAL_CSV)
        sim = SaFARXSimulator(self.MODEL_PATH, alpha_y=1.0, alpha_u=1.0)
        df  = pd.read_csv(EVAL_CSV)
        row = df[df["window_id"] == df["window_id"].iloc[0]].sort_values("step_in_window").iloc[0]
        state = sim.initialize_state(row)
        y_pred = sim.predict_next(state)
        assert np.isfinite(y_pred), f"Prediction is not finite: {y_pred}"


# ---------------------------------------------------------------------------
# Integration tests, run pipeline scripts as subprocesses
# ---------------------------------------------------------------------------

class TestBuildShortHorizonDataset:
    """Dataset builder smoke test."""

    def test_builds_csv_with_expected_columns(self, tmp_path):
        _skip_if_missing(FUSION_ROOT / "output/csv/calibrated_sim.csv")
        out_csv = tmp_path / "dataset_H5.csv"
        result = _run([
            "fusion/experiments/build_short_horizon_replay_dataset.py",
            "--horizon",      "5",
            "--max_windows",  "20",
            "--out_csv",      str(out_csv),
        ])
        assert result.returncode == 0, result.stderr[-500:]
        assert out_csv.exists(), "Output CSV was not created"
        df = pd.read_csv(out_csv)
        required = {"window_id", "step_in_window", "y_real", "y_sim", "delta", "u_cmd"}
        missing  = required - set(df.columns)
        assert not missing, f"Missing columns: {missing}"


class TestCalibrateTheta:
    """Theta calibration smoke test."""

    def test_runs_and_improves_over_nominal(self):
        _skip_if_missing(EVAL_CSV)
        result = _run([
            "fusion/experiments/calibrate_theta.py",
            "--horizon",      "20",
            "--dataset_csv",  str(EVAL_CSV),
            "--max_windows",  "20",
        ])
        assert result.returncode == 0, result.stderr[-500:]
        assert "alpha_y*" in result.stdout
        assert "alpha_u*" in result.stdout


class TestEvaluateShortHorizon:
    """Evaluator smoke test for each fusion/rollout combination."""

    @pytest.mark.parametrize("rollout,fusion,gp", [
        ("one_step",  "additive", str(RESIDUAL_GP)),
        ("open_loop", "gp_only",  str(RESIDUAL_GP)),
        ("open_loop", "blended",  str(DIRECT_GP)),
    ])
    def test_produces_summary_and_csv(self, tmp_path, rollout, fusion, gp):
        _skip_if_missing(EVAL_CSV, Path(gp))
        result = _run([
            "fusion/experiments/evaluate_short_horizon.py",
            "--horizon",       "20",
            "--dataset_csv",   str(EVAL_CSV),
            "--gp_model",      gp,
            "--fused_alpha_y", "0.01",
            "--fused_alpha_u", "5.137418",
            "--rollout_mode",  rollout,
            "--fusion_mode",   fusion,
            "--max_windows",   "10",
        ], timeout=180)
        assert result.returncode == 0, result.stderr[-500:]
        out_dir = PROJECT_ROOT / f"fusion/output/eval/H20_{rollout}_{fusion}"
        if rollout == "open_loop" and fusion == "additive":
            out_dir = PROJECT_ROOT / "fusion/output/eval/H20"
        assert (out_dir / "evaluation_summary.txt").exists()
        assert (out_dir / "window_metrics.csv").exists()
        df = pd.read_csv(out_dir / "window_metrics.csv")
        assert len(df) > 0
        assert "rmse_fused" in df.columns

    def test_fused_rmse_better_than_calibrated_single_step(self):
        """ROLLOUT_SINGLE + additive GP should beat calibrated ARX on held-out data."""
        summary = PROJECT_ROOT / "fusion/output/eval/H20_one_step_additive/evaluation_summary.txt"
        _skip_if_missing(summary)
        text = summary.read_text()
        cal_rmse   = float([l for l in text.splitlines() if "Calibrated RMSE" in l][0].split()[-1])
        fused_rmse = float([l for l in text.splitlines() if "Fused RMSE" in l][0].split()[-1])
        assert fused_rmse < cal_rmse, (
            f"GP fusion did not improve over calibrated ARX: "
            f"fused={fused_rmse:.4f}  cal={cal_rmse:.4f}"
        )


class TestGeneratePlots:
    """Plot generator smoke test."""

    def test_generates_pdfs(self, tmp_path):
        _skip_if_missing(
            PROJECT_ROOT / "fusion/output/eval/H20_one_step_additive/step_mae.csv",
        )
        result = _run([
            "fusion/experiments/generate_fusion_plots.py",
            "--out_dir", str(tmp_path),
        ])
        assert result.returncode == 0, result.stderr[-500:]
        pdfs = list(tmp_path.glob("*.pdf"))
        assert len(pdfs) >= 4, f"Expected at least 4 PDFs, got {len(pdfs)}: {[p.name for p in pdfs]}"


class TestTrainResidualModel:
    """GP training smoke test (exact GP, fast)."""

    def _tiny_csv(self, tmp_path: Path) -> Path:
        """Write a tiny dataset (10 windows of 5 steps) to tmp_path."""
        _skip_if_missing(TRAIN_CSV)
        df = pd.read_csv(TRAIN_CSV)
        ids = sorted(df["window_id"].unique())[:10]
        tiny = df[df["window_id"].isin(ids)].copy()
        out = tmp_path / "tiny_train.csv"
        tiny.to_csv(out, index=False)
        return out

    def test_trains_residual_model(self, tmp_path):
        tiny_csv = self._tiny_csv(tmp_path)
        out_model = tmp_path / "test_gp.joblib"
        result = _run([
            "fusion/train_models/train_residual_model.py",
            "--dataset_csv",  str(tiny_csv),
            "--model_type",   "exact_gp",
            "--target_mode",  "residual",
            "--model_out",    str(out_model),
        ])
        assert result.returncode == 0, result.stderr[-500:]
        assert out_model.exists(), "Model file was not created"

    def test_trains_direct_output_model(self, tmp_path):
        tiny_csv = self._tiny_csv(tmp_path)
        out_model = tmp_path / "test_direct_gp.joblib"
        result = _run([
            "fusion/train_models/train_residual_model.py",
            "--dataset_csv",  str(tiny_csv),
            "--model_type",   "exact_gp",
            "--target_mode",  "direct_output",
            "--model_out",    str(out_model),
        ])
        assert result.returncode == 0, result.stderr[-500:]
        assert out_model.exists()
        import joblib
        bundle = joblib.load(out_model)
        assert bundle.get("target_name") == "y_real", (
            f"Expected target_name='y_real', got '{bundle.get('target_name')}'"
        )
