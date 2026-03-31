# SAF Data-to-Control, Fusion Pipeline

A pipeline for short-horizon prediction of electrode resistance in a Submerged Arc Furnace (SAF). A calibrated simulator is corrected at each step by an GP/SVGP trained on either the residual between simulator and plant or the plant data directly.

---

## Table of Contents

1. [Project overview](#1-project-overview)
2. [Repository structure](#2-repository-structure)
3. [Data requirements](#3-data-requirements)
4. [Quick start, full pipeline](#4-quick-start--full-pipeline)
5. [Pipeline stages in detail](#5-pipeline-stages-in-detail)
6. [Key parameters](#6-key-parameters)
7. [Fusion and rollout modes](#7-fusion-and-rollout-modes)
8. [Outputs](#8-outputs)
9. [Running the fused simulator as a drop-in replacement](#9-running-the-fused-simulator-as-a-drop-in-replacement)
10. [Running tests](#10-running-tests)
11. [Resuming a pipeline from a stage](#11-resuming-a-pipeline-from-a-stage)
12. [Adapting the pipeline for a new system (e.g. Maglev)](#12-adapting-the-pipeline-for-a-new-system-eg-maglev)
13. [Current results](#13-current-results)

---

## 1. Project overview

The pipeline has six stages that can run either separatly or end-to-end by a single script:

```
closed_loop -> calibrate -> train_dataset -> train_gp -> evaluate -> report
```

| Stage | What it does |
|-------|-------------|
| **closed_loop** | Runs the ARX simulator in closed-loop against the plant reference. Stores per-step `y_sim`, `u_cmd`, `y_real`, and feature lags. |
| **calibrate** | Finds ($\alpha_y$, $\alpha_u$) that scale the simulators output-memory and input coefficients to minimise short-horizon MSE on plant data. |
| **train_dataset** | Rebuilds the short-horizon window dataset with calibrated ($\alpha_y$, $\alpha_u$). |
| **train_gp** | Trains an SVGP on `delta = y_real - y_sim` (or directly on `y_real` for blended/gp_only modes). |
| **evaluate** | Rolls out each model (nominal / calibrated / fused) over H-step windows. Records MSE, MAE, RMSE, NLL per window. |
| **report** | Generates summary plots and a plain-text metrics table. |

---

## 2. Repository structure

```
fusion/
├── experiments/
│   ├── run_pipeline.py                        <- main entry point (all 6 stages)
│   ├── build_closed_loop_replay_dataset.py    <- stage 1
│   ├── build_short_horizon_replay_dataset.py  <- stage 3
│   ├── calibrate_theta.py                     <- stage 2
│   ├── evaluate_short_horizon.py              <- stage 5
│   ├── generate_fusion_plots.py               <- plot generator
│   └── run_fused_sim.py                       <- standalone fused simulator
│
├── train_models/
│   ├── train_residual_model.py                <- stage 4 (residual or direct-output GP)
│   └── active_window_selection.py             <- finds windows for GP training
│
├── systems/
│   ├── simulator_interface.py                 <- abstraction between fusion and simulator
│   ├── saf_simulator.py                       <- SAF sim implementation
│   ├── maglev_simulator.py                    <- placeholder for new systems
│   └── system_config.py                       <- JSON config loader
│
├── data/
│   ├── raw/
│   │   ├── PI-data.csv                        <- Plant data
│   │   └── PI-data.pdf                        <- Plantdata translation guide
│   └── metadata/
│       └── raw_to_readable_clean.json         <- PI tag -> readable name mapping
│
├── tests/
│   └── test_pipeline.py                       <- pytest smoke tests for all stages
│
├── archive/                                   <- old/unused files kept for reference (git-ignored)
│   ├── config/
│   └── models_gp/
│
└── output/                                    <- all generated outputs (git-ignored)
```

Note: The pipeline reads from (but does not make any changes to) `meta_arx/run_simulation/`
and should be placed in the same directory as `meta_arx`

```
meta_arx/run_simulation/
├── models/
│   └── synthetic_plant_ocsillatory.meta.joblib  <- ARX model bundle
└── init_data/
    ├── synthetic_plant_ocsillatory_init.csv     <- initial state
    ├── PID_params.csv                           <- PID tuning
    └── reference.csv                            <- reference
```

Note: Predefined systemconfigs live in `configs/` in the project root (`saf_default.json`, `maglev_placeholder.json`).

Note: Do not pass `--plant_target_scale 1000.0`. Resistance in PI-data is already in m$\Omega$, multiplying by 1000 inflates it to ~2000 mΩ and breaks the simulator comparison.

---

## 3. Data requirements

Place the plant data at:

```
fusion/data/raw/PI-data.csv
```

The column mapping from raw PI-data names to readable names is located in:

```
fusion/data/metadata/raw_to_readable_clean.json
```

The pipeline auto-detects CSV separator and encoding. Columns it looks for by readable name

| Readable name | Used as |
|--------------|---------|
| `Electrode resistance El.1` | `y_real` (target) |
| `Electrode resistance setpoint El.1` | `reference` |
| `timestamp` | time axis |

---

## 4. Quick start, full pipeline

Run from the **project root** (`SAF_data_to_control-master/`):

```bash
python fusion/experiments/run_pipeline.py \
    --horizon 20 \
    --replay_start_row 50000 \
    --replay_max_rows 10000 \
    --stride 5 \
    --epochs 60 \
    --num_inducing 256 \
    --kernel matern32
```

This runs all six stages and outputs to `fusion/output/pipeline/H20/`.

### Quick test ($\approx$ 1 minute)

```bash
python fusion/experiments/run_pipeline.py \
    --horizon 5 \
    --replay_start_row 50000 \
    --replay_max_rows 500 \
    --stride 5 \
    --max_windows_calibrate 20 \
    --epochs 3 \
    --num_inducing 16 \
    --max_eval_windows 10 \
    --out_dir fusion/output/smoketest
```

---

## 5. Pipeline stages in detail

### Stage 1 `closed_loop`

Runs `fusion/experiments/build_closed_loop_replay_dataset.py`.
Loads the ARX bundle and initial state from `meta_arx/`.
It loads plant data from `PI-data.csv` for the specified row range.
runs the simulator in closed-loop trying to recreate the historical data with a PID controller, actuator limits are $\pm 0.01$ m/step, position in [0, 2] m. it then aligns simulated time to plant timestamps and writes one row per timestep.

Output: `{out_dir}/csv/closed_loop_replay_dataset.csv`

Key columns: `y_real`, `y_sim_closed_loop`, `u_cmd`, `reference`, `El1_pos_m_lag*`, `y_filt_lag*`

### Stage 2  `calibrate`

Runs `fusion/experiments/calibrate_theta.py`.

Finds ($\alpha_y$, $\alpha_u$) that minimise mean MSE over short-horizon windows.

- **$\alpha_y$** scales the output-memory coefficients.
- **$\alpha_u$** scales the input coefficients.

Output: `{out_dir}/calibration/theta_star.json`

### Stage 3  `train_dataset`

Re-runs `build_short_horizon_replay_dataset.py` with calibrated ($\alpha_y$, $\alpha_u$).

Each window of length H records: `y_sim`, `y_real`, `delta = y_real - y_sim`, `u_cmd`, `y_real_lag1/2`.

Output: `fusion/output/csv/closed_loop_replay_dataset_H{H}.csv`

### Stage 4  `train_gp`

Runs `fusion/train_models/train_residual_model.py`.

Trains an GP/SVGP on:
- `delta = y_real - y_sim` (default, `--target_mode residual`) for additive/gp_only fusion (tries to estimate residual)
- `y_real` directly (`--target_mode direct_output`) required for `blended` fusion (tries to esitmate the y_real)

Uses a 80/20 split to train and validate. Stores `sigma_ref` (90th-percentile predictive std on training data) in the bundle for blended mode.

Output: `{out_dir}/models/residual_svgp_H{H}.pt`

### Stage 5 `evaluate`

Runs `fusion/experiments/evaluate_short_horizon.py`.

Three models are evaluated per window:

| Model | Description |
|-------|-------------|
| **Nominal** | ARX with $\alpha_y$=1, $\alpha_u$=1 |
| **Calibrated** | ARX with optimised ($\alpha_y$, $\alpha_u$) |
| **Fused** | Calibrated ARX + GP see [fusion modes](#8-fusion-and-rollout-modes) |

Output: `fusion/output/eval/H{H}_{rollout}_{fusion}/`

### Stage 6 `report`

Generates plots and a summary. Run `generate_fusion_plots.py` separately for cross-mode comparison plots.

---

## 6. Key parameters

### Data selection

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--horizon H` | required | Prediction horizon in timesteps |
| `--replay_start_row` | 50000 | First row of PI-data to use |
| `--replay_max_rows` | 50000 | Total plant rows (training + evaluation). 0 = all remaining. |
| `--eval_rows` | 2000 | Rows at the end of the replay region reserved as unseen test data. Set to 0 to disable. |
| `--stride` | 1 | Window stride for short-horizon dataset |

### Calibration bounds

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--alpha_y_min/max` | 0.5 / 1.5 | Search range for outputmemory scale |
| `--alpha_u_min/max` | 0.5 / 1.5 | Search range for input scale |
| `--max_windows_calibrate` | 500 | Windows used for theta search |

If the optimiser hits a bound you can widen the range (e.g. `--alpha_y_min 0.01 --alpha_y_max 3.0`). 

Note: Right now it hits the lower bound everytime, and i am working on figuring out why.


### GP model

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model_type` | `svgp` | `svgp` (large data) or `exact_gp` (small data, <~500 rows) |
| `--target_mode` | `residual` | `residual` (trains on delta) or `direct_output` (trains on y_real) |
| `--kernel` | `matern32` | `rbf`, `matern32`, or `matern52` |
| `--num_inducing` | 256 | SVGP inducing points |
| `--epochs` | 60 | Training epochs |
| `--lr` | 3e-3 | Learning rate (lower is more stable but results in longer training time)| 

### Evaluation

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--max_eval_windows` | 0 (all) | Limit evaluation windows |
| `--rollout_mode` | `open_loop` | See [fusion and rollout modes](#8-fusion-and-rollout-modes) |
| `--fusion_mode` | `additive` | See [fusion and rollout modes](#8-fusion-and-rollout-modes) |

---

## 7. Fusion and rollout modes

### Rollout modes

| Mode | Behaviour |
|------|-----------|
| `open_loop` | Simulator advances on its own output each step. GP context (`y_real_lag`) is updated with the fused output. |
| `corrected` | Simulator advances on `y_fused` each step. Correction errors accumulate, production-like rollout(This is broken at the moment but i am working on figuring out why). |
| `one_step` | State re-initialised from the measured row every step. No rollout error, This is the upper bound on GP quality. |

### Fusion modes

| Mode | Formula | GP target | Notes |
|------|---------|-----------|-------|
| `additive` | `y_fused = y_sim + $\delta_{GP}$` | `delta` (residual) | Default; use with `--target_mode residual` |
| `gp_only` | `y_fused = y_GP` | `y_real` | GP replaces simulator entirely, use with `--target_mode direct_output` |
| `blended` | `y_fused = $\alpha_k$ \cdot y_sim + (1−$\alpha_k$) \cdot y_GP` | `y_real` | Inverse-variance weighted combination; use with `--target_mode direct_output` |

**Blended mode:** The weight $\alpha_k$ = $\sigma^2_{GP}$ / ($\sigma^2_{ref} + \sigma^2_{GP}$) is the minimum-variance combination of two Gaussian estimators. When the GP is confident (\sigma^2_{GP} << \sigma^2_{ref}), $\alpha_k \to 0$ and the GP dominates. When uncertain, the simulator dominates. $\sigma^2_{ref}$ is the 90th-percentile GP predictive std on training data, stored in the bundle.

To use blended mode, train a separate direct-output GP first:

```bash
python fusion/train_models/train_residual_model.py \
    --dataset_csv fusion/output/csv/closed_loop_replay_dataset_H20.csv \
    --target_mode direct_output \
    --model_type svgp \
    --model_out fusion/output/models/direct_svgp_H20.pt

python fusion/experiments/evaluate_short_horizon.py \
    --dataset_csv fusion/output/csv/eval_replay_dataset_H20.csv \
    --gp_model fusion/output/models/direct_svgp_H20.pt \
    --fusion_mode blended \
    --rollout_mode open_loop
```
NOTE: The corrected fusion method for the direct output fusion(blended) is currently not working as intended, i am currently working on it.
---

## 8. Outputs

```
fusion/output/
├── pipeline/H{H}/
│   ├── csv/
│   │   ├── closed_loop_replay_dataset.csv        <- stage 1
│   │   └── closed_loop_replay_dataset_H{H}_nominal.csv
│   ├── calibration/
│   │   ├── theta_star.json                       <- (alpha_y, alpha_u)
│   │   └── theta_calibration_windows.csv
│   ├── models/
│   │   ├── residual_svgp_H{H}.pt                 <- residual GP (additive/gp_only)
│   │   └── residual_svgp_H{H}.metrics.txt
│   └── logs/                                     <- per-stage stdout logs
│
├── csv/
│   ├── closed_loop_replay_dataset_H{H}.csv       <- stage 3 training dataset
│   └── eval_replay_dataset_H{H}.csv              <- reserved for evaluation dataset
│
├── models/
│   └── direct_svgp_H{H}.pt                       <- direct-output GP (blended/gp_only)
│
└── eval/
    └── H{H}_{rollout}_{fusion}/
        ├── window_metrics.csv                    <- per-window MSE/MAE/RMSE/NLL
        ├── step_mae.csv                          <- MAE per horizon step
        ├── evaluation_summary.txt
        └── plots/
```

### Metrics in `window_metrics.csv`

| Column | Description |
|--------|-------------|
| `mse_nominal` / `_calibrated` / `_fused` | Per-window mean squared error (m$\Omega^2$) |
| `mae_*` | Mean absolute error (m$\Omega^2$) |
| `rmse_*` | Root mean squared error (m$\Omega^2$) |
| `nll_fused` | Gaussian NLL of fused predictive distribution (lower = better calibrated) |
| `y_fused_std` | Mean propagated GP uncertainty over the window |
| `blend_alpha` | Mean $\alpha_k$ per window (blended mode only) |

---

## 9. Running the fused simulator as a drop-in replacement for the orignial simulator

After training, the fused model can run standalone without plant data. It runs calibrated simulator + GP in closed loop with a PID controller.

```bash
# Minimal: constant reference setpoint, 500 steps
python fusion/experiments/run_fused_sim.py \
    --reference 2.1 \
    --n_steps 500 \
    --plot

# Full: named theta + model, custom reference CSV, compare to plant segment
python fusion/experiments/run_fused_sim.py \
    --theta    fusion/output/pipeline/H20/calibration/theta_star.json \
    --gp_model fusion/output/pipeline/H20/models/residual_svgp_H20.pt \
    --reference meta_arx/run_simulation/init_data/reference.csv \
    --n_steps 1000 \
    --plant_csv fusion/data/raw/PI-data.csv \
    --plant_start_row 58000 --plant_end_row 59000 \
    --out_csv fusion/output/fused_sim/run.csv \
    --plot
```

Pass `--gp_model none` to run as a plain calibrated simulator (no GP correction).
Pass `--theta none` to use nominal coefficients ($\alpha_y=1$, $\alpha_u=1$).

Key output columns:

| Column | Description |
|--------|-------------|
| `y_sim` | Calibrated simulator prediction (before GP) |
| `delta` | GP correction applied at each step |
| `y_fused` | Final output |
| `y_std` | GP predictive standard deviation |
| `u_cmd` | PID control signal (electrode position, m) |
| `y_plant` | Real plant measurement (only if `--plant_csv` supplied) |

---

## 10. Running tests

NOTE: this requires that pytest is installed
```bash
pip install pytest
```

Tests live in `fusion/tests/test_pipeline.py`. Run from the project root:

```bash
pytest
```

or with more informative output:

```bash
pytest -v --tb=short
```

Tests that need requires output files (trained models, CSVs) are skipped automatically if those files are missing.

### Test coverage

| Class | What it tests |
|-------|--------------|
| `TestVarianceWeightedBlending` | Blended fusion formula properties (GP-dominates, simulator-dominates, equal-uncertainty, convexity) |
| `TestWindowMetrics` | MSE/RMSE/NLL computations |
| `TestActiveWindowSelection` | Top-N window selection and quantile filter |
| `TestSimulatorInterface` | ARX bundle loading, theta scaling, finite one-step prediction |
| `TestBuildShortHorizonDataset` | Dataset builder subprocess, confirms that output CSV has required columns |
| `TestCalibrateTheta` | Calibration subprocess, reports optimal $\alpha_y$ and $\alpha_u$ |
| `TestEvaluateShortHorizon` | Evaluator subprocess: 3 mode combinations + regression check (fused < calibrated RMSE) |
| `TestGeneratePlots` | Plot generator: at least 4 plots produced |
| `TestTrainResidualModel` | GP training: residual mode and direct-output mode, correct `target_name` in bundle |

---

## 11. Resuming a pipeline from a stage

Assuming all earlier stage outputs exist, you can start at any stage of the process, by using one of the following commands.

```bash
# Re-train GP only (reuse existing closed-loop dataset and calibration)
python fusion/experiments/run_pipeline.py --horizon 20 --start_from train_gp

# Re-evaluate only (reuse existing model)
python fusion/experiments/run_pipeline.py --horizon 20 --start_from evaluate

# Re-generate report only
python fusion/experiments/run_pipeline.py --horizon 20 --start_from report
```
---

## 12. Adapting the pipeline for a new system (e.g. Maglev)

The pipeline is can be adapted to fit other systems. The SAF simulator is one implementation built on a generic `SimulatorInterface`. To add a new system. for example Maglev controller, follow these four steps.

### Step 1, Implement the simulator

Create `fusion/systems/maglev_simulator.py` and subclass `SimulatorInterface`:

```python
import pandas as pd
from fusion.systems.simulator_interface import SimulatorInterface

class _MaglevState:
    """Internal state for one simulation trajectory."""
    def __init__(self, row: pd.Series):
        self.row = row.copy()   # holds current feature lags

class MaglevSimulator(SimulatorInterface):
    """Wrap your Maglev physics model behind the SimulatorInterface."""

    def __init__(self, model_path: str):
        import joblib
        self._model = joblib.load(model_path)   # or however your model loads

    @property
    def output_col(self) -> str:
        return "y_real"          # the column your model predicts (e.g. gap, position)

    @property
    def input_col(self) -> str:
        return "u_cmd"           # the control input column (e.g. current command)

    def initialize_state(self, row: pd.Series) -> _MaglevState:
        return _MaglevState(row)

    def predict_next(self, state: _MaglevState) -> float:
        X = state.row[self._feature_cols].to_numpy().reshape(1, -1)
        return float(self._model.predict(X)[0])

    def advance(self, state: _MaglevState, u_new: float, y_new: float) -> None:
        # Shift lag features and update with new values
        state.row["y_lag2"] = state.row["y_lag1"]
        state.row["y_lag1"] = y_new
        state.row[self.input_col] = u_new

    def get_feature_row(self, state: _MaglevState) -> pd.Series:
        return state.row

    def set_feature(self, state: _MaglevState, col: str, val: float) -> None:
        state.row[col] = val

    def current_u(self, state: _MaglevState) -> float:
        return float(state.row.get(self.input_col, 0.0))
```

The six abstract methods you must implement are:

| Method | What it must do |
|--------|----------------|
| `output_col` | Return the name of the column your model predicts |
| `input_col` | Return the name of the control input column |
| `initialize_state(row)` | Create a fresh state from a feature row at the start of a window |
| `predict_next(state)` | Return the one-step-ahead prediction without changing state |
| `advance(state, u_new, y_new)` | Update lag features in-place after one step |
| `get_feature_row(state)` | Return the current feature `pd.Series` from state |
| `set_feature(state, col, val)` | Set a single feature value in state (used to inject GP context) |
| `current_u(state)` | Return the last control input stored in state |

### Step 2, Register it in `build_simulator()`

Open `fusion/systems/system_config.py` and add a branch:

```python
if sim_cfg.type == "maglev":
    from fusion.systems.maglev_simulator import MaglevSimulator
    return MaglevSimulator(model_path=sim_cfg.bundle_path)
```

### Step 3, Create a JSON config

Copy `configs/maglev_placeholder.json` to `configs/maglev_default.json` and set the default config:

```json
{
  "system_name": "maglev",
  "simulator": {
    "type": "maglev",
    "bundle_path": "path/to/maglev_model.joblib",
    "default_alpha_y": 1.0,
    "default_alpha_u": 1.0
  },
  "dataset": {
    "target_col": "y_real",
    "input_col": "u_cmd",
    "reference_col": "reference",
    "gp_features": ["y_lag1", "y_lag2", "u_cmd"],
    "gp_target_mode": "residual"
  }
}
```

`gp_features` lists the columns the GP will use as input. Leave as `[]` to auto-detect from the dataset. `gp_target_mode` is `"residual"` (GP corrects the simulator) or `"direct_output"` (GP predicts the output directly).

### Step 4, Prepare your dataset and run

The pipeline expects a closed-loop replay CSV (Where the simulator tries to copy a real recorded dataset) with at least these columns:

| Column | Description |
|--------|-------------|
| `y_real` | Measured output (the quantity being predicted) |
| `u_cmd` | Control input applied at each step |
| `reference` | Setpoint/reference signal |
| `y_lag1`, `y_lag2`, ... | Lagged output features expected by your model |

If your system already has a closed-loop dataset, skip stage 1 and start from `calibrate`:

```bash
python fusion/experiments/run_pipeline.py \
    --system_config configs/maglev_default.json \
    --horizon 20 \
    --start_from calibrate \
    --out_dir fusion/output/pipeline/maglev_H20
```

Or run the full pipeline from scratch:

```bash
python fusion/experiments/run_pipeline.py \
    --system_config configs/maglev_default.json \
    --horizon 20 \
    --out_dir fusion/output/pipeline/maglev_H20
```

### Testing before you have a real model

if you want to test before you have the full implementation up and running, use `"type": "passthrough"` in the config to run the full pipeline with a zero-output simulator. With additive GP fusion, the GP correction becomes the full prediction. This lets you test the pipeline and formatting before your model is ready.

---

## 13. Current results

**Current evaluation results (held-out test, H=20, open-loop rollout):**

| Fusion mode | RMSE ($m\Omega$) | Notes |
|-------------|-----------|-------|
| Nominal ARX | ~8.5 | No calibration |
| Calibrated ARX | 4.92 | Baseline |
| Additive GP (one-step reset) | 0.65 | upper bound, no rollout error |
| Additive GP (open-loop) | 1.25 | Best production-realistic result |
| GP-only (open-loop) | 1.28 | GP replaces simulator entirely |
| Corrected blended* | 2.67 | Mean $\alpha_k=0.87$, simulator dominates due to distribution shift |

Note: Corrected blended is broken and rarely works, i am working on figuring out why.
