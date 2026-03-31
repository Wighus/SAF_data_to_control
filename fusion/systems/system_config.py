"""JSON-based configuration for the hybrid fusion pipeline.

Defines the system being modelled, which simulator backs it, and the
column/feature mapping used by the GP and evaluator.

To add a new system: write a JSON file and, if needed, a new
SimulatorInterface subclass. Then register it in build_simulator.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Dataclasses

@dataclass
class SimulatorConfig:
    """Parameters for the physics / data-driven simulator."""

    #: Simulator type. Supported: "saf_arx", "passthrough".
    type: str = "saf_arx"

    #: Path to the model bundle (e.g. *.meta.joblib for SAF ARX).
    bundle_path: str = ""

    #: Default alpha_y scaling (can be overridden at call time).
    default_alpha_y: float = 1.0

    #: Default alpha_u scaling (can be overridden at call time).
    default_alpha_u: float = 1.0


@dataclass
class DatasetConfig:
    """Column-name mapping for the short-horizon replay dataset."""

    #: Output/target column (the quantity being predicted).
    target_col: str = "y_real"

    #: Control-input column.
    input_col: str = "u_cmd"

    #: Setpoint/reference column.
    reference_col: str = "reference"

    #: GP input feature columns. Empty list: auto-detect from dataset.
    gp_features: list[str] = field(default_factory=list)

    #: GP training target: "residual" (delta = y_real - y_sim) or
    #: "direct_output" (predict y_real directly).
    gp_target_mode: str = "residual"


@dataclass
class SystemConfig:
    """Top-level configuration object for one physical system."""

    system_name: str
    simulator: SimulatorConfig
    dataset: DatasetConfig


# System config loader (JSON) NB: this is located in config in root

def load_system_config(path: str | Path) -> SystemConfig:
    """Load a SystemConfig from a JSON file (see configs/saf_default.json)."""
    with open(path, "r", encoding="utf-8") as fh:
        raw: dict[str, Any] = json.load(fh) or {}

    sim_raw  = raw.get("simulator", {}) or {}
    data_raw = raw.get("dataset",   {}) or {}

    sim_cfg = SimulatorConfig(
        type=str(sim_raw.get("type", "saf_arx")),
        bundle_path=str(sim_raw.get("bundle_path", "")),
        default_alpha_y=float(sim_raw.get("default_alpha_y", 1.0)),
        default_alpha_u=float(sim_raw.get("default_alpha_u", 1.0)),
    )
    data_cfg = DatasetConfig(
        target_col=str(data_raw.get("target_col", "y_real")),
        input_col=str(data_raw.get("input_col", "u_cmd")),
        reference_col=str(data_raw.get("reference_col", "reference")),
        gp_features=list(data_raw.get("gp_features", []) or []),
        gp_target_mode=str(data_raw.get("gp_target_mode", "residual")),
    )
    return SystemConfig(
        system_name=str(raw.get("system_name", "unknown")),
        simulator=sim_cfg,
        dataset=data_cfg,
    )



# Factory


def build_simulator(
    cfg: SystemConfig,
    alpha_y: float | None = None,
    alpha_u: float | None = None,
) -> "SimulatorInterface":  
    """Build a SimulatorInterface from a SystemConfig.

    alpha_y, alpha_u override the theta scaling from cfg.simulator.
    Pass None to use config defaults.
    """
    sim_cfg = cfg.simulator
    ay = alpha_y if alpha_y is not None else sim_cfg.default_alpha_y
    au = alpha_u if alpha_u is not None else sim_cfg.default_alpha_u

    if sim_cfg.type == "saf_arx":
        from fusion.systems.saf_simulator import SaFARXSimulator
        return SaFARXSimulator(bundle_path=sim_cfg.bundle_path, alpha_y=ay, alpha_u=au)

    if sim_cfg.type == "passthrough":
        from fusion.systems.passthrough_simulator import PassthroughSimulator
        return PassthroughSimulator(
            output_col=cfg.dataset.target_col,
            input_col=cfg.dataset.input_col,
        )
    
    # Make sure you have implemented teh maglev in systems.py before you do this
    #if sim_cfg.type == "maglev":
    #    from fusion.systems.maglev_simulator import MaglevSimulator
    #    return MaglevSimulator(
    #        output_col=cfg.dataset.target_col,
    #        input_col=cfg.dataset.input_col,
        )

    raise ValueError(
        f"[ERROR]Unknown simulator type {sim_cfg.type!r}. "
        "Supported: 'saf_arx', 'passthrough'."
    )
