"""SAF arc-furnace simulator backed by a calibrated ARX model bundle.

Implements SimulatorInterface by wrapping ArxState / infer_model_io /
load_arx_bundle from meta_arx.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from fusion.systems.simulator_interface import SimulatorInterface


class SaFARXSimulator(SimulatorInterface):
    """Wrap an ARX bundle as a SimulatorInterface.

    bundle_path: path to the *.meta.joblib ARX bundle.
    alpha_y, alpha_u: theta scaling applied once to the bundle coefficients
        at construction time.
    """

    def __init__(
        self,
        bundle_path: str | Path,
        alpha_y: float = 1.0,
        alpha_u: float = 1.0,
    ) -> None:
        from meta_arx.run_simulation.closed_loop.arx_state import (
            ArxState,
            infer_model_io,
            load_arx_bundle,
        )

        self._ArxState = ArxState

        raw_bundle = load_arx_bundle(str(bundle_path))
        self._bundle = self._apply_theta(copy.deepcopy(raw_bundle), alpha_y, alpha_u)
        self._io_cfg = infer_model_io(self._bundle)
 
    # Internal helpers
  
    @staticmethod
    def _apply_theta(bundle: dict, alpha_y: float, alpha_u: float) -> dict:
        """Scale ARX coefficients in-place and return the bundle."""
        model  = bundle["model"]
        x_cols = bundle["X_cols"]
        coef   = np.asarray(model.coef_).copy()
        for i, name in enumerate(x_cols):
            lname = str(name).lower()
            if "y_filt" in lname:
                coef[i] *= alpha_y
            elif "pos" in lname:
                coef[i] *= alpha_u
        model.coef_ = coef
        return bundle

    # SimulatorInterface, identity

    @property
    def output_col(self) -> str:
        return "y_real"

    @property
    def input_col(self) -> str:
        return "u_cmd"

    
    # SimulatorInterface, stateful simulation
    

    def initialize_state(self, row: pd.Series) -> object:
        return self._ArxState(row=row.copy(), io=self._io_cfg)

    def predict_next(self, state: object) -> float:
        return float(state.predict_next_y(self._bundle))

    def advance(self, state: object, u_new: float, y_new: float) -> None:
        state.advance(u_new, y_new)

    
    # SimulatorInterface, feature access
    

    def get_feature_row(self, state: object) -> pd.Series:
        return state.row

    def set_feature(self, state: object, col: str, val: float) -> None:
        state.row[col] = val

    def current_u(self, state: object) -> float:
        return float(state.current_u())

    
    # Replay-mode exogenous injection
    

    def exogenous_cols(self) -> list[str]:
        """Return ARX X_cols that are not output-lag (y_filt_lag).

        In replay mode these are measured inputs (electrode position, current,
        voltage) anchored to plant measurements at every step. Injecting them
        prevents position features from diverging due to the unit mismatch
        between u_cmd and the ARX model's metres-scale.
        """
        output_lag_base = self._io_cfg.output_lag_base  # "y_filt"
        return [
            col for col in self._bundle["X_cols"]
            if not col.startswith(output_lag_base)
        ]
