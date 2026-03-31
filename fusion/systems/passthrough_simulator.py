"""No-op simulator for testing without a physics model.

Always predicts 0.0. Useful for testing pipeline wiring before a real
simulator is available.
"""
from __future__ import annotations

import pandas as pd

from fusion.systems.simulator_interface import SimulatorInterface


class _PassthroughState:
    def __init__(self, row: pd.Series, output_col: str, input_col: str) -> None:
        self.row = row.copy()
        self._output_col = output_col
        self._input_col  = input_col

    def current_u(self) -> float:
        return float(self.row.get(self._input_col, 0.0))


class PassthroughSimulator(SimulatorInterface):
    """Simulator that always returns 0.0. Placeholder for new systems.

    When used with additive GP fusion, the GP correction is the full prediction.
    """

    def __init__(self, output_col: str = "y_real", input_col: str = "u_cmd") -> None:
        self._output_col = output_col
        self._input_col  = input_col

    @property
    def output_col(self) -> str:
        return self._output_col

    @property
    def input_col(self) -> str:
        return self._input_col

    def initialize_state(self, row: pd.Series) -> object:
        return _PassthroughState(row, self._output_col, self._input_col)

    def predict_next(self, state: object) -> float:
        return 0.0

    def advance(self, state: object, u_new: float, y_new: float) -> None:
        state.row[self._input_col] = u_new

    def get_feature_row(self, state: object) -> pd.Series:
        return state.row

    def set_feature(self, state: object, col: str, val: float) -> None:
        state.row[col] = val

    def current_u(self, state: object) -> float:
        return state.current_u()
