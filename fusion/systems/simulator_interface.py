"""Abstract base class for simulators used in the fusion pipeline.

Concrete implementations wrap a physics or data-driven model behind a
minimal stateful interface. evaluate_short_horizon.py talks only to this
interface, keeping the pipeline system-agnostic.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class SimulatorInterface(ABC):
    """Interface every simulator must implement.

    A state object is an opaque handle returned by initialize_state and passed
    to every subsequent call. Calling code never inspects the state directly.
    """

    # Identity

    @property
    @abstractmethod
    def output_col(self) -> str:
        """Name of the column this simulator predicts (e.g. 'y_real')."""

    @property
    @abstractmethod
    def input_col(self) -> str:
        """Name of the control-input column (e.g. 'u_cmd')."""

    # Stateful simulation

    @abstractmethod
    def initialize_state(self, row: pd.Series) -> object:
        """Create a fresh simulator state from one feature row.

        Called at the start of every window, and at every step in
        teacher-forced rollout. row is a Series of feature columns as
        produced by build_short_horizon_replay_dataset.py.
        Returns an opaque state object.
        """

    @abstractmethod
    def predict_next(self, state: object) -> float:
        """Return the one-step-ahead prediction. Does not advance state."""

    @abstractmethod
    def advance(self, state: object, u_new: float, y_new: float) -> None:
        """Update state in-place after applying u_new and observing y_new.

        y_new may be y_sim, y_corrected, or y_real depending on rollout mode.
        """

    
    # Feature access (needed for GP feature extraction)
    

    @abstractmethod
    def get_feature_row(self, state: object) -> pd.Series:
        """Return the current feature Series from state.

        Used to build the GP input vector from internal lag columns.
        """

    @abstractmethod
    def set_feature(self, state: object, col: str, val: float) -> None:
        """Update a single feature in the state's feature row.

        Used to inject y_real_lag context before each GP call.
        """

    @abstractmethod
    def current_u(self, state: object) -> float:
        """Return the most-recent control input stored in state."""

    # Replay-mode exogenous injection (optional, default: no-op)

    def exogenous_cols(self) -> list[str]:
        """Return feature columns to inject from measured data at every step.

        These are external measurements (current, voltage, electrode position)
        rather than simulator-internal quantities. Injecting them prevents the
        state from diverging due to unit mismatches or PID runaway in u_cmd.
        Default returns [] (no injection).
        """
        return []

    def inject_measured_inputs(self, state: object, row: pd.Series) -> None:
        """Overwrite exogenous columns in state with values from row.

        Called at the start of every step when use_measured_u=True so that
        position, current, and voltage lags always reflect measured data.
        Default uses exogenous_cols() and set_feature(). Override if needed.
        """
        for col in self.exogenous_cols():
            if col in row.index and pd.notna(row[col]):
                self.set_feature(state, col, float(row[col]))
