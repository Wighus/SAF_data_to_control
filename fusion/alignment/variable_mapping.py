from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd


@dataclass
class VariableMapping:
    """
    Maps canonical/internal names to variable names.

    Example:
        canonical name:   "resistance"
        simulator name:   "El1_Resistance_mOhm_filt"
        plant name:       "Resistance_Filtered"
        model name:       "resistance"

    Only used to keep the naming consistent even if the simulator, plant data, and model all use different names.
    """
    canonical_to_simulator: dict[str, str] = field(default_factory=dict)
    canonical_to_plant: dict[str, str] = field(default_factory=dict)
    canonical_to_model: dict[str, str] = field(default_factory=dict)

    def canonical_names(self) -> list[str]:
        names = set(self.canonical_to_simulator.keys())
        names |= set(self.canonical_to_plant.keys())
        names |= set(self.canonical_to_model.keys())
        return sorted(names)

    def simulator_name(self, canonical_name: str) -> str | None:
        return self.canonical_to_simulator.get(canonical_name)

    def plant_name(self, canonical_name: str) -> str | None:
        return self.canonical_to_plant.get(canonical_name)

    def model_name(self, canonical_name: str) -> str | None:
        return self.canonical_to_model.get(canonical_name)

    def reverse_simulator_map(self) -> dict[str, str]:
        return {v: k for k, v in self.canonical_to_simulator.items()}

    def reverse_plant_map(self) -> dict[str, str]:
        return {v: k for k, v in self.canonical_to_plant.items()}

    def reverse_model_map(self) -> dict[str, str]:
        return {v: k for k, v in self.canonical_to_model.items()}

    def validate(self) -> dict[str, Any]:
        canonical = self.canonical_names()

        missing_sim = [c for c in canonical if c not in self.canonical_to_simulator]
        missing_plant = [c for c in canonical if c not in self.canonical_to_plant]
        missing_model = [c for c in canonical if c not in self.canonical_to_model]

        return {
            "n_canonical": len(canonical),
            "missing_simulator": missing_sim,
            "missing_plant": missing_plant,
            "missing_model": missing_model,
            "is_complete": not (missing_sim or missing_plant or missing_model),
        }


@dataclass
class MappingCoverage:
    available: list[str]
    missing: list[str]
    coverage: float


class VariableMapper:
    """
    Renaming columns between canonical, simulator, plant, and model spaces.
    """

    def __init__(self, mapping: VariableMapping) -> None:
        self.mapping = mapping

    def to_canonical_from_simulator(self, df: pd.DataFrame) -> pd.DataFrame:
        reverse = self.mapping.reverse_simulator_map()
        cols = {c: reverse[c] for c in df.columns if c in reverse}
        return df.rename(columns=cols)

    def to_canonical_from_plant(self, df: pd.DataFrame) -> pd.DataFrame:
        reverse = self.mapping.reverse_plant_map()
        cols = {c: reverse[c] for c in df.columns if c in reverse}
        return df.rename(columns=cols)

    def to_canonical_from_model(self, df: pd.DataFrame) -> pd.DataFrame:
        reverse = self.mapping.reverse_model_map()
        cols = {c: reverse[c] for c in df.columns if c in reverse}
        return df.rename(columns=cols)

    def from_canonical_to_simulator(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = {
            canonical: sim_name
            for canonical, sim_name in self.mapping.canonical_to_simulator.items()
            if canonical in df.columns
        }
        return df.rename(columns=cols)

    def from_canonical_to_plant(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = {
            canonical: plant_name
            for canonical, plant_name in self.mapping.canonical_to_plant.items()
            if canonical in df.columns
        }
        return df.rename(columns=cols)

    def from_canonical_to_model(self, df: pd.DataFrame) -> pd.DataFrame:
        cols = {
            canonical: model_name
            for canonical, model_name in self.mapping.canonical_to_model.items()
            if canonical in df.columns
        }
        return df.rename(columns=cols)

    def build_model_aliases_from_canonical(self) -> dict[str, str]:
        """
        Returns:
            model_feature_name -> canonical_name

        For when the model expects one naming convention but the framework
        stores aligned data in canonical names.
        """
        return {
            model_name: canonical_name
            for canonical_name, model_name in self.mapping.canonical_to_model.items()
        }

    def build_canonical_to_model_aliases(self) -> dict[str, str]:
        """
        Returns:
            canonical_name -> model_feature_name
        """
        return dict(self.mapping.canonical_to_model)

    def coverage_against_simulator(self, df: pd.DataFrame) -> MappingCoverage:
        available_sim_cols = set(df.columns)
        required = self.mapping.canonical_to_simulator

        available = []
        missing = []

        for canonical_name, sim_name in required.items():
            if sim_name in available_sim_cols:
                available.append(canonical_name)
            else:
                missing.append(canonical_name)

        coverage = len(available) / max(len(required), 1)
        return MappingCoverage(
            available=sorted(available),
            missing=sorted(missing),
            coverage=coverage,
        )

    def coverage_against_plant(self, df: pd.DataFrame) -> MappingCoverage:
        available_plant_cols = set(df.columns)
        required = self.mapping.canonical_to_plant

        available = []
        missing = []

        for canonical_name, plant_name in required.items():
            if plant_name in available_plant_cols:
                available.append(canonical_name)
            else:
                missing.append(canonical_name)

        coverage = len(available) / max(len(required), 1)
        return MappingCoverage(
            available=sorted(available),
            missing=sorted(missing),
            coverage=coverage,
        )

    def coverage_against_model_features(self, feature_names: list[str]) -> MappingCoverage:
        available_model_cols = set(feature_names)
        required = self.mapping.canonical_to_model

        available = []
        missing = []

        for canonical_name, model_name in required.items():
            if model_name in available_model_cols:
                available.append(canonical_name)
            else:
                missing.append(canonical_name)

        coverage = len(available) / max(len(required), 1)
        return MappingCoverage(
            available=sorted(available),
            missing=sorted(missing),
            coverage=coverage,
        )


def make_variable_mapping(
    canonical_to_simulator: dict[str, str] | None = None,
    canonical_to_plant: dict[str, str] | None = None,
    canonical_to_model: dict[str, str] | None = None,
) -> VariableMapping:
    return VariableMapping(
        canonical_to_simulator=canonical_to_simulator or {},
        canonical_to_plant=canonical_to_plant or {},
        canonical_to_model=canonical_to_model or {},
    )


def example_variable_mapping() -> VariableMapping:
    """
    TESTING
    Small example mapping.
    """
    return VariableMapping(
        canonical_to_simulator={
            "resistance": "El1_Resistance_mOhm_filt",
            "electrode_velocity": "El1_dpos_mps_filt",
            "electrode_velocity_lag1": "El1_dpos_mps_filt_lag1",
            "y_lag1": "y_filt_lag1",
            "y_lag2": "y_filt_lag2",
        },
        canonical_to_plant={
            "resistance": "El1_Resistance_mOhm_filt",
            "electrode_velocity": "El1_dpos_mps_filt",
            "electrode_velocity_lag1": "El1_dpos_mps_filt_lag1",
            "y_lag1": "y_filt_lag1",
            "y_lag2": "y_filt_lag2",
        },
        canonical_to_model={
            "resistance": "resistance",
            "electrode_velocity": "electrode_velocity",
            "electrode_velocity_lag1": "electrode_velocity_lag1",
            "y_lag1": "y_lag1",
            "y_lag2": "y_lag2",
        },
    )