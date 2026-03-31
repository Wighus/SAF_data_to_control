from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from fusion.alignment.variable_mapping import VariableMapper


@dataclass
class DatasetBuildResult:
    """
    Container for aligned fusion datasets.
    Used for syncing datasets between simulator and plant .data
    """
    data: pd.DataFrame
    simulator_columns_used: list[str]
    plant_columns_used: list[str]
    target_column: str | None
    dropped_rows: int
    metadata: dict[str, Any]


class FusionDatasetBuilder:
    """
    Build aligned datasets for fusion between simulator and plant data.

        rename simulator and plant columns into matching names
        align rows using either:
            1) direct index alignment
            2) merge on timestamp column
        optionally keep only selected canonical columns
        optionally construct derived columns such as residuals

    This class does not resample(yet), it assumes the two datasets
    are already sampled similarly enough to be merged by index or time.
    """

    def __init__(self, mapper: VariableMapper) -> None:
        self.mapper = mapper

    def _prepare_simulator_df(self, df_sim: pd.DataFrame) -> pd.DataFrame:
        df = self.mapper.to_canonical_from_simulator(df_sim).copy()
        df.columns = [f"sim__{c}" for c in df.columns]
        return df

    def _prepare_plant_df(self, df_plant: pd.DataFrame) -> pd.DataFrame:
        df = self.mapper.to_canonical_from_plant(df_plant).copy()
        df.columns = [f"plant__{c}" for c in df.columns]
        return df

    def _strip_prefix(self, cols: list[str], prefix: str) -> list[str]:
        out = []
        for c in cols:
            if c.startswith(prefix):
                out.append(c[len(prefix):])
        return out

    def align_by_index(
        self,
        df_sim: pd.DataFrame,
        df_plant: pd.DataFrame,
        keep_canonical_columns: list[str] | None = None,
        add_residual_for: str | None = None,
        dropna: bool = True,
    ) -> DatasetBuildResult:
        """
        Align simulator and plant data row-by-row by index order.
        This only works as a first step when both datasets are already aligned.
        """
        sim = self._prepare_simulator_df(df_sim)
        plant = self._prepare_plant_df(df_plant)

        n = min(len(sim), len(plant))
        sim = sim.iloc[:n].reset_index(drop=True)
        plant = plant.iloc[:n].reset_index(drop=True)

        merged = pd.concat([sim, plant], axis=1)

        if keep_canonical_columns is not None:
            cols_to_keep: list[str] = []
            for c in keep_canonical_columns:
                sim_col = f"sim__{c}"
                plant_col = f"plant__{c}"
                if sim_col in merged.columns:
                    cols_to_keep.append(sim_col)
                if plant_col in merged.columns:
                    cols_to_keep.append(plant_col)
            merged = merged[cols_to_keep]

        if add_residual_for is not None:
            sim_col = f"sim__{add_residual_for}"
            plant_col = f"plant__{add_residual_for}"
            if sim_col in merged.columns and plant_col in merged.columns:
                merged[f"residual__{add_residual_for}"] = merged[plant_col] - merged[sim_col]

        before = len(merged)
        if dropna:
            merged = merged.dropna().reset_index(drop=True)
        dropped = before - len(merged)

        sim_used = self._strip_prefix([c for c in merged.columns if c.startswith("sim__")], "sim__")
        plant_used = self._strip_prefix([c for c in merged.columns if c.startswith("plant__")], "plant__")

        return DatasetBuildResult(
            data=merged,
            simulator_columns_used=sorted(sim_used),
            plant_columns_used=sorted(plant_used),
            target_column=f"residual__{add_residual_for}" if add_residual_for else None,
            dropped_rows=dropped,
            metadata={
                "alignment_mode": "index",
                "original_sim_rows": len(df_sim),
                "original_plant_rows": len(df_plant),
                "aligned_rows_before_dropna": before,
                "aligned_rows_after_dropna": len(merged),
            },
        )

    def align_by_time(
        self,
        df_sim: pd.DataFrame,
        df_plant: pd.DataFrame,
        sim_time_col: str,
        plant_time_col: str,
        keep_canonical_columns: list[str] | None = None,
        add_residual_for: str | None = None,
        how: str = "inner",
        tolerance: float | None = None,
        dropna: bool = True,
    ) -> DatasetBuildResult:
        """
        Align simulator and plant data on time column.

        sim_time_col:
            Time column name in the raw simulator data.

        plant_time_col:
            Time column name in the raw plant data.

        tolerance:
            This is an optional tolerance for nearest merge_asof alignment.
            this is useful if timestamps dont match exactly.
            If None, a direct merge on identical time values is used.
        """
        sim_raw = df_sim.copy()
        plant_raw = df_plant.copy()

        if sim_time_col not in sim_raw.columns:
            raise KeyError(f"sim_time_col '{sim_time_col}' not found in simulator dataframe")
        if plant_time_col not in plant_raw.columns:
            raise KeyError(f"plant_time_col '{plant_time_col}' not found in plant dataframe")

        sim_time = sim_raw[sim_time_col].to_numpy()
        plant_time = plant_raw[plant_time_col].to_numpy()

        sim = self._prepare_simulator_df(sim_raw)
        plant = self._prepare_plant_df(plant_raw)

        sim.insert(0, "time", sim_time)
        plant.insert(0, "time", plant_time)

        sim = sim.sort_values("time").reset_index(drop=True)
        plant = plant.sort_values("time").reset_index(drop=True)

        if tolerance is None:
            merged = pd.merge(sim, plant, on="time", how=how)
        else:
            merged = pd.merge_asof(
                sim,
                plant,
                on="time",
                direction="nearest",
                tolerance=tolerance,
            )

            if how == "inner":
                plant_cols = [c for c in merged.columns if c.startswith("plant__")]
                if plant_cols:
                    merged = merged.dropna(subset=plant_cols)

        if keep_canonical_columns is not None:
            cols_to_keep = ["time"]
            for c in keep_canonical_columns:
                sim_col = f"sim__{c}"
                plant_col = f"plant__{c}"
                if sim_col in merged.columns:
                    cols_to_keep.append(sim_col)
                if plant_col in merged.columns:
                    cols_to_keep.append(plant_col)
            merged = merged[cols_to_keep]

        if add_residual_for is not None:
            sim_col = f"sim__{add_residual_for}"
            plant_col = f"plant__{add_residual_for}"
            if sim_col in merged.columns and plant_col in merged.columns:
                merged[f"residual__{add_residual_for}"] = merged[plant_col] - merged[sim_col]

        before = len(merged)
        if dropna:
            merged = merged.dropna().reset_index(drop=True)
        dropped = before - len(merged)

        sim_used = self._strip_prefix([c for c in merged.columns if c.startswith("sim__")], "sim__")
        plant_used = self._strip_prefix([c for c in merged.columns if c.startswith("plant__")], "plant__")

        return DatasetBuildResult(
            data=merged,
            simulator_columns_used=sorted(sim_used),
            plant_columns_used=sorted(plant_used),
            target_column=f"residual__{add_residual_for}" if add_residual_for else None,
            dropped_rows=dropped,
            metadata={
                "alignment_mode": "time",
                "original_sim_rows": len(df_sim),
                "original_plant_rows": len(df_plant),
                "aligned_rows_before_dropna": before,
                "aligned_rows_after_dropna": len(merged),
                "tolerance": tolerance,
                "merge_how": how,
            },
        )

    def build_residual_dataset(
        self,
        df_sim: pd.DataFrame,
        df_plant: pd.DataFrame,
        output_canonical_name: str,
        feature_canonical_names: list[str],
        sim_time_col: str | None = None,
        plant_time_col: str | None = None,
        tolerance: float | None = None,
        dropna: bool = True,
    ) -> DatasetBuildResult:
        """
        Method for building a dataset for residual-learning.

        Produces columns like:
            sim__feature1
            plant__feature1
            residual__output

        The intended target is:
            residual__{output_canonical_name}
        """
        keep_cols = sorted(set(feature_canonical_names + [output_canonical_name]))

        if sim_time_col is not None and plant_time_col is not None:
            result = self.align_by_time(
                df_sim=df_sim,
                df_plant=df_plant,
                sim_time_col=sim_time_col,
                plant_time_col=plant_time_col,
                keep_canonical_columns=keep_cols,
                add_residual_for=output_canonical_name,
                tolerance=tolerance,
                dropna=dropna,
            )
        else:
            result = self.align_by_index(
                df_sim=df_sim,
                df_plant=df_plant,
                keep_canonical_columns=keep_cols,
                add_residual_for=output_canonical_name,
                dropna=dropna,
            )

        return result

    def make_model_input_from_aligned(
        self,
        aligned_df: pd.DataFrame,
        source: str,
        canonical_feature_names: list[str],
    ) -> pd.DataFrame:
        """
        Extracts a model-ready feature matrix from an aligned dataframe.

        source:
            "sim" or "plant"

        canonical_feature_names:
            Canonical names to extract.

        Returns
        pd.DataFrame with columns ordered by canonical_feature_names.
        """
        if source not in {"sim", "plant"}:
            raise ValueError("[ERROR]source must be 'sim' or 'plant'")

        prefix = f"{source}__"
        cols = []
        for c in canonical_feature_names:
            col = prefix + c
            if col not in aligned_df.columns:
                raise KeyError(f"Column '{col}' not found in aligned dataframe")
            cols.append(col)

        out = aligned_df[cols].copy()
        out.columns = canonical_feature_names
        return out

    def summarize(self, result: DatasetBuildResult) -> dict[str, Any]:
        """
        logging/debugging, gives a small summary.
        """
        return {
            "n_rows": len(result.data),
            "simulator_columns_used": result.simulator_columns_used,
            "plant_columns_used": result.plant_columns_used,
            "target_column": result.target_column,
            "dropped_rows": result.dropped_rows,
            **result.metadata,
        }


def make_dataset_builder(mapper: VariableMapper) -> FusionDatasetBuilder:
    return FusionDatasetBuilder(mapper)