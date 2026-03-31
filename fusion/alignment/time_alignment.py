from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd


AlignmentMethod = Literal["exact", "nearest", "interpolate"]


@dataclass
class TimeAlignmentResult:
    """
    Result object for alignment.
    """
    data: pd.DataFrame
    method: AlignmentMethod
    time_col: str
    n_left: int
    n_right: int
    n_output: int
    dropped_rows: int
    metadata: dict[str, Any]


class TimeAligner:
    """
    Utility class for aligning two time-indexed datasets.

    Used when simulator data sampled with one sampeling freq, and plant data sampled on another
    align them before building fusion datasets
    """

    def __init__(self, time_unit: str = "s") -> None:
        self.time_unit = time_unit

    @staticmethod
    def _validate_time_column(df: pd.DataFrame, time_col: str, side: str) -> None:
        if time_col not in df.columns:
            raise KeyError(f"{side} time column '{time_col}' not found in dataframe")

    @staticmethod
    def _prepare_time_df(
        df: pd.DataFrame,
        time_col: str,
        prefix: str,
    ) -> pd.DataFrame:
        out = df.copy()
        out[time_col] = pd.to_numeric(out[time_col], errors="coerce")
        out = out.dropna(subset=[time_col]).sort_values(time_col).reset_index(drop=True)

        rename_cols = {
            c: f"{prefix}__{c}"
            for c in out.columns
            if c != time_col
        }
        out = out.rename(columns=rename_cols)
        return out

    @staticmethod
    def _infer_dt(time_values: np.ndarray) -> float | None:
        if len(time_values) < 2:
            return None

        diffs = np.diff(np.sort(time_values))
        diffs = diffs[np.isfinite(diffs) & (diffs > 0)]

        if len(diffs) == 0:
            return None

        return float(np.median(diffs))

    def align_exact(
        self,
        left_df: pd.DataFrame,
        right_df: pd.DataFrame,
        left_time_col: str,
        right_time_col: str,
        left_prefix: str = "left",
        right_prefix: str = "right",
        how: str = "inner",
        dropna: bool = True,
    ) -> TimeAlignmentResult:
        """
        Merge identical timestamps.
        """
        self._validate_time_column(left_df, left_time_col, "left")
        self._validate_time_column(right_df, right_time_col, "right")

        left = self._prepare_time_df(left_df, left_time_col, left_prefix)
        right = self._prepare_time_df(right_df, right_time_col, right_prefix)

        if right_time_col != left_time_col:
            right = right.rename(columns={right_time_col: left_time_col})

        merged = pd.merge(left, right, on=left_time_col, how=how)

        before = len(merged)
        if dropna:
            merged = merged.dropna().reset_index(drop=True)
        dropped = before - len(merged)

        return TimeAlignmentResult(
            data=merged,
            method="exact",
            time_col=left_time_col,
            n_left=len(left),
            n_right=len(right),
            n_output=len(merged),
            dropped_rows=dropped,
            metadata={
                "merge_how": how,
            },
        )

    def align_nearest(
        self,
        left_df: pd.DataFrame,
        right_df: pd.DataFrame,
        left_time_col: str,
        right_time_col: str,
        left_prefix: str = "left",
        right_prefix: str = "right",
        tolerance: float | None = None,
        direction: Literal["backward", "forward", "nearest"] = "nearest",
        dropna: bool = True,
    ) -> TimeAlignmentResult:
        """
        Nearest-neighbor alignment (pandas.merge_asof).
        """
        self._validate_time_column(left_df, left_time_col, "left")
        self._validate_time_column(right_df, right_time_col, "right")

        left = self._prepare_time_df(left_df, left_time_col, left_prefix)
        right = self._prepare_time_df(right_df, right_time_col, right_prefix)

        if right_time_col != left_time_col:
            right = right.rename(columns={right_time_col: left_time_col})

        merged = pd.merge_asof(
            left.sort_values(left_time_col),
            right.sort_values(left_time_col),
            on=left_time_col,
            direction=direction,
            tolerance=tolerance,
        )

        before = len(merged)
        if dropna:
            right_cols = [c for c in merged.columns if c.startswith(f"{right_prefix}__")]
            if right_cols:
                merged = merged.dropna(subset=right_cols)
            merged = merged.reset_index(drop=True)
        dropped = before - len(merged)

        return TimeAlignmentResult(
            data=merged,
            method="nearest",
            time_col=left_time_col,
            n_left=len(left),
            n_right=len(right),
            n_output=len(merged),
            dropped_rows=dropped,
            metadata={
                "tolerance": tolerance,
                "direction": direction,
            },
        )

    def align_interpolated(
        self,
        left_df: pd.DataFrame,
        right_df: pd.DataFrame,
        left_time_col: str,
        right_time_col: str,
        left_prefix: str = "left",
        right_prefix: str = "right",
        numeric_only: bool = True,
    ) -> TimeAlignmentResult:
        """
        Align by interpolating right_df onto the left_df sampeling freq.

        left_df defines the output time axis.
        right_df is interpolated to those timestamps.
        """
        self._validate_time_column(left_df, left_time_col, "left")
        self._validate_time_column(right_df, right_time_col, "right")

        left = self._prepare_time_df(left_df, left_time_col, left_prefix)
        right_raw = right_df.copy()
        right_raw[right_time_col] = pd.to_numeric(right_raw[right_time_col], errors="coerce")
        right_raw = right_raw.dropna(subset=[right_time_col]).sort_values(right_time_col).reset_index(drop=True)

        target_time = left[left_time_col].to_numpy(dtype=float)
        right_time = right_raw[right_time_col].to_numpy(dtype=float)

        out = left.copy()

        if numeric_only:
            candidate_cols = [
                c for c in right_raw.columns
                if c != right_time_col and pd.api.types.is_numeric_dtype(right_raw[c])
            ]
        else:
            candidate_cols = [c for c in right_raw.columns if c != right_time_col]

        for col in candidate_cols:
            values = pd.to_numeric(right_raw[col], errors="coerce").to_numpy(dtype=float)

            valid = np.isfinite(right_time) & np.isfinite(values)
            if valid.sum() < 2:
                out[f"{right_prefix}__{col}"] = np.nan
                continue

            xp = right_time[valid]
            fp = values[valid]

            interp_vals = np.interp(
                x=target_time,
                xp=xp,
                fp=fp,
                left=np.nan,
                right=np.nan,
            )

            outside = (target_time < np.min(xp)) | (target_time > np.max(xp))
            interp_vals[outside] = np.nan

            out[f"{right_prefix}__{col}"] = interp_vals

        return TimeAlignmentResult(
            data=out,
            method="interpolate",
            time_col=left_time_col,
            n_left=len(left),
            n_right=len(right_raw),
            n_output=len(out),
            dropped_rows=0,
            metadata={
                "numeric_only": numeric_only,
                "n_interpolated_columns": len(candidate_cols),
            },
        )

    def auto_align(
        self,
        left_df: pd.DataFrame,
        right_df: pd.DataFrame,
        left_time_col: str,
        right_time_col: str,
        left_prefix: str = "left",
        right_prefix: str = "right",
        tolerance_factor: float = 1.5,
    ) -> TimeAlignmentResult:
        """
        Chooses a reasonable alignment strategy automatically.

            if timestamps match exactly enough -> exact
            otherwise if both time bases are numeric -> nearest with inferred tolerance
        """
        self._validate_time_column(left_df, left_time_col, "left")
        self._validate_time_column(right_df, right_time_col, "right")

        left_t = pd.to_numeric(left_df[left_time_col], errors="coerce").dropna().to_numpy(dtype=float)
        right_t = pd.to_numeric(right_df[right_time_col], errors="coerce").dropna().to_numpy(dtype=float)

        if len(left_t) == 0 or len(right_t) == 0:
            raise ValueError("[ERROR]One or both time columns contain no valid numeric timestamps.")

        left_unique = np.unique(left_t)
        right_unique = np.unique(right_t)
        overlap = np.intersect1d(left_unique, right_unique)

        exact_overlap_ratio = len(overlap) / max(min(len(left_unique), len(right_unique)), 1)

        if exact_overlap_ratio > 0.8:
            return self.align_exact(
                left_df=left_df,
                right_df=right_df,
                left_time_col=left_time_col,
                right_time_col=right_time_col,
                left_prefix=left_prefix,
                right_prefix=right_prefix,
                how="inner",
                dropna=True,
            )

        dt_left = self._infer_dt(left_t)
        dt_right = self._infer_dt(right_t)

        dt_candidates = [dt for dt in (dt_left, dt_right) if dt is not None]
        tolerance = None if not dt_candidates else tolerance_factor * min(dt_candidates)

        return self.align_nearest(
            left_df=left_df,
            right_df=right_df,
            left_time_col=left_time_col,
            right_time_col=right_time_col,
            left_prefix=left_prefix,
            right_prefix=right_prefix,
            tolerance=tolerance,
            direction="nearest",
            dropna=True,
        )

    @staticmethod
    def summarize(result: TimeAlignmentResult) -> dict[str, Any]:
        return {
            "method": result.method,
            "time_col": result.time_col,
            "n_left": result.n_left,
            "n_right": result.n_right,
            "n_output": result.n_output,
            "dropped_rows": result.dropped_rows,
            **result.metadata,
        }


def make_time_aligner(time_unit: str = "s") -> TimeAligner:
    return TimeAligner(time_unit=time_unit)