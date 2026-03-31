from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class ActiveWindowSelectionResult:
    filtered_df: pd.DataFrame
    scores: pd.DataFrame
    selected_window_ids: list[int | float | str]


def _safe_stat(series: pd.Series, stat: str) -> float:
    vals = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if vals.empty:
        return 0.0
    if stat == "std":
        return float(vals.std(ddof=0))
    if stat == "range":
        return float(vals.max() - vals.min())
    if stat == "mad":
        med = float(vals.median())
        return float(np.median(np.abs(vals.to_numpy() - med)))
    raise ValueError(f"Unknown stat: {stat}")


def _normalize_score(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce").fillna(0.0)
    scale = float(s.quantile(0.95))
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(s.max())
    if not np.isfinite(scale) or scale <= 1e-12:
        return pd.Series(np.zeros(len(s)), index=s.index, dtype=float)
    return (s / scale).clip(lower=0.0)


def score_windows(
    df: pd.DataFrame,
    *,
    window_col: str = "window_id",
    y_real_col: str = "y_real",
    delta_col: str = "delta",
    control_candidates: Iterable[str] = ("u_cmd", "control", "controller_output"),
    extra_signal_candidates: Iterable[str] = ("error", "reference"),
) -> pd.DataFrame:
    if window_col not in df.columns:
        raise KeyError(f"Expected '{window_col}' in dataset")

    rows: list[dict[str, float | int | str]] = []
    grouped = df.groupby(window_col, sort=False)
    for window_id, g in grouped:
        row: dict[str, float | int | str] = {
            window_col: window_id,
            "n_rows": int(len(g)),
        }

        if y_real_col in g.columns:
            row["y_real_std"] = _safe_stat(g[y_real_col], "std")
            row["y_real_range"] = _safe_stat(g[y_real_col], "range")
        else:
            row["y_real_std"] = 0.0
            row["y_real_range"] = 0.0

        if delta_col in g.columns:
            row["delta_std"] = _safe_stat(g[delta_col], "std")
            row["delta_range"] = _safe_stat(g[delta_col], "range")
        else:
            row["delta_std"] = 0.0
            row["delta_range"] = 0.0

        ctrl_col = next((c for c in control_candidates if c in g.columns), None)
        row["control_std"] = _safe_stat(g[ctrl_col], "std") if ctrl_col else 0.0
        row["control_range"] = _safe_stat(g[ctrl_col], "range") if ctrl_col else 0.0

        extra_col = next((c for c in extra_signal_candidates if c in g.columns), None)
        row["extra_std"] = _safe_stat(g[extra_col], "std") if extra_col else 0.0
        row["extra_range"] = _safe_stat(g[extra_col], "range") if extra_col else 0.0

        if "start_idx" in g.columns:
            row["start_idx"] = float(pd.to_numeric(g["start_idx"], errors="coerce").min())

        rows.append(row)

    scores = pd.DataFrame(rows)
    if scores.empty:
        return scores

    components = {
        "y_real_std_n": _normalize_score(scores["y_real_std"]),
        "y_real_range_n": _normalize_score(scores["y_real_range"]),
        "delta_std_n": _normalize_score(scores["delta_std"]),
        "delta_range_n": _normalize_score(scores["delta_range"]),
        "control_std_n": _normalize_score(scores["control_std"]),
        "control_range_n": _normalize_score(scores["control_range"]),
        "extra_std_n": _normalize_score(scores["extra_std"]),
        "extra_range_n": _normalize_score(scores["extra_range"]),
    }
    for name, values in components.items():
        scores[name] = values

    scores["activity_score"] = (
        0.22 * scores["y_real_std_n"]
        + 0.18 * scores["y_real_range_n"]
        + 0.22 * scores["delta_std_n"]
        + 0.18 * scores["delta_range_n"]
        + 0.10 * scores["control_std_n"]
        + 0.05 * scores["control_range_n"]
        + 0.03 * scores["extra_std_n"]
        + 0.02 * scores["extra_range_n"]
    )

    sort_cols = ["activity_score"]
    ascending = [False]
    if "start_idx" in scores.columns:
        sort_cols.append("start_idx")
        ascending.append(True)

    return scores.sort_values(sort_cols, ascending=ascending).reset_index(drop=True)


def select_active_windows(
    df: pd.DataFrame,
    *,
    activity_quantile: float = 0.0,
    top_active_windows: int = 0,
    min_active_windows: int = 0,
    window_col: str = "window_id",
) -> ActiveWindowSelectionResult:
    if window_col not in df.columns:
        return ActiveWindowSelectionResult(
            filtered_df=df.copy(),
            scores=pd.DataFrame(),
            selected_window_ids=[],
        )

    scores = score_windows(df, window_col=window_col)
    if scores.empty:
        return ActiveWindowSelectionResult(
            filtered_df=df.copy(),
            scores=scores,
            selected_window_ids=[],
        )

    keep_ids: list[int | float | str]

    if top_active_windows and top_active_windows > 0:
        keep_ids = scores.head(int(top_active_windows))[window_col].tolist()
    elif activity_quantile and activity_quantile > 0.0:
        q = float(np.clip(activity_quantile, 0.0, 0.999999))
        threshold = float(scores["activity_score"].quantile(q))
        keep_ids = scores.loc[scores["activity_score"] >= threshold, window_col].tolist()
    else:
        keep_ids = scores[window_col].tolist()

    if min_active_windows and len(keep_ids) < int(min_active_windows):
        keep_ids = scores.head(int(min_active_windows))[window_col].tolist()

    keep_ids = list(dict.fromkeys(keep_ids))
    filtered_df = df[df[window_col].isin(keep_ids)].copy().reset_index(drop=True)

    scores = scores.copy()
    scores["selected"] = scores[window_col].isin(keep_ids)

    return ActiveWindowSelectionResult(
        filtered_df=filtered_df,
        scores=scores,
        selected_window_ids=keep_ids,
    )
