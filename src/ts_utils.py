"""Time Series helpers shared by several notebooks.

Functions are moved here from a notebook only when two or more notebooks use
them. Phase 4 needs only the analysis of runs of consecutive missing values;
masking, feature matrix and decomposition helpers are added in later phases.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def na_runs(is_na: pd.Series) -> pd.DataFrame:
    """Describe every run of consecutive ``True`` values (missing observations).

    Parameters
    ----------
    is_na : boolean Series, one entry per time step, in time order.

    Returns
    -------
    DataFrame with columns ``start`` and ``end`` (index labels, both inclusive),
    ``length`` (number of steps) and ``start_pos`` (positional start).
    """
    mask = np.asarray(is_na, dtype=bool)
    columns = ["start", "end", "length", "start_pos"]
    if not mask.any():
        return pd.DataFrame(columns=columns)
    padded = np.concatenate(([0], mask.astype(np.int8), [0]))
    change = np.diff(padded)
    starts = np.flatnonzero(change == 1)
    ends = np.flatnonzero(change == -1)  # exclusive
    index = is_na.index
    return pd.DataFrame(
        {
            "start": index[starts],
            "end": index[ends - 1],
            "length": ends - starts,
            "start_pos": starts,
        }
    )


def summarize_runs(runs: pd.DataFrame, n_total: int) -> dict:
    """Summary statistics of the runs returned by :func:`na_runs`."""
    if runs.empty:
        return {"n_runs": 0, "n_na": 0, "na_fraction": 0.0}
    lengths = runs["length"].to_numpy()
    total_na = int(lengths.sum())
    longest = runs.loc[runs["length"].idxmax()]
    last = runs.iloc[-1]
    return {
        "n_runs": int(len(lengths)),
        "n_na": total_na,
        "na_fraction": float(total_na / n_total),
        "length_min": int(lengths.min()),
        "length_median": float(np.median(lengths)),
        "length_p90": float(np.percentile(lengths, 90)),
        "length_max": int(lengths.max()),
        "share_of_na_in_runs_len_1": float(lengths[lengths == 1].sum() / total_na),
        "share_of_na_in_runs_len_le_3": float(lengths[lengths <= 3].sum() / total_na),
        "share_of_na_in_runs_len_ge_24": float(lengths[lengths >= 24].sum() / total_na),
        "longest_run_start": str(longest["start"]),
        "longest_run_end": str(longest["end"]),
        "starts_with_na": bool(runs["start_pos"].iloc[0] == 0),
        "ends_with_na": bool(last["start_pos"] + last["length"] == n_total),
    }
