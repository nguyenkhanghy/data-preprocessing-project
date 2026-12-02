"""Time Series helpers shared by several notebooks.

Functions are moved here from a notebook only when two or more notebooks use
them.

Phase 4: analysis of runs of consecutive missing values (``na_runs``,
``summarize_runs``).

Phase 5 (notebooks 02-04):

* gap-length bins and per-position run lengths;
* interpolation methods (``fill_series``) and the gap-aware policy used to
  fill the natural missing values of ``pm2.5`` (``fill_natural_na``);
* artificial masks (isolated points / blocks) and ``evaluate_fill``;
* Ljung-Box test and Holm correction implemented with NumPy/SciPy;
* Phillips-Perron unit-root test (not available in ``statsmodels``) built on
  NumPy and the MacKinnon p-values of ``statsmodels``;
* the chronological train/test cut.

Masking, feature matrix and decomposition helpers for notebooks 05-08 are
added in later steps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import interpolate as sci_interpolate
from scipy import stats

from . import config


# --------------------------------------------------------------------------- #
# Runs of consecutive missing values (Phase 4)
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Gap-length bins
# --------------------------------------------------------------------------- #
# (label, min length, max length or None). Lengths are numbers of hourly steps.
LENGTH_BINS = [
    ("1", 1, 1),
    ("2-3", 2, 3),
    ("4-12", 4, 12),
    ("13-24", 13, 24),
    ("25+", 25, None),
]
BIN_LABELS = [b[0] for b in LENGTH_BINS]


def length_bin(length):
    """Map gap length(s) to the labels of ``LENGTH_BINS`` (scalar or array)."""
    arr = np.asarray(length)
    out = np.empty(arr.shape, dtype=object)
    for label, lo, hi in LENGTH_BINS:
        sel = arr >= lo
        if hi is not None:
            sel = sel & (arr <= hi)
        out[sel] = label
    return out if out.ndim else out.item()


def run_length_per_position(mask) -> np.ndarray:
    """For every ``True`` position return the length of its run (0 elsewhere)."""
    mask = np.asarray(mask, dtype=bool)
    out = np.zeros(len(mask), dtype=int)
    if not mask.any():
        return out
    padded = np.concatenate(([0], mask.astype(np.int8), [0]))
    change = np.diff(padded)
    for s, e in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1)):
        out[s:e] = e - s
    return out


def observed_runs(series: pd.Series) -> pd.DataFrame:
    """Runs of consecutive *observed* values (complement of :func:`na_runs`)."""
    return na_runs(pd.Series(series.notna().to_numpy(), index=series.index))


# --------------------------------------------------------------------------- #
# Interpolation methods
# --------------------------------------------------------------------------- #
FILL_METHODS = ("ffill", "linear", "poly2", "poly3", "cubic", "local2", "local3")


def _fill_edges(values: np.ndarray) -> np.ndarray:
    """Leading NaN take the first observed value, trailing NaN the last one."""
    return pd.Series(values).ffill().bfill().to_numpy()


def _local_poly_fill(x: np.ndarray, degree: int, half_window: int = 12) -> np.ndarray:
    """Fill each interior gap with a least-squares polynomial of ``degree``.

    The polynomial is fitted to at most ``half_window`` observed points on each
    side of the gap (so at most ``2 * half_window`` points). Unlike a global
    interpolating spline it does not pass exactly through the neighbours.
    """
    n = len(x)
    out = x.copy()
    obs = ~np.isnan(x)
    idx_obs = np.flatnonzero(obs)
    isna = ~obs
    padded = np.concatenate(([0], isna.astype(np.int8), [0]))
    change = np.diff(padded)
    for s, e in zip(np.flatnonzero(change == 1), np.flatnonzero(change == -1)):
        if s == 0 or e == n:  # edges are handled by _fill_edges
            continue
        i = np.searchsorted(idx_obs, s)
        j = np.searchsorted(idx_obs, e)
        pts = np.concatenate([idx_obs[max(0, i - half_window):i], idx_obs[j:j + half_window]])
        deg = min(degree, len(pts) - 1)
        center = 0.5 * (s + e - 1)
        scale = max(0.5 * (pts.max() - pts.min()), 1.0)
        coef = np.polyfit((pts - center) / scale, x[pts], deg)
        out[s:e] = np.polyval(coef, (np.arange(s, e) - center) / scale)
    return out


def fill_series(series, method: str = "linear", clip_min: float | None = None) -> pd.Series:
    """Fill the NaN of a regularly spaced series with the chosen method.

    Methods
    -------
    ``ffill``   forward fill.
    ``linear``  linear interpolation between the neighbouring observations.
    ``poly2`` / ``poly3``  ``pandas.Series.interpolate(method="polynomial")``;
        in practice a spline of that degree (see notebook 02, check cell).
    ``cubic``   interpolating cubic spline (``scipy.interpolate.CubicSpline``).
    ``local2`` / ``local3``  own implementation: local least-squares polynomial.

    Only gaps *between* two observations are interpolated; leading NaN take the
    first observation and trailing NaN the last one, for every method.
    ``clip_min`` (e.g. 0 for a concentration) is applied to imputed positions
    only. Positions are used as the time axis (the index must be regular).
    """
    x = np.asarray(series, dtype=float).copy()
    n = len(x)
    obs = ~np.isnan(x)
    if obs.sum() < 4:
        raise ValueError("At least 4 observed values are required.")
    t = np.arange(n)
    first, last = np.flatnonzero(obs)[[0, -1]]
    inside = (~obs) & (t > first) & (t < last)

    if method == "ffill":
        out = _fill_edges(pd.Series(x).ffill().to_numpy())
    elif method == "linear":
        out = x.copy()
        out[~obs] = np.interp(t[~obs], t[obs], x[obs])  # np.interp clamps at the edges
    elif method in ("poly2", "poly3"):
        order = int(method[-1])
        out = pd.Series(x).interpolate(method="polynomial", order=order, limit_area="inside").to_numpy()
        out = _fill_edges(out)
    elif method == "cubic":
        out = x.copy()
        spline = sci_interpolate.CubicSpline(t[obs], x[obs])
        out[inside] = spline(t[inside])
        out = _fill_edges(out)
    elif method in ("local2", "local3"):
        out = _fill_edges(_local_poly_fill(x, int(method[-1])))
    else:
        raise ValueError(f"Unknown method {method!r}; choose from {FILL_METHODS}.")

    out = np.array(out, dtype=float)  # writable copy (pandas may return read-only views)
    if clip_min is not None:
        out[~obs] = np.maximum(out[~obs], clip_min)
    return pd.Series(out, index=getattr(series, "index", None))


# --------------------------------------------------------------------------- #
# Natural missing values: gap-aware policy
# --------------------------------------------------------------------------- #
def fill_natural_na(series: pd.Series, spec, clip_min: float | None = 0.0):
    """Fill the natural NaN of ``series``.

    ``spec`` is either a method name (used for every gap) or a dict
    ``{bin label: method}`` covering every label of ``BIN_LABELS`` (a gap is
    filled with the method of the bin of its length).

    Returns ``(filled, flags)``; ``flags`` has ``is_imputed``, ``gap_length``,
    ``gap_bin``, ``method`` (``edge`` for leading/trailing gaps).
    """
    x = series.to_numpy(dtype=float)
    isna = np.isnan(x)
    spec_map = {b: spec for b in BIN_LABELS} if isinstance(spec, str) else dict(spec)
    absent = [b for b in BIN_LABELS if b not in spec_map]
    if absent:
        raise ValueError(f"spec has no method for bins {absent}")

    run_len = run_length_per_position(isna)
    out = x.copy()
    method_col = np.full(len(x), "", dtype=object)
    bin_col = np.full(len(x), "", dtype=object)
    idx_na = np.flatnonzero(isna)
    if len(idx_na):
        bins = length_bin(run_len[idx_na])
        cache = {m: fill_series(series, m, clip_min).to_numpy() for m in sorted(set(spec_map.values()))}
        for b in BIN_LABELS:
            pos = idx_na[bins == b]
            if len(pos):
                out[pos] = cache[spec_map[b]][pos]
                method_col[pos] = spec_map[b]
                bin_col[pos] = b
        obs_pos = np.flatnonzero(~isna)
        edge = idx_na[(idx_na < obs_pos[0]) | (idx_na > obs_pos[-1])]
        if len(edge):
            out[edge] = _fill_edges(x)[edge]
            method_col[edge] = "edge"
    flags = pd.DataFrame(
        {"is_imputed": isna, "gap_length": run_len, "gap_bin": bin_col, "method": method_col},
        index=series.index,
    )
    return pd.Series(out, index=series.index, name=series.name), flags


def get_filled_target(series: pd.Series, spec=None, clip_min: float | None = 0.0):
    """Fill the natural NaN using ``config.NATURAL_NA_METHOD`` (or ``spec``)."""
    spec = spec if spec is not None else config.NATURAL_NA_METHOD
    if spec is None:
        raise RuntimeError(
            "config.NATURAL_NA_METHOD is None. Run notebook 02 and paste the printed "
            "NATURAL_NA_METHOD line into src/config.py, then restart the kernel."
        )
    return fill_natural_na(series, spec, clip_min)


# --------------------------------------------------------------------------- #
# Artificial masks and evaluation (notebook 02)
# --------------------------------------------------------------------------- #
def make_point_mask(is_obs, fraction: float, rng: np.random.Generator) -> np.ndarray:
    """Mask ``fraction`` of the observed values, chosen uniformly (MCAR).

    The first and last observed values are never masked so that every masked
    point lies between two observations.
    """
    is_obs = np.asarray(is_obs, dtype=bool)
    cand = np.flatnonzero(is_obs)[1:-1]
    k = int(round(fraction * is_obs.sum()))
    mask = np.zeros(len(is_obs), dtype=bool)
    mask[rng.choice(cand, size=k, replace=False)] = True
    return mask


def make_block_mask(is_obs, fraction: float, rng: np.random.Generator, length_pool,
                    max_tries: int = 500_000) -> np.ndarray:
    """Mask blocks of consecutive observed values (total = ``fraction`` of the observed).

    Block lengths are drawn with replacement from ``length_pool`` (the empirical
    lengths of the natural gaps). Every block lies inside an observed region and
    keeps at least one observed neighbour on each side; blocks never touch.
    """
    is_obs = np.asarray(is_obs, dtype=bool)
    n = len(is_obs)
    target = int(round(fraction * is_obs.sum()))
    pool = np.asarray(length_pool, dtype=int)
    avail = is_obs.copy()
    mask = np.zeros(n, dtype=bool)
    total = tries = 0
    while total < target:
        tries += 1
        if tries > max_tries:
            raise RuntimeError("Could not place the requested blocks.")
        length = int(min(rng.choice(pool), target - total))
        start = int(rng.integers(1, n - length - 1))
        lo, hi = start - 1, start + length  # neighbours on each side (inclusive)
        if avail[lo:hi + 1].all():
            mask[start:start + length] = True
            avail[lo:hi + 1] = False
            total += length
    return mask


def ljung_box(x, lags: int, model_df: int = 0) -> dict:
    """Ljung-Box test for autocorrelation up to ``lags`` (own implementation).

    Q = n (n + 2) sum_{k=1..h} rho_k^2 / (n - k), compared with chi-square(h - model_df).
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    centered = x - x.mean()
    denom = float(centered @ centered)
    if n <= lags + 1 or denom == 0.0:
        return {"stat": np.nan, "pvalue": np.nan, "acf1": np.nan, "n": n}
    k = np.arange(1, lags + 1)
    rho = np.array([(centered[i:] @ centered[:-i]) / denom for i in k])
    q = float(n * (n + 2) * np.sum(rho ** 2 / (n - k)))
    return {"stat": q, "pvalue": float(stats.chi2.sf(q, lags - model_df)), "acf1": float(rho[0]), "n": n}


def holm_adjust(pvalues) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, (m - rank) * p[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def evaluate_fill(truth, mask, methods=FILL_METHODS, lb_lag: int = 24,
                  block_min_len: int = 24, block_lb_lag: int = 10):
    """Score interpolation methods on artificially masked positions.

    ``truth`` is the full series (NaN at natural gaps), ``mask`` marks the
    positions hidden for the experiment. Errors are ``filled - truth`` at masked
    positions only (negative fills are clipped to 0 before scoring).

    Returns ``(summary, by_bin)``: one row per method, and one row per
    (method, gap-length bin of the masked run).
    """
    truth = np.asarray(truth, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    hidden = truth.copy()
    hidden[mask] = np.nan
    run_len = run_length_per_position(mask)
    bins = length_bin(run_len[mask])
    runs = na_runs(pd.Series(mask))
    long_runs = runs[runs["length"] >= block_min_len]

    rows, bin_rows = [], []
    for method in methods:
        raw = fill_series(hidden, method).to_numpy()
        filled = fill_series(hidden, method, clip_min=0.0).to_numpy()
        err = filled[mask] - truth[mask]
        lb = ljung_box(err, lb_lag)
        err_full = np.full(len(truth), np.nan)
        err_full[mask] = err
        rejections = [
            ljung_box(err_full[s:s + L], block_lb_lag)["pvalue"] < 0.05
            for s, L in zip(long_runs["start_pos"], long_runs["length"])
        ]
        rows.append({
            "method": method,
            "n_masked": int(mask.sum()),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "bias": float(np.mean(err)),
            "n_negative": int((raw[mask] < 0).sum()),
            "lb_stat": lb["stat"],
            "lb_pvalue": lb["pvalue"],
            "acf1": lb["acf1"],
            "n_blocks_ge_min": len(rejections),
            "share_blocks_reject": float(np.mean(rejections)) if rejections else np.nan,
        })
        for b in BIN_LABELS:
            sel = bins == b
            if sel.any():
                bin_rows.append({
                    "method": method, "bin": b, "n": int(sel.sum()),
                    "mae": float(np.mean(np.abs(err[sel]))),
                    "rmse": float(np.sqrt(np.mean(err[sel] ** 2))),
                })
    return pd.DataFrame(rows), pd.DataFrame(bin_rows)


# --------------------------------------------------------------------------- #
# Phillips-Perron unit-root test (notebook 04)
# --------------------------------------------------------------------------- #
def phillips_perron(y, regression: str = "c", lags: int | None = None) -> dict:
    """Phillips-Perron Z_t test (H0: unit root), implemented with NumPy.

    Regression: y_t = [c] [+ trend] + rho * y_{t-1} + u_t. The t-statistic of
    (rho - 1) is corrected for serial correlation and heteroskedasticity of u
    with a Bartlett (Newey-West) long-run variance:

        Z_t = sqrt(g0 / lam2) * t_rho - 0.5 * (lam2 - g0) / sqrt(lam2) * T * se(rho) / s

    with g0 = SSR / T, lam2 = g0 + 2 sum_{j=1..q} (1 - j/(q+1)) g_j and
    s^2 = SSR / (T - k). Default q = ceil(12 (T / 100)^(1/4)).
    The p-value and critical values use the MacKinnon approximation of the
    Dickey-Fuller distribution (same asymptotic law as Z_t).
    """
    if regression not in ("c", "ct"):
        raise ValueError("regression must be 'c' or 'ct'")
    y = np.asarray(y, dtype=float)
    if np.isnan(y).any():
        raise ValueError("The series contains NaN.")
    T = len(y) - 1
    dep, lag = y[1:], y[:-1]
    cols = [lag, np.ones(T)]
    if regression == "ct":
        cols.append(np.arange(1, T + 1) / T)
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X, dep, rcond=None)
    u = dep - X @ beta
    k = X.shape[1]
    ssr = float(u @ u)
    s2 = ssr / (T - k)
    se_rho = float(np.sqrt(s2 * np.linalg.inv(X.T @ X)[0, 0]))
    t_rho = (beta[0] - 1.0) / se_rho
    q = int(lags) if lags is not None else int(np.ceil(12.0 * (T / 100.0) ** 0.25))
    g0 = ssr / T
    lam2 = g0
    for j in range(1, q + 1):
        lam2 += 2.0 * (1.0 - j / (q + 1.0)) * float(u[j:] @ u[:-j]) / T
    stat = np.sqrt(g0 / lam2) * t_rho - 0.5 * (lam2 - g0) / np.sqrt(lam2) * T * se_rho / np.sqrt(s2)

    try:  # statsmodels 0.15 keeps these helpers in tsa.adfvalues
        from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
    except ImportError:  # older layouts
        from statsmodels.tsa.stattools import mackinnoncrit, mackinnonp
    crit = mackinnoncrit(N=1, regression=regression, nobs=T)
    return {
        "stat": float(stat),
        "pvalue": float(mackinnonp(stat, regression=regression, N=1)),
        "lags": q,
        "nobs": T,
        "critical_values": {"1%": float(crit[0]), "5%": float(crit[1]), "10%": float(crit[2])},
    }


# --------------------------------------------------------------------------- #
# Chronological train/test cut
# --------------------------------------------------------------------------- #
def train_test_cut(index: pd.DatetimeIndex, fraction: float | None = None):
    """Position and timestamp of the first test row.

    The cut is the January-1st boundary closest to ``fraction * len(index)``,
    so that the test set covers whole calendar years.
    """
    fraction = config.TRAIN_FRACTION if fraction is None else fraction
    if fraction is None:
        raise RuntimeError("config.TRAIN_FRACTION is None.")
    index = pd.DatetimeIndex(index)
    target = int(round(fraction * len(index)))
    boundaries = np.flatnonzero(np.diff(index.year) != 0) + 1
    pos = int(boundaries[np.argmin(np.abs(boundaries - target))]) if len(boundaries) else target
    return pos, index[pos]