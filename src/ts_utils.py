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

Phase 5 (notebooks 05-06, added after notebooks 02-04):

* ``fill_with_split`` / ``causal_fill``: natural-NA filling with the train and
  test parts filled separately, and a forward-fill-only (causal) variant;
* a seasonal profile learned on a fit window only (``decompose_stl``,
  ``decompose_mstl``, ``profile_from_components``, ``fit_seasonal_profile``,
  ``SeasonalProfile``) plus the causal trend (``causal_trend``);
* ``build_feature_matrix`` and ``clean_mask`` (lags, rolling statistics,
  decomposition and calendar features; see the function docstring for the
  leakage rules);
* the verified-holiday table loader (``load_holiday_table``, ``holiday_flags``).

Masking and anomaly helpers for notebooks 07-08 are added in later steps.
"""
from __future__ import annotations

from dataclasses import dataclass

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


# --------------------------------------------------------------------------- #
# Filling the natural NaN with a chronological split (notebooks 06 and 08)
# --------------------------------------------------------------------------- #
def fill_with_split(y_raw: pd.Series, cut_pos: int, spec=None, clip_min: float | None = 0.0):
    """Fill the natural NaN of the train part and of the test part separately.

    The train part is filled with train values only, so no test observation can
    reach a training row (a gap that crosses the cut is closed on the train side
    with the last train value). Inside the test part, interpolation uses
    observations that are *later* than the filled position: this is the leakage
    risk of the secondary evaluation, see :func:`clean_mask`.

    Returns ``(filled, flags)`` with the same meaning as :func:`fill_natural_na`.
    """
    train, flags_train = get_filled_target(y_raw.iloc[:cut_pos], spec, clip_min)
    test, flags_test = get_filled_target(y_raw.iloc[cut_pos:], spec, clip_min)
    return pd.concat([train, test]), pd.concat([flags_train, flags_test])


def causal_fill(y_raw: pd.Series) -> pd.Series:
    """Forward fill only: every value uses information available at that time.

    Leading NaN (before the first observation) stay NaN and are dropped later
    with the head of the feature matrix. A long gap repeats a stale value; this
    is the price of causality.
    """
    return y_raw.astype(float).ffill()


# --------------------------------------------------------------------------- #
# Seasonal profile learned on a fit window only (train-only decomposition)
# --------------------------------------------------------------------------- #
def cycle_key(index, period: int) -> np.ndarray:
    """Position of every timestamp inside the seasonal cycle.

    ``24``  -> hour of day (0..23); ``168`` -> hour of week (Monday 00h = 0).
    """
    index = pd.DatetimeIndex(index)
    hour = np.asarray(index.hour)
    if period == 24:
        return hour
    if period == 168:
        return np.asarray(index.day_of_week) * 24 + hour
    raise ValueError("Only the 24-hour and 168-hour cycles are supported for hourly data.")


def _require_hourly(index) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(index)
    if len(index) < 2 or not index.is_monotonic_increasing:
        raise ValueError("The index must be a sorted DatetimeIndex with at least 2 timestamps.")
    if not bool(((index[1:] - index[:-1]) == pd.Timedelta(hours=1)).all()):
        raise ValueError("The index must be regular with a 1-hour step (no gaps, no duplicates).")
    return index


def _nan_free_values(y: pd.Series) -> np.ndarray:
    values = np.asarray(y, dtype=float)
    if np.isnan(values).any():
        raise ValueError("The series passed to a decomposition must not contain NaN (fill it first).")
    return values


@dataclass
class SeasonalProfile:
    """Seasonal pattern learned on a fit window.

    ``tables[period]`` has ``period`` values (zero mean), indexed by
    :func:`cycle_key`. The pattern is a deterministic function of the position
    in the cycle, so it can be applied to any later timestamp without looking at
    later observations.
    """

    tables: dict
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    n_fit: int
    method: str
    profile_days: int | None = None

    @property
    def periods(self) -> tuple:
        return tuple(sorted(self.tables))

    def component(self, index, period: int) -> np.ndarray:
        return self.tables[period][cycle_key(index, period)]

    def apply(self, index, periods=None) -> np.ndarray:
        """Sum of the seasonal components (all periods unless ``periods`` is given)."""
        periods = self.periods if periods is None else tuple(periods)
        total = np.zeros(len(pd.DatetimeIndex(index)))
        for period in periods:
            total += self.component(index, period)
        return total

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "fit_start": str(self.fit_start),
            "fit_end": str(self.fit_end),
            "n_fit": int(self.n_fit),
            "profile_days": self.profile_days,
            "tables": {str(p): [float(v) for v in t] for p, t in self.tables.items()},
        }


def decompose_stl(y: pd.Series, period: int = 24, robust: bool = True, **stl_kwargs) -> pd.DataFrame:
    """STL decomposition (``statsmodels``) -> observed, trend, seasonal, resid."""
    from statsmodels.tsa.seasonal import STL

    values = _nan_free_values(y)
    res = STL(values, period=period, robust=robust, **stl_kwargs).fit()
    return pd.DataFrame(
        {
            "observed": values,
            "trend": np.asarray(res.trend, dtype=float),
            "seasonal": np.asarray(res.seasonal, dtype=float),
            "resid": np.asarray(res.resid, dtype=float),
        },
        index=y.index,
    )


def decompose_mstl(y: pd.Series, periods=(24, 168), iterate: int = 2, robust: bool = True) -> pd.DataFrame:
    """MSTL decomposition (``statsmodels``) -> observed, trend, seasonal_<p>..., resid."""
    from statsmodels.tsa.seasonal import MSTL

    values = _nan_free_values(y)
    periods = [int(p) for p in periods]
    res = MSTL(values, periods=periods, iterate=iterate, stl_kwargs={"robust": robust}).fit()
    seasonal = np.asarray(res.seasonal, dtype=float)
    if seasonal.ndim == 1:
        seasonal = seasonal.reshape(-1, 1)
    out = {"observed": values, "trend": np.asarray(res.trend, dtype=float)}
    for i, period in enumerate(periods):
        out[f"seasonal_{period}"] = seasonal[:, i]
    out["resid"] = np.asarray(res.resid, dtype=float)
    return pd.DataFrame(out, index=y.index)


def profile_from_components(index, seasonal: dict, profile_days: int | None = None,
                            method: str = "stl") -> SeasonalProfile:
    """Collapse seasonal components fitted on ``index`` into a SeasonalProfile.

    ``seasonal`` maps a period to the seasonal component fitted on the window.
    Each component is averaged by position in the cycle and centred. With
    ``profile_days`` only the last ``profile_days`` days of the window are used
    (the pattern of the most recent days); ``None`` uses the whole window.
    """
    index = _require_hourly(index)
    n = len(index)
    selected = np.ones(n, dtype=bool)
    if profile_days is not None:
        if int(profile_days) < 1:
            raise ValueError("profile_days must be a positive number of days or None.")
        selected[: max(0, n - int(profile_days) * 24)] = False
    tables = {}
    for period, component in seasonal.items():
        component = np.asarray(component, dtype=float)
        if component.shape != (n,):
            raise ValueError(f"The seasonal component of period {period} must have length {n}.")
        key = cycle_key(index, int(period))[selected]
        sums = np.bincount(key, weights=component[selected], minlength=int(period))
        counts = np.bincount(key, minlength=int(period))
        table = np.divide(sums, counts, out=np.zeros(int(period)), where=counts > 0)
        tables[int(period)] = table - table.mean()
    return SeasonalProfile(
        tables=tables, fit_start=index[0], fit_end=index[-1], n_fit=n,
        method=method, profile_days=None if profile_days is None else int(profile_days),
    )


def fit_seasonal_profile(y_fit: pd.Series, periods=(24,), robust: bool = True,
                         profile_days: int | None = None, iterate: int = 2):
    """Learn the seasonal profile from ``y_fit`` ONLY (the fit window).

    One period -> STL; several periods -> MSTL. Returns ``(profile, decomposition)``.
    ``y_fit`` must be a regular hourly series without NaN. In cross-validation
    call this once per fold with the training part of the fold.
    """
    _require_hourly(y_fit.index)
    periods = tuple(int(p) for p in periods)
    if len(periods) == 1:
        dec = decompose_stl(y_fit, periods[0], robust=robust)
        seasonal = {periods[0]: dec["seasonal"]}
        method = f"stl{periods[0]}"
    else:
        dec = decompose_mstl(y_fit, periods, iterate=iterate, robust=robust)
        seasonal = {p: dec[f"seasonal_{p}"] for p in periods}
        method = "mstl" + "_".join(str(p) for p in periods)
    return profile_from_components(y_fit.index, seasonal, profile_days, method), dec


def causal_trend(x: pd.Series, window: int) -> pd.Series:
    """Trailing mean over the last ``window`` values *including* the current one.

    Uses no later observation (unlike the two-sided LOESS trend of STL); the
    first ``window - 1`` values are NaN.
    """
    return x.rolling(int(window), min_periods=int(window)).mean()


# --------------------------------------------------------------------------- #
# Verified holiday table (notebook 06)
# --------------------------------------------------------------------------- #
HOLIDAY_FILE = config.ROOT / "src" / "reference" / "china_holidays_2010_2014.csv"
_HOLIDAY_COLUMNS = ("date", "name", "kind", "status", "source_url", "source_note")


def load_holiday_table(path=None):
    """Read the holiday table and report how much of it is verified.

    A row with ``status == "verified"`` must carry an http(s) ``source_url``
    (an official notice); otherwise a ValueError is raised. Returns
    ``(table, report)``.
    """
    path = HOLIDAY_FILE if path is None else path
    table = pd.read_csv(path, comment="#", dtype=str, keep_default_na=False)
    missing = [c for c in _HOLIDAY_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"Holiday table is missing columns: {missing}")
    table["date"] = pd.to_datetime(table["date"], format="%Y-%m-%d")
    for column, allowed in (("kind", {"holiday", "makeup_workday"}), ("status", {"verified", "unverified"})):
        bad = sorted(set(table[column]) - allowed)
        if bad:
            raise ValueError(f"Column {column!r} has invalid values {bad}; allowed: {sorted(allowed)}")
    no_source = table[(table["status"] == "verified") & ~table["source_url"].str.startswith(("http://", "https://"))]
    if len(no_source):
        raise ValueError(
            "Rows marked 'verified' need an http(s) source_url: "
            + ", ".join(no_source["date"].dt.strftime("%Y-%m-%d"))
        )
    by_year = table.groupby([table["date"].dt.year, "status"]).size().unstack(fill_value=0)
    report = {
        "path": str(path),
        "n_rows": int(len(table)),
        "n_verified": int((table["status"] == "verified").sum()),
        "n_unverified": int((table["status"] == "unverified").sum()),
        "rows_per_year_and_status": {int(y): {str(k): int(v) for k, v in row.items()} for y, row in by_year.iterrows()},
    }
    return table, report


def holiday_flags(index, table: pd.DataFrame, include_unverified: bool = False) -> pd.DataFrame:
    """0/1 flags ``is_holiday`` and ``is_makeup_workday`` per timestamp (by calendar day).

    Unverified rows are ignored unless ``include_unverified`` is True (never
    used for the main features).
    """
    index = pd.DatetimeIndex(index)
    rows = table if include_unverified else table[table["status"] == "verified"]
    days = index.normalize()
    flags = {}
    for kind, column in (("holiday", "is_holiday"), ("makeup_workday", "is_makeup_workday")):
        dates = pd.DatetimeIndex(rows.loc[rows["kind"] == kind, "date"])
        flags[column] = np.asarray(days.isin(dates), dtype=float)
    return pd.DataFrame(flags, index=index)


# --------------------------------------------------------------------------- #
# Feature matrix for one-step-ahead forecasting (notebooks 06 and 08)
# --------------------------------------------------------------------------- #
FEATURE_GROUPS = ("lags", "rolling", "decomposition", "calendar", "holiday")


def build_feature_matrix(y_features: pd.Series, y_target: pd.Series, imputed: pd.Series,
                         profile: SeasonalProfile, *, p: int = 28, roll_windows=(6, 24, 168),
                         trend_window: int = 168, holiday: pd.DataFrame | None = None,
                         clean_windows=(28, 168), drop_na: bool = True):
    """Build the feature matrix. The index of a row is the TARGET time ``tau``.

    The model predicts ``y[tau]`` from information available at ``tau - 1``:

    * ``lag_k`` = ``y_features[tau - k]``, k = 1..p;
    * ``roll<w>_{mean,std,min,max,skew}`` over ``y_features[tau - w .. tau - 1]``
      (shift by 1 before rolling; the skewness of a constant window is set to 0);
    * ``seasonal_p<period>``: value of the *train-only* profile at ``tau`` (a
      deterministic function of the hour, it does not look at any observation);
    * ``deseas_lag1`` / ``trend_lag1`` / ``detrended_lag1``: the deseasonalized
      series (``y - profile``), its causal trailing-mean trend and the difference,
      all taken at ``tau - 1``;
    * calendar features of ``tau`` (known in advance): sin/cos of hour (T=24),
      day_of_week (T=7) and month (T=12, month - 1);
    * optional verified holiday flags of ``tau`` (``holiday``).

    ``y_features`` is the series the features are computed from (linearly filled
    or causally filled); ``y_target`` is the raw observed series (NaN = missing);
    ``imputed`` is True where ``y_target`` is NaN. Meta columns: ``target``
    (observed value or NaN), ``target_filled`` (``y_features[tau]``),
    ``target_observed`` and ``n_imputed_last_<w>`` (imputed values among the
    ``w`` hours before ``tau``; see :func:`clean_mask`).

    Returns ``(matrix, info)``; ``info`` lists the feature columns and groups.
    """
    idx = _require_hourly(y_features.index)
    for name, other in (("y_target", y_target), ("imputed", imputed)):
        if not other.index.equals(idx):
            raise ValueError(f"{name} must have the same index as y_features.")
    y = y_features.astype(float)
    imp = imputed.astype(int)

    cols: dict = {}
    groups: dict = {g: [] for g in FEATURE_GROUPS}

    def add(name, values, group):
        cols[name] = pd.Series(np.asarray(values, dtype=float), index=idx)
        groups[group].append(name)

    for k in range(1, int(p) + 1):
        add(f"lag_{k}", y.shift(k), "lags")

    base = y.shift(1)
    for w in roll_windows:
        roll = base.rolling(int(w), min_periods=int(w))
        skew = roll.skew()
        skew = skew.mask((roll.count() >= int(w)) & skew.isna(), 0.0)
        add(f"roll{w}_mean", roll.mean(), "rolling")
        add(f"roll{w}_std", roll.std(), "rolling")
        add(f"roll{w}_min", roll.min(), "rolling")
        add(f"roll{w}_max", roll.max(), "rolling")
        add(f"roll{w}_skew", skew, "rolling")

    deseasonalized = y - profile.apply(idx)
    trend = causal_trend(deseasonalized, trend_window)
    for period in profile.periods:
        add(f"seasonal_p{period}", profile.component(idx, period), "decomposition")
    add("deseas_lag1", deseasonalized.shift(1), "decomposition")
    add("trend_lag1", trend.shift(1), "decomposition")
    add("detrended_lag1", (deseasonalized - trend).shift(1), "decomposition")

    for name, values, period in (("hour", idx.hour, 24), ("dow", idx.day_of_week, 7), ("month", idx.month - 1, 12)):
        angle = 2.0 * np.pi * np.asarray(values, dtype=float) / period
        add(f"{name}_sin", np.sin(angle), "calendar")
        add(f"{name}_cos", np.cos(angle), "calendar")

    if holiday is not None:
        aligned = holiday.reindex(idx)
        for column in aligned.columns:
            add(column, aligned[column], "holiday")

    features = pd.DataFrame(cols, index=idx)
    meta = pd.DataFrame(
        {"target": y_target.astype(float), "target_filled": y, "target_observed": y_target.notna()},
        index=idx,
    )
    count_cols = []
    for w in clean_windows:
        name = f"n_imputed_last_{w}"
        meta[name] = imp.shift(1).rolling(int(w), min_periods=int(w)).sum()
        count_cols.append(name)

    matrix = pd.concat([meta, features], axis=1)
    n_before = len(matrix)
    if drop_na:
        valid = features.notna().all(axis=1) & meta[count_cols].notna().all(axis=1)
        matrix = matrix[valid]
    for name in count_cols:
        if not matrix[name].isna().any():   # with drop_na=False the head keeps NaN counts
            matrix[name] = matrix[name].astype(int)

    info = {
        "n_rows_before_drop": int(n_before),
        "n_rows": int(len(matrix)),
        "n_dropped": int(n_before - len(matrix)),
        "first_row": matrix.index[0] if len(matrix) else None,
        "p": int(p),
        "roll_windows": [int(w) for w in roll_windows],
        "trend_window": int(trend_window),
        "clean_windows": [int(w) for w in clean_windows],
        "profile_method": profile.method,
        "profile_fit_start": str(profile.fit_start),
        "profile_fit_end": str(profile.fit_end),
        "feature_columns": list(features.columns),
        "groups": groups,
    }
    return matrix, info


def clean_mask(matrix: pd.DataFrame, window: int) -> pd.Series:
    """Rows whose target is observed and whose last ``window`` hours contain no imputed value.

    These rows are not affected by the leakage of interpolation (the fill of a
    gap uses observations after the gap). ``window`` must be one of the
    ``clean_windows`` used to build the matrix.
    """
    return (matrix[f"n_imputed_last_{window}"] == 0) & matrix["target_observed"]