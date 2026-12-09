"""Outbreak ground truth (plan 6.2): endemic channel from PRIOR years only,
outbreak week = cases above the channel's upper limit (and above a small floor),
episode = at least 2 consecutive outbreak weeks. Defined before looking at results.
"""
import warnings
import numpy as np
import pandas as pd

# Fixed in advance (config/detect section would mirror these)
CHANNEL_QUANTILE = 0.90
CHANNEL_WINDOW = 1          # same ISO week +/- 1 week
MIN_PRIOR_YEARS = 2
MIN_OUTBREAK_CASES = 5      # floor so 1 -> 3 cases is not an "outbreak"
MIN_EPISODE_WEEKS = 2


def _iso(index):
    iso = index.isocalendar()
    return iso["year"].to_numpy().astype(int), np.minimum(iso["week"].to_numpy().astype(int), 52) - 1


def endemic_channel(X, q=CHANNEL_QUANTILE, window=CHANNEL_WINDOW, min_prior_years=MIN_PRIOR_YEARS):
    """X: DataFrame (weeks x units) of weekly cases, NaN where a unit is not reporting.
    Returns DataFrame of the upper limit, same shape. Year Y uses only years < Y."""
    yr, wk = _iso(X.index)
    years = np.unique(yr)
    U = X.shape[1]
    cube = np.full((U, len(years), 52), np.nan)
    yi = np.searchsorted(years, yr)
    cube[:, yi, wk] = X.to_numpy().T
    upper = np.full((U, len(years), 52), np.nan)
    for j in range(1, len(years)):
        prior = cube[:, :j, :]
        parts = [np.roll(prior, s, axis=2) for s in range(-window, window + 1)]
        pool = np.concatenate(parts, axis=1)
        n_ok = np.sum(~np.isnan(pool), axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            qv = np.nanquantile(pool, q, axis=1)
        qv[n_ok < min_prior_years * (2 * window + 1)] = np.nan
        upper[:, j, :] = qv
    out = upper[:, yi, wk].T
    return pd.DataFrame(out, index=X.index, columns=X.columns)


def outbreak_weeks(X, upper, min_cases=MIN_OUTBREAK_CASES):
    ok = upper.notna() & X.notna()
    return ((X > upper) & (X >= min_cases) & ok), ok


def episodes(flag, min_weeks=MIN_EPISODE_WEEKS):
    """flag: 1-D boolean array. Returns list of (start, end) inclusive indices of runs >= min_weeks."""
    out, i, n = [], 0, len(flag)
    while i < n:
        if flag[i]:
            j = i
            while j + 1 < n and flag[j + 1]:
                j += 1
            if j - i + 1 >= min_weeks:
                out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out
