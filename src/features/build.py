"""Stage C (no-climate baseline): lags, seasonality, spatial lag, targets, splits.

Leakage rule (plan 5.3): a row is an ORIGIN week t. Every feature uses data
observed at or before t only. Targets are y(t+h), h = 1..4, with
y = log1p(cases). One row per (unit, origin week).
"""
import numpy as np
import pandas as pd
from scipy import sparse

HORIZONS = (1, 2, 3, 4)
N_LAGS = 8            # lag0 (origin week) .. lag7


def _neighbor_matrix(nbr, units):
    idx = {u: i for i, u in enumerate(units)}
    sub = nbr[nbr.unit_id.isin(idx) & nbr.neighbour_id.isin(idx)]
    r = sub.unit_id.map(idx).to_numpy()
    c = sub.neighbour_id.map(idx).to_numpy()
    return sparse.csr_matrix((sub.weight.to_numpy(), (r, c)), shape=(len(units), len(units)))


def _spatial_mean(Y, W):
    """Weighted mean of neighbours' values, ignoring NaN neighbours (renormalised)."""
    v = np.nan_to_num(Y.to_numpy())
    ok = (~Y.isna()).to_numpy().astype(float)
    num = (W @ v.T).T
    den = (W @ ok.T).T
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, np.nan)
    return pd.DataFrame(out, index=Y.index, columns=Y.columns)


def assign_split(week_start, splits, max_h=max(HORIZONS)):
    """Split is decided by the year of the LONGEST-horizon target, so no row's
    targets cross into a later period. Years in no split are 'unused'."""
    yr = (week_start + pd.Timedelta(weeks=max_h)).dt.year
    out = pd.Series("unused", index=week_start.index)
    for name, (a, b) in splits.items():
        out[(yr >= a) & (yr <= b)] = name
    return out


def build_features(df, nbr, splits, value_col="cases"):
    df = df.sort_values(["unit_id", "week_start"])
    weeks = pd.date_range(df.week_start.min(), df.week_start.max(), freq="7D")
    Y = (np.log1p(df.pivot(index="week_start", columns="unit_id", values=value_col))
         .reindex(weeks))
    I = df.pivot(index="week_start", columns="unit_id", values="imputed").reindex(weeks)
    units = list(Y.columns)
    W = _neighbor_matrix(nbr, units)

    feats = {}
    for k in range(N_LAGS):
        feats[f"y_lag{k}"] = Y.shift(k)
    feats["y_roll4"] = Y.rolling(4, min_periods=4).mean()
    feats["y_roll8"] = Y.rolling(8, min_periods=8).mean()
    feats["nbr_lag0"] = _spatial_mean(Y, W)
    feats["nbr_roll4"] = _spatial_mean(feats["y_roll4"], W)
    for h in HORIZONS:
        feats[f"target_h{h}"] = Y.shift(-h)
    feats["imputed_origin"] = I.astype(float)

    long = pd.concat({n: m.stack(future_stack=True) for n, m in feats.items()}, axis=1)
    long.index.names = ["week_start", "unit_id"]
    long = long.reset_index()
    # keep only origin weeks the unit actually has (inside its reporting span)
    has = Y.notna().stack(future_stack=True).rename("has").reset_index()
    has.columns = ["week_start", "unit_id", "has"]
    long = long.merge(has, on=["week_start", "unit_id"])
    long = long[long.has].drop(columns="has")
    woy = long.week_start.dt.isocalendar().week.astype(float)
    long["woy_sin"] = np.sin(2 * np.pi * woy / 52.18)
    long["woy_cos"] = np.cos(2 * np.pi * woy / 52.18)
    long["split"] = assign_split(long.week_start, splits)
    return long
