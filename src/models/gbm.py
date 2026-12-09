"""Pooled direct multi-step gradient-boosted forecaster (one model per horizon).
Target: log1p(cases at t+h). Intervals: validation-residual quantiles."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

BASE = [f"y_lag{k}" for k in range(8)] + ["y_roll4", "y_roll8", "nbr_lag0", "nbr_roll4",
                                          "woy_sin", "woy_cos", "unit_level"]
GRID = [dict(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=50),
        dict(max_depth=6, learning_rate=0.05, max_iter=300, min_samples_leaf=100),
        dict(max_depth=None, max_leaf_nodes=15, learning_rate=0.03, max_iter=500, min_samples_leaf=100),
        dict(max_depth=8, learning_rate=0.1, max_iter=150, min_samples_leaf=200)]


def feature_cols(h):
    return BASE + [f"tgt_sin_h{h}", f"tgt_cos_h{h}"]


def add_horizon_features(f):
    for h in (1, 2, 3, 4):
        woy = (f.week_start + pd.Timedelta(weeks=h)).dt.isocalendar().week.astype(float)
        f[f"tgt_sin_h{h}"] = np.sin(2 * np.pi * woy / 52.18)
        f[f"tgt_cos_h{h}"] = np.cos(2 * np.pi * woy / 52.18)
    return f


def fit(train, h, params, seed=0):
    cols = feature_cols(h)
    m = HistGradientBoostingRegressor(random_state=seed, **params)
    m.fit(train[cols], train[f"target_h{h}"])
    return m


def predict_counts(model, df, h):
    return np.clip(np.expm1(model.predict(df[feature_cols(h)])), 0, None)
