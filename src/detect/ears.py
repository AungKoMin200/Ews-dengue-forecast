"""EARS C1, C2, C3 (CDC) on weekly counts. Inputs are DataFrames (weeks x units).
C1: baseline = previous 7 weeks. C2: same window but skipping the 2 most recent
weeks, so a rising outbreak does not inflate its own baseline.
C3: sum over the last 3 weeks of max(0, C2 - 1).
Sparse units: baseline SD is floored (plan 6.2)."""
import numpy as np
import pandas as pd

SD_FLOOR = 1.0
STANDARD = {"C1": 3.0, "C2": 3.0, "C3": 2.0}      # CDC default thresholds


def _z(X, skip):
    base = X.shift(skip)
    mu = base.rolling(7, min_periods=7).mean()
    sd = base.rolling(7, min_periods=7).std().clip(lower=SD_FLOOR)
    return (X - mu) / sd


def ears_stats(X):
    c1 = _z(X, 1)
    c2 = _z(X, 3)
    c3 = c2.sub(1).clip(lower=0).rolling(3, min_periods=3).sum()
    return {"C1": c1, "C2": c2, "C3": c3}
