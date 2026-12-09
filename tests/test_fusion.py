import numpy as np
import pandas as pd
from src.fusion.fuse import assign_levels, forecast_flags, LEVELS


def _df(rows):
    return pd.DataFrame(rows, index=pd.date_range("2024-01-01", periods=len(rows[0]) if False else 4, freq="7D")) \
        if False else pd.DataFrame(rows)


def test_levels_follow_the_hierarchy():
    idx = pd.date_range("2024-01-01", periods=4, freq="7D")
    watch = pd.DataFrame({"u": [False, True, True, True]}, index=idx)
    alert = pd.DataFrame({"u": [False, False, True, True]}, index=idx)
    conf = pd.DataFrame({"u": [False, False, False, True]}, index=idx)
    lvl = assign_levels(watch, alert, conf)["u"].tolist()
    assert lvl == [0, 1, 2, 3]
    assert [LEVELS[v] for v in lvl] == ["Normal", "Watch", "Alert", "Confirmed"]


def test_confirmed_requires_an_alert_even_if_the_unit_is_hot():
    idx = pd.date_range("2024-01-01", periods=2, freq="7D")
    f = pd.DataFrame({"u": [False, False]}, index=idx)
    t = pd.DataFrame({"u": [True, True]}, index=idx)
    assert assign_levels(f, f, t)["u"].tolist() == [0, 0]


def test_forecast_rule_needs_both_weeks_above_the_limit_and_the_floor():
    idx = pd.date_range("2024-01-01", periods=5, freq="7D")
    upper = pd.DataFrame({"u": [10.0] * 5}, index=idx)
    p1 = pd.DataFrame({"u": [20.0, 20.0, 20.0, 3.0, 20.0]}, index=idx)     # forecast for t+1
    p2 = pd.DataFrame({"u": [20.0, 5.0, 20.0, 20.0, 20.0]}, index=idx)     # forecast for t+2
    fl = forecast_flags(p1, p2, upper, margin=1.0)["u"].tolist()
    # t=0: both above limit; t=1: t+2 forecast too low; t=2: needs upper at t+1, t+2 (exist); t=3: below floor; t=4: no limit for t+1/t+2
    assert fl == [True, False, True, False, False]


def test_margin_raises_the_bar():
    idx = pd.date_range("2024-01-01", periods=3, freq="7D")
    upper = pd.DataFrame({"u": [10.0] * 3}, index=idx)
    p = pd.DataFrame({"u": [15.0] * 3}, index=idx)
    assert forecast_flags(p, p, upper, margin=1.0)["u"].iloc[0]
    assert not forecast_flags(p, p, upper, margin=2.0)["u"].iloc[0]
