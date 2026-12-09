import numpy as np
import pandas as pd
from src.detect.groundtruth import endemic_channel, outbreak_weeks, episodes
from src.detect.ears import ears_stats
from src.detect.cusum import cusum_flags
from src.eval.detection import evaluate_flags


def _flat_series(years=5, level=10, spike_year=None):
    idx = pd.date_range("2015-01-05", periods=52 * years, freq="7D")
    x = pd.Series(float(level), index=idx)
    if spike_year:
        x[(x.index.year == spike_year) & (x.index.isocalendar().week.between(20, 24).to_numpy())] = 60.0
    return x.to_frame("u")


def test_channel_uses_only_prior_years():
    X = _flat_series(years=5, spike_year=2019)
    up = endemic_channel(X)
    # the 2019 spike must not raise the 2019 channel itself, only later years
    wk = X.index[(X.index.year == 2019) & (X.index.isocalendar().week.to_numpy() == 22)][0]
    assert up.loc[wk, "u"] <= 10.0 + 1e-9
    ob, _ = outbreak_weeks(X, up)
    assert ob.loc[wk, "u"]


def test_channel_missing_until_two_prior_years():
    X = _flat_series(years=5)
    up = endemic_channel(X)
    assert up[up.index.year <= 2016].isna().all().all()


def test_episodes_need_two_consecutive_weeks():
    f = np.array([0, 1, 0, 1, 1, 1, 0, 1], dtype=bool)
    assert episodes(f) == [(3, 5)]


def test_ears_flags_a_sudden_rise_and_c2_ignores_recent_weeks():
    idx = pd.date_range("2024-01-01", periods=20, freq="7D")
    x = pd.Series([5.0] * 12 + [5, 6, 20, 30, 40, 50, 60, 70], index=idx)[:20].to_frame("u")
    st = ears_stats(x)
    assert st["C1"].iloc[14, 0] > 3
    # C2 skips the 2 most recent weeks, so the 2nd high week still scores high (baseline not inflated)
    assert st["C2"].iloc[15, 0] > st["C1"].iloc[15, 0]


def test_cusum_accumulates_and_resets():
    idx = pd.date_range("2024-01-01", periods=8, freq="7D")
    Z = pd.DataFrame({"u": [0, 1.5, 1.5, 1.5, 0, 0, 0, 0]}, index=idx)
    fl = cusum_flags(Z, k=0.5, h=2.0)["u"].tolist()
    assert fl == [False, False, False, True, False, False, False, False]


def test_evaluation_counts_detection_lead_and_false_alarms():
    idx = pd.date_range("2024-01-01", periods=30, freq="7D")
    outb = pd.DataFrame({"u": [False] * 10 + [True] * 3 + [False] * 17}, index=idx)
    flags = pd.DataFrame({"u": [False] * 30}, index=idx)
    flags.iloc[8, 0] = True            # 2 weeks before the episode starts -> lead 2
    flags.iloc[25, 0] = True           # false alarm, outside the episode window
    ev = pd.DataFrame({"u": True}, index=idx)
    r = evaluate_flags(flags, outb, ev, ["u"])
    assert r["n_episodes"] == 1 and r["sensitivity"] == 1.0
    assert r["median_lead_weeks"] == 2
    assert np.isclose(r["false_alarms_per_unit_year"], 1 / (30 / 52.18))
