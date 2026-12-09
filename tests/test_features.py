import numpy as np
import pandas as pd
from src.features.build import build_features, assign_split

SPLITS = {"train": [2020, 2020], "validate": [2021, 2021]}


def _panel(n_weeks=120, seed=0):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2019-01-07", periods=n_weeks, freq="7D")
    rows = []
    for u in ("A", "B", "C"):
        for w in weeks:
            rows.append((u, f"{u}", w, float(rng.poisson(20)), False))
    df = pd.DataFrame(rows, columns=["unit_id", "unit_name", "week_start", "cases", "imputed"])
    nbr = pd.DataFrame({"unit_id": ["A", "B", "B", "C"], "neighbour_id": ["B", "A", "C", "B"],
                        "weight": [1, .5, .5, 1], "kind": "queen"})
    return df, nbr


def test_features_at_origin_do_not_depend_on_future():
    df, nbr = _panel()
    base = build_features(df, nbr, SPLITS)
    t = pd.Timestamp("2020-06-01")
    changed = df.copy()
    changed.loc[changed.week_start > t, "cases"] += 500     # alter only the future
    alt = build_features(changed, nbr, SPLITS)
    feat_cols = [c for c in base.columns if c.startswith(("y_", "nbr_", "woy_"))]
    a = base[base.week_start == t].sort_values("unit_id")[feat_cols].to_numpy()
    b = alt[alt.week_start == t].sort_values("unit_id")[feat_cols].to_numpy()
    assert np.allclose(a, b, equal_nan=True)


def test_lags_and_targets_line_up():
    df, nbr = _panel()
    f = build_features(df, nbr, SPLITS)
    y = np.log1p(df[df.unit_id == "A"].set_index("week_start").cases)
    row = f[(f.unit_id == "A") & (f.week_start == y.index[30])].iloc[0]
    assert np.isclose(row.y_lag0, y.iloc[30]) and np.isclose(row.y_lag3, y.iloc[27])
    assert np.isclose(row.target_h1, y.iloc[31]) and np.isclose(row.target_h4, y.iloc[34])
    assert np.isclose(row.y_roll4, y.iloc[27:31].mean())


def test_spatial_lag_is_weighted_neighbour_mean():
    df, nbr = _panel()
    f = build_features(df, nbr, SPLITS)
    t = pd.Timestamp("2019-06-03")
    v = {u: np.log1p(df[(df.unit_id == u) & (df.week_start == t)].cases.iloc[0]) for u in "ABC"}
    got = f[(f.unit_id == "B") & (f.week_start == t)].nbr_lag0.iloc[0]
    assert np.isclose(got, 0.5 * v["A"] + 0.5 * v["C"])


def test_split_is_set_by_longest_horizon_target():
    w = pd.Series(pd.to_datetime(["2020-12-07", "2020-12-14", "2021-12-13"]))
    s = assign_split(w, SPLITS)
    # 2020-12-07 + 4 weeks = 2021-01-04 -> validate, so no train row has targets in 2021
    assert s.tolist() == ["validate", "validate", "unused"]
