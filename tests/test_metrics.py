import pandas as pd
from src.eval.metrics import compare, unit_mae

def _df():
    return pd.DataFrame({"unit_id": ["a"] * 6 + ["b"] * 6,
                         "actual": [10, 12, 9, 11, 10, 13] * 2,
                         "pred_persistence": [8, 12, 11, 9, 10, 11] * 2})

def test_relative_mae_is_one_for_identical_forecasts():
    d = _df(); d["pred_model"] = d.pred_persistence
    assert compare(d, "pred_model")["median_rel_mae"] == 1.0

def test_better_model_has_rel_mae_below_one_and_full_share():
    d = _df(); d["pred_model"] = d.actual + 0.5
    r = compare(d, "pred_model")
    assert r["median_rel_mae"] < 1 and r["share_below_1"] == 1.0

def test_units_with_zero_persistence_error_are_skipped():
    d = _df(); d.loc[d.unit_id == "b", "pred_persistence"] = d.loc[d.unit_id == "b", "actual"]
    d["pred_model"] = d.actual + 1
    assert compare(d, "pred_model")["n_units"] == 1
