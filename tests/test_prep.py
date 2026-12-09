import pandas as pd
from src.prep.common import to_week_start, regularise, quality_report

def test_week_index_aligns_sun_sat_mon_starts():
    # Sunday-start (Brazil), Saturday-start and Monday-start (Sri Lanka) weeks
    # covering the same calendar week all map to the same Monday.
    s = pd.Series(["2024-03-03", "2024-03-02", "2024-03-04"])
    assert to_week_start(s).nunique() == 1
    assert to_week_start(s).dt.day_of_week.eq(0).all()

def test_interior_gap_filled_with_zero_and_flagged_but_edges_not():
    df = pd.DataFrame({"unit_id": [1, 1, 1], "unit_name": "a",
                       "week_start": pd.to_datetime(["2024-01-01", "2024-01-15", "2024-01-22"]),
                       "cases": [5.0, 7.0, 9.0], "imputed": False})
    r = regularise(df)
    assert len(r) == 4                       # no extension beyond first/last week
    gap = r[r.week_start == "2024-01-08"].iloc[0]
    assert gap.cases == 0 and gap.imputed
    assert not r[r.week_start != "2024-01-08"].imputed.any()

def test_quality_report_excludes_over_10pct_imputed():
    df = pd.DataFrame({"unit_id": [1] * 10, "unit_name": "a",
                       "week_start": pd.date_range("2024-01-01", periods=10, freq="7D"),
                       "cases": [1.0] * 10, "imputed": [True, True] + [False] * 8})
    q = quality_report(df)
    assert q.imputed_share.iloc[0] == 0.2 and q.exclude_from_eval.iloc[0]
