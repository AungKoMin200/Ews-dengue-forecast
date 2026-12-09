"""Stage B shared helpers (plan P2, P3, P8).

Canonical weekly table columns:
    unit_id, unit_name, week_start, cases, imputed, case_definition, source
"""
import numpy as np
import pandas as pd

IMPUTE_EXCLUDE_SHARE = 0.10   # plan P3: exclude units with >10% imputed weeks


def to_week_start(start_dates):
    """Map any source week to one index: the Monday of the week containing
    the source week's midpoint (start + 3 days).
    Works for Sunday-start (Brazil), Saturday-start and Monday-start
    (Sri Lanka) weeks; the shift is at most a few days and is documented."""
    d = pd.to_datetime(start_dates) + pd.Timedelta(days=3)
    return (d - pd.to_timedelta(d.dt.day_of_week, unit="D")).dt.normalize()


def regularise(df, unit_cols=("unit_id",)):
    """P3: put every unit on a complete weekly grid between its first and last
    reported week. Interior gaps (unit reported before AND after) become 0 and
    are flagged imputed=True. Weeks before first / after last report are NOT
    filled (the unit was not reporting)."""
    unit_cols = list(unit_cols)
    static = [c for c in df.columns if c not in ("week_start", "cases", "imputed")]
    out = []
    for key, g in df.groupby(unit_cols, sort=False):
        g = g.sort_values("week_start")
        grid = pd.date_range(g.week_start.min(), g.week_start.max(), freq="7D")
        r = g.set_index("week_start").reindex(grid)
        r["imputed"] = r["cases"].isna()
        r["cases"] = r["cases"].fillna(0)
        for c in static:
            r[c] = g[c].iloc[0]
        r.index.name = "week_start"
        out.append(r.reset_index())
    res = pd.concat(out, ignore_index=True)
    res["cases"] = res["cases"].astype(float)
    return res


def quality_report(df, unit_cols=("unit_id", "unit_name")):
    """P8: per-unit completeness, zero share, imputed share, outliers, span."""
    unit_cols = list(unit_cols)
    g = df.groupby(unit_cols)
    q = g.agg(first_week=("week_start", "min"), last_week=("week_start", "max"),
              n_weeks=("week_start", "size"), n_imputed=("imputed", "sum"),
              zero_share=("cases", lambda s: float((s == 0).mean())),
              median_cases=("cases", "median"), max_cases=("cases", "max"),
              total_cases=("cases", "sum")).reset_index()
    q["imputed_share"] = q.n_imputed / q.n_weeks
    q["max_over_median"] = np.where(q.median_cases > 0,
                                    q.max_cases / q.median_cases.replace(0, np.nan), np.nan)
    q["exclude_from_eval"] = q.imputed_share > IMPUTE_EXCLUDE_SHARE
    return q
