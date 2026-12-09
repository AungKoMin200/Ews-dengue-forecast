"""Per-unit evaluation against the persistence baseline (plan 6.1, section 7)."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def unit_mae(df, pred_col, actual_col="actual"):
    e = (df[pred_col] - df[actual_col]).abs()
    return e.groupby(df["unit_id"]).mean()


def compare(df, model_col, base_col="pred_persistence"):
    """Relative MAE = model MAE / persistence MAE, per unit (units with zero
    persistence MAE are skipped). Returns medians, share of units < 1 and a
    paired Wilcoxon signed-rank p-value on the per-unit MAEs."""
    m, b = unit_mae(df, model_col), unit_mae(df, base_col)
    ok = b > 0
    rel = (m[ok] / b[ok])
    try:
        p = wilcoxon(m[ok], b[ok]).pvalue if len(rel) > 5 else np.nan
    except ValueError:
        p = np.nan
    return dict(n_units=int(ok.sum()), median_rel_mae=float(rel.median()),
                iqr_low=float(rel.quantile(.25)), iqr_high=float(rel.quantile(.75)),
                share_below_1=float((rel < 1).mean()), wilcoxon_p=float(p))
