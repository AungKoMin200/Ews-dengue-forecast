"""Episode-level evaluation of alarm flags (plan 6.2).
- Episode detected if any flag falls in [start - LEAD_WINDOW, end].
- Lead time = start - first flag in that window (weeks; <0 means late).
- False alarm = an alarm run entirely outside every episode window (consecutive
  flag weeks count once). Rate = events per unit-year of evaluable weeks."""
import numpy as np
from src.detect.groundtruth import episodes

LEAD_WINDOW = 4


def evaluate_flags(flags, outbreak, evaluable, units):
    """flags/outbreak/evaluable: DataFrames (weeks x units) already cut to the period."""
    n_ep = n_det = n_fa = 0
    weeks = 0
    leads = []
    for u in units:
        f = flags[u].to_numpy() & evaluable[u].to_numpy()
        ob = outbreak[u].to_numpy()
        eps = episodes(ob)
        covered = np.zeros(len(f), dtype=bool)
        for s, e in eps:
            lo = max(0, s - LEAD_WINDOW)
            covered[lo:e + 1] = True
            n_ep += 1
            hit = np.flatnonzero(f[lo:e + 1])
            if hit.size:
                n_det += 1
                leads.append(s - (lo + hit[0]))
        out = f & ~covered
        n_fa += int(np.sum(out & ~np.r_[False, out[:-1]]))       # count run starts
        weeks += int(evaluable[u].sum())
    yrs = weeks / 52.18
    return dict(n_units=len(units), n_episodes=n_ep,
                sensitivity=(n_det / n_ep) if n_ep else np.nan,
                false_alarms_per_unit_year=(n_fa / yrs) if yrs else np.nan,
                median_lead_weeks=float(np.median(leads)) if leads else np.nan,
                share_early=float(np.mean([l >= 1 for l in leads])) if leads else np.nan)
