"""Stage F: weekly Local Moran's I with permutation p-values and a
Benjamini-Hochberg false-discovery correction across units (plan 6.3).

Quadrants (esda codes): 1 High-High, 2 Low-High, 3 Low-Low, 4 High-Low.
A unit is 'hot' in a week if it is High-High or High-Low AND significant after FDR."""
import warnings
import numpy as np
import pandas as pd
from esda.moran import Moran_Local
from libpysal.weights import W


def build_W(nbr, unit_ids):
    """Row-standardised libpysal W in the order of unit_ids, from the long neighbour table."""
    ids = list(unit_ids)
    keep = nbr[nbr.unit_id.isin(ids) & nbr.neighbour_id.isin(ids)]
    nb = {u: [] for u in ids}; wt = {u: [] for u in ids}
    for u, n, w in zip(keep.unit_id, keep.neighbour_id, keep.weight):
        nb[u].append(n); wt[u].append(w)
    for u in ids:                      # a unit left with no neighbour would be an island
        assert nb[u], f"unit {u} has no neighbours"
    w = W(nb, wt, id_order=ids, silence_warnings=True)
    w.transform = "r"
    return w


def bh_reject(p, alpha):
    """Benjamini-Hochberg: boolean array of rejected hypotheses at FDR level alpha."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    thresh = alpha * (np.arange(1, m + 1) / m)
    ok = p[order] <= thresh
    out = np.zeros(m, dtype=bool)
    if ok.any():
        out[order[: np.max(np.flatnonzero(ok)) + 1]] = True
    return out


def weekly_local_moran(V, w, permutations=999, alpha=0.05, seed=0):
    """V: DataFrame (weeks x units), columns in the same order as w.id_order.
    Returns a long DataFrame: week_start, unit_id, value, quadrant, p_sim, fdr_sig, hot."""
    out = []
    for t, row in V.iterrows():
        y = row.to_numpy(dtype=float)
        if np.nanstd(y) == 0 or np.isnan(y).any():
            q = np.zeros(len(y), dtype=int); p = np.ones(len(y)); sig = np.zeros(len(y), dtype=bool)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lm = Moran_Local(y, w, permutations=permutations, seed=seed, keep_simulations=False)
            q, p = lm.q, lm.p_sim
            sig = bh_reject(p, alpha)
        out.append(pd.DataFrame({"week_start": t, "unit_id": V.columns, "value": y, "quadrant": q,
                                 "p_sim": p, "fdr_sig": sig, "hot": sig & np.isin(q, (1, 4))}))
    return pd.concat(out, ignore_index=True)


def confirm(hot):
    """Plan 6.3 rule: a unit is spatially confirmed in week t if it is hot in week t or week t-1.
    hot: DataFrame (weeks x units) of booleans on a regular weekly index."""
    return hot | hot.shift(1, fill_value=False)
