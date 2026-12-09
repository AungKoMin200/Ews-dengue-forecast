import numpy as np
import pandas as pd
import pytest
from src.spatial.moran import bh_reject, build_W, weekly_local_moran, confirm


def _grid(n=6):
    """n x n grid of units with Queen neighbours, as the long neighbour table."""
    rows = []
    for i in range(n):
        for j in range(n):
            nb = [(i + di, j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1)
                  if (di or dj) and 0 <= i + di < n and 0 <= j + dj < n]
            rows += [(f"u{i}{j}", f"u{a}{b}", 1 / len(nb), "queen") for a, b in nb]
    return pd.DataFrame(rows, columns=["unit_id", "neighbour_id", "weight", "kind"])


def test_bh_rejects_expected_hypotheses():
    assert bh_reject([0.001, 0.01, 0.03, 0.04, 0.5], 0.05).tolist() == [True, True, True, True, False]
    assert not bh_reject([0.2, 0.4, 0.9], 0.05).any()


def test_weights_are_row_standardised_and_islands_rejected():
    nbr = _grid()
    ids = sorted(nbr.unit_id.unique())
    w = build_W(nbr, ids)
    assert all(np.isclose(sum(v), 1) for v in w.weights.values())
    with pytest.raises(AssertionError):
        build_W(nbr, ids + ["lonely"])


def test_hot_cluster_is_detected_and_noise_is_not():
    nbr = _grid(8)
    ids = sorted(nbr.unit_id.unique())
    w = build_W(nbr, ids)
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.3, len(ids))
    cluster = noise.copy()
    for u in ("u00", "u01", "u10", "u11"):
        cluster[ids.index(u)] += 4.0
    V = pd.DataFrame([cluster, noise], index=pd.to_datetime(["2024-01-01", "2024-01-08"]), columns=ids)
    r = weekly_local_moran(V, w, permutations=999, alpha=0.05)
    hot = r.pivot(index="week_start", columns="unit_id", values="hot")
    assert hot.loc["2024-01-01", ["u00", "u01", "u10", "u11"]].sum() >= 3     # cluster found
    assert hot.loc["2024-01-08"].sum() <= 2                                     # noise: ~no false hot spots


def test_confirmation_uses_same_or_previous_week():
    idx = pd.date_range("2024-01-01", periods=4, freq="7D")
    hot = pd.DataFrame({"a": [False, True, False, False]}, index=idx)
    assert confirm(hot)["a"].tolist() == [False, True, True, False]
