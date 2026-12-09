"""Stage G building blocks (plan 6.4).
Levels: 0 Normal, 1 Watch, 2 Alert, 3 Confirmed.
  Watch     = forecast rule (next 2 weeks above the endemic-channel limit) OR any EARS statistic over its
              standard threshold, and no Alert.
  Alert     = an EARS or CUSUM flag (settings tuned on validation).
  Confirmed = an Alert that is also spatially confirmed (Local Moran's I)."""
import numpy as np
import pandas as pd

LEVELS = {0: "Normal", 1: "Watch", 2: "Alert", 3: "Confirmed"}
FORECAST_FLOOR = 5          # forecast must be at least this many cases (same floor as the outbreak definition)


def assign_levels(watch, alert, conf):
    """All three: boolean DataFrames of the same shape. Returns integer DataFrame of levels 0..3."""
    lvl = pd.DataFrame(0, index=alert.index, columns=alert.columns)
    lvl[watch & ~alert] = 1
    lvl[alert & ~conf] = 2
    lvl[alert & conf] = 3
    return lvl


def forecast_flags(pred1, pred2, upper, margin=1.0, floor=FORECAST_FLOOR):
    """Flag origin week t if the forecasts for t+1 AND t+2 both exceed margin x the endemic-channel upper
    limit of those weeks (and reach the floor). pred*: DataFrames (origin weeks x units) of forecast counts."""
    u1 = upper.shift(-1) * margin
    u2 = upper.shift(-2) * margin
    return ((pred1 > u1) & (pred2 > u2) & (pred1 >= floor) & (pred2 >= floor)).fillna(False)
