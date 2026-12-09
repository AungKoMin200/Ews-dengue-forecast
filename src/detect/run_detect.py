"""Usage:
  python -m src.detect.run_detect config/sri_lanka.yaml            # calibrate + evaluate on VALIDATION
  python -m src.detect.run_detect config/sri_lanka.yaml --final    # frozen thresholds, TEST (and stress) period
Options: --max-imputed 0.10
Targets fixed in advance (plan section 7): sensitivity >= 0.80, <= 1 false alarm per unit-year, median lead >= 1 week."""
import argparse, json, itertools, yaml
import numpy as np
import pandas as pd
from src.detect.groundtruth import endemic_channel, outbreak_weeks
from src.detect.ears import ears_stats, STANDARD
from src.detect.cusum import cusum_flags
from src.eval.detection import evaluate_flags
from src.models import gbm
from src.models.run_forecast import load

FA_TARGET = 1.0
SPARSE_MEAN = 5.0                       # mean weekly cases in training years below this = sparse unit
EARS_GRID = {"C1": [2, 2.5, 3, 3.5, 4, 5, 6], "C2": [2, 2.5, 3, 3.5, 4, 5, 6], "C3": [1, 2, 3, 4, 6, 8, 10]}
CUSUM_GRID = [(k, h) for k in (0.25, 0.5, 1.0) for h in (1, 2, 3, 4, 5, 6)]


def period_mask(index, years):
    return (index.year >= years[0]) & (index.year <= years[1])


def choose(rows):
    """Best setting: max sensitivity with FA <= target; else lowest FA. rows = list of (param, metrics)."""
    ok = [r for r in rows if r[1]["false_alarms_per_unit_year"] <= FA_TARGET and not np.isnan(r[1]["sensitivity"])]
    if ok:
        return max(ok, key=lambda r: (r[1]["sensitivity"], -r[1]["false_alarms_per_unit_year"]))
    return min(rows, key=lambda r: r[1]["false_alarms_per_unit_year"])


def prepare(cfg, max_imputed, final, gt_quantile=None):
    """Shared setup for Stage E / F: units, ground truth, groups, EARS stats, CUSUM residuals."""
    c = cfg["country"]; S = cfg["splits"]
    f = load(cfg)
    units = sorted(f.loc[f.unit_imputed_share <= max_imputed, "unit_id"].unique())
    w = pd.read_parquet(f"data/processed/weekly_cases_{c}.parquet", columns=["unit_id", "week_start", "cases"])
    X = w[w.unit_id.isin(units)].pivot(index="week_start", columns="unit_id", values="cases")
    X = X.reindex(pd.date_range(X.index.min(), X.index.max(), freq="7D"))[units]
    upper = endemic_channel(X) if gt_quantile is None else endemic_channel(X, q=gt_quantile)   # ground-truth channel
    outb, evaluable = outbreak_weeks(X, upper)
    # unit groups, fixed from TRAINING years only
    tr = X[period_mask(X.index, S["train"])]
    sparse = set(tr.columns[tr.mean() < SPARSE_MEAN])
    groups = {"high_volume": [u for u in units if u not in sparse], "sparse": [u for u in units if u in sparse]}

    # forecast residuals for CUSUM: h=1 model, params chosen on validation in Step 4, trained on train only
    params = json.load(open(f"data/processed/forecast_models_{c}_validate.json"))["1"]["params"]
    cols = gbm.feature_cols(1) + ["target_h1"]
    tr_rows = f[f.split == "train"].dropna(subset=cols)
    model = gbm.fit(tr_rows, 1, params)
    # forecasts are needed for TARGET weeks inside the evaluation years only; the model was trained on
    # the train split, so none of these forecasts uses information from the period it scores.
    yrs_needed = [S["validate"]] + ([S[k] for k in ("test", "stress") if k in S] if final else [])
    rows = f[f.unit_id.isin(units)].dropna(subset=cols)
    rows = rows.assign(week=rows.week_start + pd.Timedelta(weeks=1))
    rows = rows[np.any([period_mask(pd.DatetimeIndex(rows.week), y) for y in yrs_needed], axis=0)]
    rows = rows.assign(resid=rows.target_h1 - model.predict(rows[gbm.feature_cols(1)]))
    R = rows.pivot_table(index="week", columns="unit_id", values="resid").reindex(X.index)[units]
    va = R[period_mask(R.index, S["validate"])]
    sigma = va.std().clip(lower=0.1).fillna(va.stack().std())
    Z = R / sigma
    return dict(cfg=cfg, country=c, S=S, units=units, X=X, outb=outb, evaluable=evaluable,
                groups=groups, stats=ears_stats(X), Z=Z)


def calibrate(P, mask, flag_filter=None):
    """Per group, per detector: choose the setting on the given (validation) mask.
    flag_filter optionally post-processes flags, e.g. spatial confirmation."""
    ff = flag_filter or (lambda df: df)
    cal = {}
    for g, us in P["groups"].items():
        if not us: continue
        for name in ("C1", "C2", "C3"):
            rws = [(t, evaluate_flags(ff(P["stats"][name].gt(t))[mask], P["outb"][mask], P["evaluable"][mask], us))
                   for t in EARS_GRID[name]]
            cal[(name, g)] = choose(rws)
        rws = [((k, h), evaluate_flags(ff(cusum_flags(P["Z"], k, h))[mask], P["outb"][mask], P["evaluable"][mask], us))
               for k, h in CUSUM_GRID]
        cal[("CUSUM", g)] = choose(rws)
    return cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--max-imputed", type=float, default=0.10)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    P = prepare(cfg, a.max_imputed, a.final)
    c, S, X, outb, evaluable, groups, stats, Z = (P[k] for k in ("country", "S", "X", "outb", "evaluable", "groups", "stats", "Z"))
    print(f"{c}: {len(P['units'])} units evaluated; high-volume={len(groups['high_volume'])} sparse={len(groups['sparse'])}")
    periods = {"validate": S["validate"]}
    if a.final:
        periods = {k: S[k] for k in ("test", "stress") if k in S}
    cal = calibrate(P, period_mask(X.index, S["validate"]))      # calibration on validation, per group (plan O3)

    out = []
    for per, yrs in periods.items():
        m = period_mask(X.index, yrs)
        for g, us in groups.items():
            if not us: continue
            for name in ("C1", "C2", "C3"):
                for label, thr in (("standard", STANDARD[name]), ("calibrated", cal[(name, g)][0])):
                    r = evaluate_flags(stats[name].gt(thr)[m], outb[m], evaluable[m], us)
                    out.append(dict(period=per, group=g, detector=name, setting=label, param=thr, **r))
            k, h = cal[("CUSUM", g)][0]
            r = evaluate_flags(cusum_flags(Z, k, h)[m], outb[m], evaluable[m], us)
            out.append(dict(period=per, group=g, detector="CUSUM", setting="calibrated", param=f"k={k},h={h}", **r))
    res = pd.DataFrame(out)
    tag = "final" if a.final else "validate"
    res.to_csv(f"data/processed/detection_results_{c}_{tag}_imp{int(a.max_imputed*100)}.csv", index=False)
    pd.set_option("display.width", 220)
    print(res.round(3).to_string(index=False))
    print("\nTARGETS: sensitivity >= 0.80, false alarms <= 1.0 per unit-year, median lead >= 1 week")
    for _, r in res[res.setting == "calibrated"].iterrows():
        ok = r.sensitivity >= 0.8 and r.false_alarms_per_unit_year <= 1.0 and r.median_lead_weeks >= 1
        print(f"  {r.period:8s} {r.group:12s} {r.detector:6s} sens={r.sensitivity:.2f} FA={r.false_alarms_per_unit_year:.2f} lead={r.median_lead_weeks:.1f} -> {'MET' if ok else 'not met'}")


if __name__ == "__main__":
    main()
