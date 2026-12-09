"""Stage F usage:
  python -m src.detect.run_spatial config/sri_lanka.yaml            # VALIDATION only
  python -m src.detect.run_spatial config/sri_lanka.yaml --final    # frozen settings, TEST (and stress)
Options: --max-imputed 0.10  --alpha 0.05  --permutations 999

Rule (plan 6.3): a temporal alarm in unit i is CONFIRMED if unit i is High-High or High-Low,
significant after FDR, in the same week or the previous week.
Three variants per detector and group (settings always chosen on validation):
  temporal_only      Step 5 calibrated thresholds, no spatial layer
  spatial_same_thr   the same thresholds + spatial confirmation (pure effect of the layer)
  spatial_recal      thresholds re-chosen WITH the spatial layer (the full system)
Targets (plan section 7, fixed in advance): the layer cuts false alarms by >= 25% at a sensitivity
cost <= 10 percentage points; the full system reaches sensitivity >= 0.80, <= 1 false alarm per
unit-year, median lead >= 1 week."""
import argparse, yaml
import numpy as np
import pandas as pd
from src.detect.run_detect import prepare, calibrate, period_mask
from src.detect.ears import STANDARD
from src.detect.cusum import cusum_flags
from src.eval.detection import evaluate_flags
from src.spatial.moran import build_W, weekly_local_moran, confirm

DETECTORS = ("C1", "C2", "C3", "CUSUM")


def spatial_value(cfg, ids):
    """Weekly spatial variable per unit (weeks x units).
    Brazil: log1p(cases per 100,000); population is carried forward after 2022 (flagged in Step 2).
    Sri Lanka (no population source yet): log1p(cases / unit's own training-period mean) (plan 7 fallback)."""
    c = cfg["country"]
    cols = ["unit_id", "week_start", "cases"] + (["population"] if c == "brazil" else [])
    f = pd.read_parquet(f"data/processed/weekly_cases_{c}.parquet", columns=cols)
    f = f[f.unit_id.isin(ids)]
    if c == "brazil":
        f["v"] = np.log1p(f.cases / f.population * 1e5)
    else:
        a, b = cfg["splits"]["train"]
        tr = f[(f.week_start.dt.year >= a) & (f.week_start.dt.year <= b)]
        f["v"] = np.log1p(f.cases / f.unit_id.map(tr.groupby("unit_id").cases.mean()).clip(lower=1e-9))
    return f.pivot(index="week_start", columns="unit_id", values="v")[ids]


def compute_conf(cfg, P, periods, alpha, permutations):
    """Weekly Local Moran's I over the whole spatial network for every period (plus the week before each),
    then the confirmation matrix for the evaluated units. Returns conf, hot, long, nbr, ids."""
    c = cfg["country"]; X = P["X"]
    nbr = pd.read_csv(f"data/processed/neighbors_{c}.csv")
    ids = sorted(nbr.unit_id.unique())
    w = build_W(nbr, ids)
    V = spatial_value(cfg, ids)
    # weeks to analyse: every week of each period plus the week before its start (for the "previous week" rule)
    keep = np.zeros(len(V), dtype=bool)
    for yrs in periods.values():
        m = period_mask(V.index, yrs)
        keep |= m | np.r_[m[1:], False]
    Vk = V[keep]
    n_nan = int(Vk.isna().sum().sum())
    print(f"{c}: {len(ids)} units in the spatial network, {len(Vk)} weeks to analyse "
          f"(unit-weeks with no report filled with 0: {n_nan})")
    long = weekly_local_moran(Vk.fillna(0.0), w, permutations=permutations, alpha=alpha)
    hot = long.pivot(index="week_start", columns="unit_id", values="hot").reindex(X.index).fillna(False).astype(bool)
    conf = confirm(hot)[P["units"]]
    return conf, hot, long, nbr, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--max-imputed", type=float, default=0.10)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--permutations", type=int, default=999)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); c = cfg["country"]
    P = prepare(cfg, a.max_imputed, a.final)
    S, X, outb, evaluable, groups, stats, Z = (P[k] for k in ("S", "X", "outb", "evaluable", "groups", "stats", "Z"))
    periods = {"validate": S["validate"]}
    if a.final:
        periods.update({k: S[k] for k in ("test", "stress") if k in S})

    conf, hot, long, _, _ = compute_conf(cfg, P, periods, a.alpha, a.permutations)
    tag = "final" if a.final else "validate"
    long.to_parquet(f"data/processed/spatial_{c}_{tag}.parquet", index=False)
    spatial = lambda df: df & conf

    hot_share = long.groupby("week_start").hot.mean()
    print(f"share of units 'hot' per week: median {hot_share.median():.3f}, max {hot_share.max():.3f}")

    mv = period_mask(X.index, S["validate"])
    cal_t = calibrate(P, mv)                    # Step 5 calibration
    cal_s = calibrate(P, mv, spatial)           # recalibrated with the spatial layer
    rows = []
    for per, yrs in periods.items():
        m = period_mask(X.index, yrs)
        for g, us in groups.items():
            if not us: continue
            for d in DETECTORS:
                def flags(par):
                    return cusum_flags(Z, *par) if d == "CUSUM" else stats[d].gt(par)
                pt, ps = cal_t[(d, g)][0], cal_s[(d, g)][0]
                base = evaluate_flags(flags(pt)[m], outb[m], evaluable[m], us)
                for variant, par, filt in (("temporal_only", pt, None), ("spatial_same_thr", pt, spatial),
                                           ("spatial_recal", ps, spatial)):
                    fl = flags(par) if filt is None else filt(flags(par))
                    r = evaluate_flags(fl[m], outb[m], evaluable[m], us)
                    fa_red = (base["false_alarms_per_unit_year"] - r["false_alarms_per_unit_year"]) / base["false_alarms_per_unit_year"] * 100 \
                        if base["false_alarms_per_unit_year"] > 0 else np.nan
                    rows.append(dict(period=per, group=g, detector=d, variant=variant, param=par, **r,
                                     fa_reduction_pct=fa_red, sens_cost_pp=(base["sensitivity"] - r["sensitivity"]) * 100,
                                     detections_retained_pct=(r["sensitivity"] / base["sensitivity"] * 100)
                                     if base["sensitivity"] > 0 else np.nan))
    res = pd.DataFrame(rows)
    res.to_csv(f"data/processed/spatial_results_{c}_{tag}_imp{int(a.max_imputed*100)}.csv", index=False)
    pd.set_option("display.width", 230)
    show = ["period", "group", "detector", "variant", "param", "sensitivity", "false_alarms_per_unit_year",
            "median_lead_weeks", "fa_reduction_pct", "sens_cost_pp", "detections_retained_pct"]
    print(res[show].round(2).to_string(index=False))
    print("\nLAYER TARGET (same thresholds): FA cut >= 25% at sensitivity cost <= 10 pp")
    for _, r in res[res.variant == "spatial_same_thr"].iterrows():
        ok = r.fa_reduction_pct >= 25 and r.sens_cost_pp <= 10
        note = f"  [WARNING: keeps only {r.detections_retained_pct:.0f}% of the detections]" if ok and r.detections_retained_pct < 50 else ""
        print(f"  {r.period:8s} {r.group:12s} {r.detector:6s} FA cut={r.fa_reduction_pct:5.1f}% cost={r.sens_cost_pp:5.1f}pp retained={r.detections_retained_pct:5.1f}% -> {'MET' if ok else 'not met'}{note}")
    print("\nFULL SYSTEM TARGETS (recalibrated with the layer): sens >= 0.80, FA <= 1.0, lead >= 1 week")
    for _, r in res[res.variant == "spatial_recal"].iterrows():
        ok = r.sensitivity >= .8 and r.false_alarms_per_unit_year <= 1 and r.median_lead_weeks >= 1
        print(f"  {r.period:8s} {r.group:12s} {r.detector:6s} sens={r.sensitivity:.2f} FA={r.false_alarms_per_unit_year:.2f} lead={r.median_lead_weeks:.1f} -> {'MET' if ok else 'not met'}")


if __name__ == "__main__":
    main()
