"""Stage G usage:
  python -m src.fusion.run_fusion config/sri_lanka.yaml            # settings tuned + evaluated on VALIDATION
  python -m src.fusion.run_fusion config/sri_lanka.yaml --final    # frozen settings, TEST (and stress)
Options: --max-imputed 0.10 --alpha 0.05 --permutations 999

Ablation (plan 6.4), settings always chosen on validation under <= 1 false alarm per unit-year:
  forecast_only      forecast above the channel for the next 2 weeks (margin tuned)
  ears_only          best single EARS detector and threshold
  ears_plus_cusum    that EARS detector OR a CUSUM alarm (CUSUM k, h tuned jointly)
  full_confirmed     the Alert tier restricted to spatially confirmed units  (= the Confirmed level)
Tiers (what the dashboard would show): watch_or_higher, alert_or_higher, confirmed."""
import argparse, hashlib, json
import numpy as np
import pandas as pd
import yaml
from src.detect.run_detect import prepare, calibrate, choose, period_mask, STANDARD
from src.detect.run_spatial import compute_conf
from src.detect.cusum import cusum_run
from src.detect.groundtruth import MIN_OUTBREAK_CASES
from src.eval.detection import evaluate_flags
from src.features.build import _neighbor_matrix
from src.fusion.fuse import assign_levels, forecast_flags, LEVELS
from src.models import gbm

MARGINS = (1.0, 1.25, 1.5, 2.0, 3.0)
EARS_NAMES = ("C1", "C2", "C3")


def forecast_counts(cfg, f, units, P, years_list):
    """Train the h=1 and h=2 models on the TRAIN split only (settings from Step 4) and return forecast
    counts for origin weeks inside the given years. No information from the scored period is used."""
    c = cfg["country"]
    prm = json.load(open(f"data/processed/forecast_models_{c}_validate.json"))
    X = P["X"]
    out = {}
    for h in (1, 2, 3, 4):                       # alert levels use weeks 1 and 2; the dashboard shows all four
        cols = gbm.feature_cols(h) + [f"target_h{h}"]
        m = gbm.fit(f[f.split == "train"].dropna(subset=cols), h, prm[str(h)]["params"])
        r = f[f.unit_id.isin(units)].dropna(subset=gbm.feature_cols(h))
        r = r[np.any([period_mask(pd.DatetimeIndex(r.week_start), y) for y in years_list], axis=0)]
        r = r.assign(pred=gbm.predict_counts(m, r, h))
        out[h] = r.pivot_table(index="week_start", columns="unit_id", values="pred").reindex(X.index)[units]
    return out


def evidence_table(P, lvl, flags_by, stats, S, conf, long, nbr, ids, hot, fc, upper, settings, period_mask_, data_version):
    """One row per non-Normal unit-week with the numbers that triggered it (auditable alerts, plan R6)."""
    X = P["X"]; units = P["units"]
    Wm = _neighbor_matrix(nbr, ids)
    H = hot.reindex(columns=ids, fill_value=False).astype(float).to_numpy()
    nbr_share = pd.DataFrame(H @ Wm.T.toarray() if Wm.shape[0] < 3000 else H @ Wm.T, index=hot.index, columns=ids)
    mq = long.set_index(["week_start", "unit_id"])[["quadrant", "p_sim", "fdr_sig"]]
    rows = []
    L = lvl[period_mask_]
    for u in units:
        s = L[u]
        for t in s.index[s > 0]:
            g = "sparse" if u in set(P["groups"]["sparse"]) else "high_volume"
            q = mq.loc[(t, u)] if (t, u) in mq.index else None
            ev = dict(
                ears={k: round(float(stats[k].at[t, u]), 3) for k in EARS_NAMES},
                cusum=round(float(S.at[t, u]), 3),
                forecast_h1=round(float(fc[1].at[t, u]), 2) if not np.isnan(fc[1].at[t, u]) else None,
                forecast_h2=round(float(fc[2].at[t, u]), 2) if not np.isnan(fc[2].at[t, u]) else None,
                channel_upper_t1=None if np.isnan(upper.shift(-1).at[t, u]) else round(float(upper.shift(-1).at[t, u]), 2),
                thresholds=settings[g], standard_ears=STANDARD,
                moran=None if q is None else dict(quadrant=int(q.quadrant), p_sim=round(float(q.p_sim), 4), fdr_sig=bool(q.fdr_sig)),
                neighbours_hot_share=round(float(nbr_share.at[t, u]), 3) if t in nbr_share.index else None,
                data_version=data_version)
            rows.append(dict(week_start=t, unit_id=u, group=g, level=LEVELS[int(s[t])], cases=float(X.at[t, u]),
                             spatially_confirmed=bool(conf.at[t, u]), evidence=json.dumps(ev)))
    return pd.DataFrame(rows)


def export_forecasts(c, fc, X, periods, tag):
    """Write the week-1 to week-4 forecasts (mean and a 90% band from the Step 4 validation residual
    quantiles) for every evaluated unit and origin week, for the database and dashboard."""
    prm = json.load(open(f"data/processed/forecast_models_{c}_validate.json"))
    inp = np.zeros(len(X), dtype=bool)
    for yrs in periods.values():
        inp |= period_mask(X.index, yrs)
    rows = []
    for h in (1, 2, 3, 4):
        lo_q, hi_q = prm[str(h)]["resid_q"]
        m = fc[h][inp].stack().rename("mean").reset_index()
        m.columns = ["origin_week", "unit_id", "mean"]
        m["horizon"] = h
        m["target_week"] = m.origin_week + pd.Timedelta(weeks=h)
        m["lower"] = np.expm1(np.log1p(m["mean"]) + lo_q).clip(lower=0)
        m["upper"] = np.expm1(np.log1p(m["mean"]) + hi_q)
        rows.append(m)
    out = pd.concat(rows, ignore_index=True)
    out.to_parquet(f"data/processed/forecasts_{c}_{tag}.parquet", index=False)
    return len(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--max-imputed", type=float, default=0.10)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--permutations", type=int, default=999)
    ap.add_argument("--gt-quantile", type=float, default=None,
                    help="robustness check: build the GROUND TRUTH channel at this percentile (default 0.90); the forecast rule keeps the 0.90 channel")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); c = cfg["country"]
    P = prepare(cfg, a.max_imputed, a.final, a.gt_quantile)
    S_, X, outb, evaluable, groups, stats, Z, units = (P[k] for k in ("S", "X", "outb", "evaluable", "groups", "stats", "Z", "units"))
    from src.detect.groundtruth import endemic_channel
    upper = endemic_channel(X)
    periods = {"validate": S_["validate"]}
    if a.final:
        periods.update({k: S_[k] for k in ("test", "stress") if k in S_})
    conf, hot, long, nbr, ids = compute_conf(cfg, P, periods, a.alpha, a.permutations)
    from src.models.run_forecast import load
    f = load(cfg)
    fc = forecast_counts(cfg, f, units, P, list(periods.values()))
    mv = period_mask(X.index, S_["validate"])
    cal_t = calibrate(P, mv)

    # ---- choose every setting on VALIDATION, per group ----
    settings = {}
    for g, us in groups.items():
        if not us: continue
        rows = [(n, cal_t[(n, g)][1]) for n in EARS_NAMES]
        best = choose(rows); ename = best[0]; ethr = cal_t[(ename, g)][0]
        ears_flags = stats[ename].gt(ethr)
        union_rows = []
        for k, h in [(0.25, 2), (0.25, 3), (0.25, 4), (0.25, 5), (0.5, 2), (0.5, 3), (0.5, 4), (1.0, 2), (1.0, 3), (1.0, 4)]:
            fl = ears_flags | cusum_run(Z, k, h)[0]
            union_rows.append(((k, h), evaluate_flags(fl[mv], outb[mv], evaluable[mv], us)))
        kh = choose(union_rows)[0]
        mrg_rows = [(m_, evaluate_flags(forecast_flags(fc[1], fc[2], upper, m_)[mv], outb[mv], evaluable[mv], us)) for m_ in MARGINS]
        margin = choose(mrg_rows)[0]
        settings[g] = dict(ears=ename, ears_threshold=float(ethr), cusum_k=kh[0], cusum_h=kh[1], forecast_margin=margin)
    print(c, "settings chosen on validation:", json.dumps(settings))

    # ---- evaluate on each period ----
    out, events = [], []
    data_version = hashlib.sha256(open(f"data/processed/weekly_cases_{c}.parquet", "rb").read()).hexdigest()[:12]
    for per, yrs in periods.items():
        m = period_mask(X.index, yrs)
        lvl_all = pd.DataFrame(0, index=X.index, columns=units)
        alert_all = pd.DataFrame(False, index=X.index, columns=units)
        S_all = pd.DataFrame(np.nan, index=X.index, columns=units)       # CUSUM score with each group's own (k, h)
        for g, us in groups.items():
            if not us: continue
            st = settings[g]
            ears_f = stats[st["ears"]].gt(st["ears_threshold"])
            cu_f, cu_s = cusum_run(Z, st["cusum_k"], st["cusum_h"])
            alert = (ears_f | cu_f)[us]
            fcast_lit = forecast_flags(fc[1], fc[2], upper, 1.0)[us]
            ears_std = pd.concat([stats[n].gt(STANDARD[n])[us] for n in EARS_NAMES]).groupby(level=0).any()
            watch = (fcast_lit | ears_std.reindex(alert.index, fill_value=False) | alert)
            lvl = assign_levels(watch, alert, conf[us])
            lvl_all[us] = lvl
            alert_all[us] = alert
            ev = lambda fl: evaluate_flags(fl[m], outb[m], evaluable[m], us)
            variants = {
                "forecast_only": (st["forecast_margin"], forecast_flags(fc[1], fc[2], upper, st["forecast_margin"])[us]),
                "ears_only": (f'{st["ears"]}>{st["ears_threshold"]}', ears_f[us]),
                "ears_plus_cusum": (f'k={st["cusum_k"]},h={st["cusum_h"]}', alert),
                "full_confirmed": ("alert & spatial", alert & conf[us]),
                "tier_watch_or_higher": ("", lvl > 0),
                "tier_alert_or_higher": ("", lvl >= 2),
                "tier_confirmed": ("", lvl == 3),
            }
            base = None
            for name, (par, fl) in variants.items():
                r = ev(fl)
                if name == "ears_plus_cusum": base = r
                row = dict(period=per, group=g, variant=name, param=par, **r)
                if name == "full_confirmed" and base:
                    row["fa_reduction_pct"] = ((base["false_alarms_per_unit_year"] - r["false_alarms_per_unit_year"])
                                               / base["false_alarms_per_unit_year"] * 100) if base["false_alarms_per_unit_year"] > 0 else np.nan
                    row["sens_cost_pp"] = (base["sensitivity"] - r["sensitivity"]) * 100
                    row["lead_change_weeks"] = r["median_lead_weeks"] - base["median_lead_weeks"]
                out.append(row)
            S_all[us] = cu_s[us]
        evd = evidence_table(P, lvl_all, None, stats, S_all, conf, long, nbr, ids, hot, fc, upper, settings, m, data_version)
        evd.insert(0, "period", per)
        events.append(evd)
    res = pd.DataFrame(out)
    tag = ("final" if a.final else "validate") + (f"_gt{int(a.gt_quantile*100)}" if a.gt_quantile else "")
    res.to_csv(f"data/processed/fusion_results_{c}_{tag}_imp{int(a.max_imputed*100)}.csv", index=False)
    pd.concat(events).to_parquet(f"data/processed/alert_events_{c}_{tag}.parquet", index=False)
    json.dump(settings, open(f"data/processed/fusion_settings_{c}_{tag}.json", "w"), indent=1)
    n_fc = export_forecasts(c, fc, X, periods, tag)
    print(f"forecast rows exported: {n_fc}")
    pd.set_option("display.width", 230)
    show = ["period", "group", "variant", "param", "n_episodes", "sensitivity", "false_alarms_per_unit_year",
            "median_lead_weeks", "fa_reduction_pct", "sens_cost_pp"]
    print(res[show].round(2).to_string(index=False))
    n_ev = pd.concat(events)
    print("\nALERT EVENTS (non-Normal unit-weeks):", n_ev.groupby(["period", "level"]).size().to_dict())
    print("\nTARGETS (fixed in advance): sens >= 0.80, FA <= 1.0, lead >= 1 wk; spatial tier: FA cut >= 25% at cost <= 10 pp")
    for _, r in res[res.variant == "ears_plus_cusum"].iterrows():
        ok = r.sensitivity >= .8 and r.false_alarms_per_unit_year <= 1 and r.median_lead_weeks >= 1
        print(f"  {r.period:8s} {r.group:12s} ALERT tier       sens={r.sensitivity:.2f} FA={r.false_alarms_per_unit_year:.2f} lead={r.median_lead_weeks:.1f} -> {'MET' if ok else 'not met'}")
    for _, r in res[res.variant == "full_confirmed"].iterrows():
        ok = r.fa_reduction_pct >= 25 and r.sens_cost_pp <= 10
        print(f"  {r.period:8s} {r.group:12s} CONFIRMED vs ALERT FA cut={r.fa_reduction_pct:5.1f}% cost={r.sens_cost_pp:5.1f}pp lead change={r.lead_change_weeks:+.1f} -> {'MET' if ok else 'not met'}")


if __name__ == "__main__":
    main()
