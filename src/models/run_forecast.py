"""Usage:
  python -m src.models.run_forecast config/sri_lanka.yaml            # train + validate only
  python -m src.models.run_forecast config/sri_lanka.yaml --final    # touches the TEST period (once)
Options: --max-imputed 0.10   (units above this imputed share are not evaluated)
"""
import argparse, json, yaml
import numpy as np
import pandas as pd
from src.eval.metrics import compare
from src.models import gbm

HZ = (1, 2, 3, 4)
GATE = 0.60      # gate: model beats persistence in >= 60% of evaluated units


def load(cfg):
    c = cfg["country"]
    f = pd.read_parquet(f"data/processed/features_{c}.parquet")
    w = pd.read_parquet(f"data/processed/weekly_cases_{c}.parquet", columns=["unit_id", "week_start", "cases"])
    Y = np.log1p(w.pivot(index="week_start", columns="unit_id", values="cases"))
    Y = Y.reindex(pd.date_range(Y.index.min(), Y.index.max(), freq="7D"))
    for h in HZ:                       # seasonal naive: same week last year, known at origin
        sn = Y.shift(52 - h).stack(future_stack=True).rename(f"sn_h{h}").reset_index()
        sn.columns = ["week_start", "unit_id", f"sn_h{h}"]
        f = f.merge(sn, on=["week_start", "unit_id"], how="left")
    train = f[f.split == "train"]
    f["unit_level"] = f.unit_id.map(train.groupby("unit_id").y_lag0.mean())
    return gbm.add_horizon_features(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--max-imputed", type=float, default=0.10)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); c = cfg["country"]
    f = load(cfg)
    elig = set(f.loc[f.unit_imputed_share <= a.max_imputed, "unit_id"])
    print(f"{c}: evaluating {len(elig)} of {f.unit_id.nunique()} units (imputed share <= {a.max_imputed})")
    eval_splits = ["test", "stress"] if a.final else ["validate"]
    rows, preds, models = [], [], {}
    for h in HZ:
        cols = gbm.feature_cols(h) + [f"target_h{h}"]
        tr = f[(f.split == "train")].dropna(subset=cols)
        va = f[(f.split == "validate") & f.unit_id.isin(elig)].dropna(subset=cols + [f"sn_h{h}"])
        va = va.assign(actual=np.expm1(va[f"target_h{h}"]), pred_persistence=np.expm1(va.y_lag0),
                       pred_seasonal=np.expm1(va[f"sn_h{h}"]))
        best = None
        for params in gbm.GRID:
            m = gbm.fit(tr, h, params)
            v = va.assign(pred_gbm=gbm.predict_counts(m, va, h))
            s = compare(v, "pred_gbm")["median_rel_mae"]
            if best is None or s < best[0]:
                best = (s, params, m, v)
        s, params, m, v = best
        resid = va[f"target_h{h}"] - m.predict(va[gbm.feature_cols(h)])
        q = (float(resid.quantile(.05)), float(resid.quantile(.95)))
        models[h] = dict(params={k: v_ for k, v_ in params.items()}, resid_q=q)
        for name, col in (("seasonal_naive", "pred_seasonal"), ("gbm", "pred_gbm")):
            rows.append(dict(period="validate", horizon=h, model=name, **compare(v, col)))
        if a.final:
            for sp in eval_splits:
                te = f[(f.split == sp) & f.unit_id.isin(elig)].dropna(subset=cols + [f"sn_h{h}"])
                te = te.assign(actual=np.expm1(te[f"target_h{h}"]), pred_persistence=np.expm1(te.y_lag0),
                               pred_seasonal=np.expm1(te[f"sn_h{h}"]), pred_gbm=gbm.predict_counts(m, te, h))
                lp = m.predict(te[gbm.feature_cols(h)])
                lo, hi = np.expm1(lp + q[0]).clip(0), np.expm1(lp + q[1]).clip(0)
                cov = float(((te.actual >= lo) & (te.actual <= hi)).mean())
                for name, col in (("seasonal_naive", "pred_seasonal"), ("gbm", "pred_gbm")):
                    rows.append(dict(period=sp, horizon=h, model=name, interval_cov90=cov if name == "gbm" else np.nan,
                                     **compare(te, col)))
    res = pd.DataFrame(rows)
    tag = "final" if a.final else "validate"
    res.to_csv(f"data/processed/forecast_results_{c}_{tag}_imp{int(a.max_imputed*100)}.csv", index=False)
    json.dump(models, open(f"data/processed/forecast_models_{c}_{tag}.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    g = res[(res.model == "gbm") & (res.period == "validate")]
    print("\nDECISION GATE (validation, share of units beating persistence >= %.0f%%):" % (GATE * 100))
    for _, r in g.iterrows():
        print(f"  h={int(r.horizon)}: share<1 = {r.share_below_1:.2f}, median rel MAE = {r.median_rel_mae:.3f} -> "
              f"{'PASS' if r.share_below_1 >= GATE and r.median_rel_mae < 1 else 'FAIL'}")


if __name__ == "__main__":
    main()
