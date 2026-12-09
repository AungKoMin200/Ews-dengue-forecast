"""Accuracy, precision, recall, F1 (and more) for the trained forecaster and for the alert tiers.

  python -m src.eval.classification_report config/brazil.yaml            # VALIDATION period
  python -m src.eval.classification_report config/brazil.yaml --final    # TEST period (needs run_fusion --final first)

Unit of analysis: one unit in one week. Positive class = outbreak week (cases above the endemic-channel limit and
at least 5 cases; the ground truth defined before any results). Only evaluated units (10% missing-weeks rule) and
weeks where the channel exists are used.

A) The forecast model as an outbreak classifier, for each horizon h = 1..4: predicted outbreak when the forecast
   for week t+h is above the channel limit of that week (and at least 5 cases). The model is retrained here on the
   train split only, with the settings chosen in Step 4.
B) The alert tiers saved in the database run: Watch or higher, Alert or higher, Confirmed. Alarms are compared with
   the outbreak status of the SAME week, so an alarm raised before an outbreak starts counts as a false positive
   here; the episode-level results (sensitivity, lead time) in the build log treat early alarms as hits.
Also written: regression errors (MAE, RMSE, R2) of the forecasts."""
import argparse, json
import numpy as np
import pandas as pd
import yaml
from src.detect.groundtruth import MIN_OUTBREAK_CASES, endemic_channel, outbreak_weeks
from src.detect.run_detect import SPARSE_MEAN, period_mask
from src.models import gbm
from src.models.run_forecast import load

HZ = (1, 2, 3, 4)


def confusion(pred, actual, valid):
    p, a, v = pred.to_numpy(), actual.to_numpy(), valid.to_numpy()
    p, a = p[v].astype(bool), a[v].astype(bool)
    tp, fp, fn, tn = int((p & a).sum()), int((p & ~a).sum()), int((~p & a).sum()), int((~p & ~a).sum())
    n = tp + fp + fn + tn
    div = lambda x, y: x / y if y else np.nan
    prec, rec, spec = div(tp, tp + fp), div(tp, tp + fn), div(tn, tn + fp)
    f1 = div(2 * prec * rec, prec + rec) if not (np.isnan(prec) or np.isnan(rec)) else np.nan
    return dict(unit_weeks=n, outbreak_share=div(tp + fn, n), TP=tp, FP=fp, FN=fn, TN=tn, accuracy=div(tp + tn, n),
                precision=prec, recall=rec, specificity=spec, f1=f1,
                balanced_accuracy=(rec + spec) / 2 if not (np.isnan(rec) or np.isnan(spec)) else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("--final", action="store_true")
    ap.add_argument("--max-imputed", type=float, default=0.10)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); c = cfg["country"]; S = cfg["splits"]
    tag = "final" if a.final else "validate"
    years = [S["test"]] + ([S["stress"]] if "stress" in S and a.final else []) if a.final else [S["validate"]]
    f = load(cfg)
    units = sorted(f.loc[f.unit_imputed_share <= a.max_imputed, "unit_id"].unique())
    w = pd.read_parquet(f"data/processed/weekly_cases_{c}.parquet", columns=["unit_id", "week_start", "cases"])
    X = w[w.unit_id.isin(units)].pivot(index="week_start", columns="unit_id", values="cases")
    X = X.reindex(pd.date_range(X.index.min(), X.index.max(), freq="7D"))[units]
    upper = endemic_channel(X)
    outb, evaluable = outbreak_weeks(X, upper)
    in_period = np.zeros(len(X), dtype=bool)
    for y in years:
        in_period |= period_mask(X.index, y)
    valid = evaluable & pd.DataFrame(np.repeat(in_period[:, None], len(units), axis=1), index=X.index, columns=units)
    tr = X[period_mask(X.index, S["train"])]
    sparse = set(tr.columns[tr.mean() < SPARSE_MEAN])
    groups = {"all": units, "high_volume": [u for u in units if u not in sparse], "sparse": [u for u in units if u in sparse]}
    prm = json.load(open(f"data/processed/forecast_models_{c}_validate.json"))

    rows, reg = [], []
    # ---- A) the forecast model as an outbreak classifier ----
    for h in HZ:
        cols = gbm.feature_cols(h)
        model = gbm.fit(f[f.split == "train"].dropna(subset=cols + [f"target_h{h}"]), h, prm[str(h)]["params"])
        r = f[f.unit_id.isin(units)].dropna(subset=cols)
        r = r.assign(pred=gbm.predict_counts(model, r, h))
        P = r.pivot_table(index="week_start", columns="unit_id", values="pred").reindex(X.index)[units].shift(h)   # value at t+h made at t
        flag = (P > upper) & (P >= MIN_OUTBREAK_CASES)
        for g, us in groups.items():
            rows.append(dict(system=f"forecast model, {h}-week ahead", group=g, **confusion(flag[us], outb[us], valid[us].fillna(False) & P[us].notna())))
        okn = (valid & P.notna() & X.notna()).to_numpy()                 # numpy mask: pandas ignores 2-D masks
        e = (P - X).to_numpy()[okn]
        act = X.to_numpy()[okn]
        ep = (X.shift(h) - X).to_numpy()[okn]
        ep = ep[~np.isnan(ep)]
        reg.append(dict(horizon=h, unit_weeks=len(e), MAE=np.abs(e).mean(), RMSE=np.sqrt((e ** 2).mean()),
                        R2=1 - (e ** 2).sum() / ((act - act.mean()) ** 2).sum(),
                        persistence_MAE=np.abs(ep).mean(), persistence_RMSE=np.sqrt((ep ** 2).mean())))
    # ---- B) alert tiers from the database run ----
    ev_path = f"data/processed/alert_events_{c}_{tag}.parquet"
    try:
        ev = pd.read_parquet(ev_path)
        if a.final:
            ev = ev[ev.period.isin(["test", "stress"])]
    except FileNotFoundError:
        ev = None
        print(f"[skipped] alert tiers: {ev_path} not found (run src.fusion.run_fusion {'--final ' if a.final else ''}first)")
    if ev is not None:
        def grid(levels):
            g = ev[ev.level.isin(levels)].assign(v=True).pivot_table(index="week_start", columns="unit_id", values="v", aggfunc="max")
            return g.reindex(index=X.index, columns=units).fillna(False).astype(bool)
        tiers = {"alert tier: Watch or higher": grid(["Watch", "Alert", "Confirmed"]),
                 "alert tier: Alert or higher": grid(["Alert", "Confirmed"]), "alert tier: Confirmed": grid(["Confirmed"])}
        tiers["baseline: always predict Normal"] = pd.DataFrame(False, index=X.index, columns=units)
        for name, flag in tiers.items():
            for g, us in groups.items():
                rows.append(dict(system=name, group=g, **confusion(flag[us], outb[us], valid[us])))
    res = pd.DataFrame(rows)
    res.to_csv(f"data/processed/paper_metrics_{c}_{tag}_imp{int(a.max_imputed*100)}.csv", index=False)
    pd.DataFrame(reg).to_csv(f"data/processed/paper_forecast_errors_{c}_{tag}_imp{int(a.max_imputed*100)}.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    show = ["system", "group", "unit_weeks", "outbreak_share", "TP", "FP", "FN", "TN", "accuracy", "precision", "recall", "f1"]
    print(f"\n{c} ({tag}; {len(units)} evaluated units; years {years})")
    print(res[res.group == "all"][show].round(3).to_string(index=False))
    print("\nBy unit group (high-volume vs low-count):")
    print(res[res.group != "all"][["system", "group", "accuracy", "precision", "recall", "f1"]].round(3).to_string(index=False))
    print("\nForecast errors in cases per unit-week (all evaluated units):")
    print(pd.DataFrame(reg).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
