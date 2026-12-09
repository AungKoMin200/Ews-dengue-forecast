"""Usage: python -m src.prep.sri_lanka   (reads config/sri_lanka.yaml)"""
import json, pathlib, yaml
import pandas as pd
from .common import to_week_start, regularise, quality_report

def norm(s):
    return s.replace(" District", "").replace(" ", "").lower()

def main(cfg_path="config/sri_lanka.yaml"):
    cfg = yaml.safe_load(open(cfg_path))
    prep = cfg["prep"]
    raw = pd.read_csv(cfg["sources"]["cases"]["file"])
    # P1: keep needed columns; mixed date formats (m/d/Y and ISO) -> format='mixed'
    raw["source_start"] = pd.to_datetime(raw["start.date"], format="mixed")
    raw["week_start"] = to_week_start(raw["source_start"])
    raw["unit_name"] = raw["district"].replace(prep["name_map"])
    # merge health divisions that have no polygon into their parent district
    raw["unit_name"] = raw["unit_name"].replace(prep["merge_into"])
    dup = raw.duplicated(["unit_name", "week_start", "district"]).sum()
    agg = (raw.groupby(["unit_name", "week_start"], as_index=False)
              .agg(cases=("cases", "sum")))
    # link to boundary polygons
    gj = json.load(open(cfg["sources"]["boundaries"]["file"]))
    ids = {norm(f["properties"]["shapeName"]): f["properties"]["shapeID"] for f in gj["features"]}
    missing = sorted(set(agg.unit_name) - {k for k in ids} - {n for n in ids})
    agg["unit_key"] = agg.unit_name.map(norm)
    unmatched = sorted(set(agg.unit_key) - set(ids))
    assert not unmatched, f"units without polygon: {unmatched}"
    agg["unit_id"] = "LKA-" + agg.unit_key
    agg["boundary_id"] = agg.unit_key.map(ids)
    agg["case_definition"] = cfg["case_definition"]
    agg["source"] = cfg["sources"]["cases"]["name"]
    agg = agg.drop(columns="unit_key")
    df = regularise(agg, ("unit_id",))
    pathlib.Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_parquet("data/processed/weekly_cases_sri_lanka.parquet", index=False)
    q = quality_report(df)
    q.to_csv("data/processed/quality_sri_lanka.csv", index=False)
    print(f"units={df.unit_id.nunique()} rows={len(df)} "
          f"weeks {df.week_start.min().date()}..{df.week_start.max().date()} "
          f"imputed={df.imputed.sum()} excluded_units={q.exclude_from_eval.sum()}")
    return df, q

if __name__ == "__main__":
    main()
