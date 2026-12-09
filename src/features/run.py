"""Usage: python -m src.features.run config/brazil.yaml  (or sri_lanka.yaml)"""
import sys, json, pathlib, yaml
import geopandas as gpd
import pandas as pd
from src.spatial.weights import build_neighbors
from .build import build_features

PROJ = {"brazil": "EPSG:5880", "sri_lanka": "EPSG:32644"}


def _norm(s):
    return s.replace(" District", "").replace(" ", "").lower()


def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    c = cfg["country"]
    df = pd.read_parquet(f"data/processed/weekly_cases_{c}.parquet")
    g = gpd.read_file(cfg["sources"]["boundaries"]["file"])
    if c == "brazil":
        sub = cfg["spatial_subset"]
        df = df[df.state.isin(sub["states"])]
        g = g[g.abbrev_state.isin(sub["abbrev"])].copy()
        g["unit_id"] = g.code_muni.astype("int64")
        g = g.set_crs("EPSG:4674", allow_override=True)
    else:
        g["unit_id"] = "LKA-" + g.shapeName.map(_norm)
        g = g.set_crs("EPSG:4326", allow_override=True)
    g = g[g.unit_id.isin(df.unit_id.unique())]
    missing = set(df.unit_id.unique()) - set(g.unit_id)
    assert not missing, f"{len(missing)} units have no polygon: {sorted(missing)[:5]}"
    nbr = build_neighbors(g, "unit_id", PROJ[c])
    nbr.to_csv(f"data/processed/neighbors_{c}.csv", index=False)
    feats = build_features(df, nbr, cfg["splits"])
    q = pd.read_csv(f"data/processed/quality_{c}.csv")[["unit_id", "imputed_share"]]
    feats = feats.merge(q.rename(columns={"imputed_share": "unit_imputed_share"}), on="unit_id", how="left")
    feats.to_parquet(f"data/processed/features_{c}.parquet", index=False)
    knn_units = nbr[nbr.kind == "knn"].unit_id.nunique()
    deg = nbr.groupby("unit_id").size()
    print(f"{c}: units={feats.unit_id.nunique()} rows={len(feats)} "
          f"queen/knn-fallback units={g.shape[0]-knn_units}/{knn_units} "
          f"neighbours per unit min/median/max={deg.min()}/{int(deg.median())}/{deg.max()}")
    print(feats.groupby("split").agg(rows=("unit_id", "size"), units=("unit_id", "nunique")).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
