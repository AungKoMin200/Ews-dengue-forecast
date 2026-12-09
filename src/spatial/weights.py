"""Plan P6: Queen contiguity, row-standardised; k-nearest-neighbour (k=4)
fallback for units with no contiguous neighbour (islands)."""
import geopandas as gpd
import pandas as pd
from libpysal.weights import Queen, KNN


def build_neighbors(gdf, id_col, proj_crs, k=4):
    """Return a long table: unit_id, neighbour_id, weight, kind ('queen'|'knn').
    Weights are row-standardised (each unit's weights sum to 1)."""
    gdf = gdf[[id_col, "geometry"]].reset_index(drop=True)
    ids = gdf[id_col].tolist()
    q = Queen.from_dataframe(gdf, ids=ids, use_index=False)
    islands = set(q.islands)
    rows = []
    for uid, nbrs in q.neighbors.items():
        if uid in islands:
            continue
        for n in nbrs:
            rows.append((uid, n, 1.0 / len(nbrs), "queen"))
    if islands:
        proj = gdf.to_crs(proj_crs)
        proj["geometry"] = proj.geometry.centroid
        kn = KNN.from_dataframe(proj, k=min(k, len(gdf) - 1), ids=ids)
        for uid in islands:
            nbrs = kn.neighbors[uid]
            for n in nbrs:
                rows.append((uid, n, 1.0 / len(nbrs), "knn"))
    return pd.DataFrame(rows, columns=["unit_id", "neighbour_id", "weight", "kind"])
