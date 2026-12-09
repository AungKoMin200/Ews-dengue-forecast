"""Usage: python -m src.prep.brazil   (reads config/brazil.yaml)"""
import pathlib, zipfile, yaml
import pandas as pd
from .common import to_week_start, regularise, quality_report

def load_population(path, last_year):
    p = pd.read_csv(path)
    yrs = [c for c in p.columns if c.startswith("POP")]
    long = p.melt(id_vars=["CODMUN7"], value_vars=yrs, var_name="y", value_name="population")
    long["year"] = 2000 + long.y.str[3:].astype(int)
    return long.drop(columns="y").rename(columns={"CODMUN7": "unit_id"})

def main(cfg_path="config/brazil.yaml"):
    cfg = yaml.safe_load(open(cfg_path))
    src = cfg["sources"]["cases"]
    z = zipfile.ZipFile(src["file"])
    raw = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
    # P1: Brazil, weekly, municipality level; keep dengue_total and the case-definition label
    b = raw[(raw.adm_0_name.str.upper() == "BRAZIL") & (raw.T_res == "Week")
            & (raw.S_res == "Admin2")].copy()
    df = pd.DataFrame({
        "unit_id": b.IBGE_code.astype("int64"),
        "unit_name": b.adm_2_name, "state": b.adm_1_name,
        "week_start": to_week_start(b.calendar_start_date),
        "cases": b.dengue_total.astype(float),
        "case_definition": b.case_definition_standardised,
        "source": "OpenDengue V1.3"})
    assert not df.duplicated(["unit_id", "week_start"]).any(), "duplicate unit-weeks"
    df["imputed"] = False
    df = regularise(df, ("unit_id",))
    # P4: incidence per 100,000 only while population is observed (to last_year)
    pop = load_population(cfg["sources"]["population"]["file"], cfg["sources"]["population"]["last_year"])
    df["year"] = df.week_start.dt.year
    df = df.merge(pop, on=["unit_id", "year"], how="left")
    df["pop_carried"] = False
    last = cfg["sources"]["population"]["last_year"]
    lastpop = pop[pop.year == last].set_index("unit_id").population
    late = df.year > last
    df.loc[late, "population"] = df.loc[late, "unit_id"].map(lastpop)
    df.loc[late, "pop_carried"] = True       # counts-only period; no incidence
    df["incidence_100k"] = df.cases / df.population * 1e5
    df.loc[df.pop_carried, "incidence_100k"] = float("nan")
    pathlib.Path("data/processed").mkdir(parents=True, exist_ok=True)
    df.to_parquet("data/processed/weekly_cases_brazil.parquet", index=False)
    q = quality_report(df, ("unit_id", "unit_name", "state"))
    q.to_csv("data/processed/quality_brazil.csv", index=False)
    # state x year row coverage (guides complete-state selection, plan 5.1)
    full = df.groupby(["state", "year"]).agg(rows=("cases", "size"), units=("unit_id", "nunique"),
                                              imputed=("imputed", "sum")).reset_index()
    full.to_csv("data/processed/coverage_brazil_state_year.csv", index=False)
    print(f"units={df.unit_id.nunique()} rows={len(df)} imputed_share={df.imputed.mean():.3f} "
          f"excluded_units={q.exclude_from_eval.sum()} no_population={df.population.isna().groupby(df.unit_id).all().sum()}")
    return df, q

if __name__ == "__main__":
    main()
