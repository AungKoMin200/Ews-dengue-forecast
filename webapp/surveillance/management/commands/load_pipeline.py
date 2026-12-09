"""Load the pipeline outputs for one country into PostgreSQL/PostGIS.

  python manage.py load_pipeline sri_lanka
  python manage.py load_pipeline brazil
Options: --tag validate   which pipeline run to load (validate now; final later)
         --skip-cases     keep the weekly case table as it is (faster reload)

Reads from <project>/data/processed and <project>/config. Safe to run again: units are updated, weekly cases
and population are replaced, and the model run with the same name, country and tag is replaced with its
forecasts and alerts."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml
from django.conf import settings
from django.contrib.gis.gdal import DataSource
from django.contrib.gis.geos import MultiPolygon
from django.core.management.base import BaseCommand, CommandError
from django.db import connection, transaction

from surveillance.models import AdminUnit, AlertEvent, Forecast, ModelRun, Population, WeeklyCases

RUN_NAME = "step7-fusion"


def norm(s):
    return s.replace(" District", "").replace(" ", "").lower()


class Command(BaseCommand):
    help = "Load boundaries, weekly cases, population, forecasts and alert events for one country."

    def add_arguments(self, p):
        p.add_argument("country", choices=["brazil", "sri_lanka"])
        p.add_argument("--tag", default="validate")
        p.add_argument("--project-root", default=str(settings.BASE_DIR.parent))
        p.add_argument("--skip-cases", action="store_true")

    # ---- helpers ----
    def need(self, path):
        if not path.exists():
            raise CommandError(f"Missing file: {path}\nRun the earlier pipeline steps first (see the build log).")
        return path

    def read_boundaries(self, cfg, country, unit_ids, root):
        path = self.need(root / cfg["sources"]["boundaries"]["file"])
        layer = DataSource(str(path))[0]
        found = {}
        for feat in layer:
            if country == "brazil":
                code = str(int(float(feat.get("code_muni"))))
                if code not in unit_ids:
                    continue
                name, region = feat.get("name_muni"), feat.get("abbrev_state")
            else:
                name, region = feat.get("shapeName"), ""
                code = "LKA-" + norm(name)
                if code not in unit_ids:
                    continue
            g = feat.geom.geos
            g.srid = 4326                                  # see AdminUnit docstring
            if g.geom_type == "Polygon":
                g = MultiPolygon(g, srid=4326)
            found[code] = (name, region, g)
        return found

    # ---- main ----
    def handle(self, *args, **o):
        country, tag = o["country"], o["tag"]
        root = Path(o["project_root"])
        proc = root / "data" / "processed"
        cfg = yaml.safe_load(open(self.need(root / "config" / f"{country}.yaml")))
        with connection.cursor() as cur:
            cur.execute("SELECT postgis_full_version()")
            self.stdout.write("PostGIS: " + cur.fetchone()[0].split(" GEOS")[0])

        nbr = pd.read_csv(self.need(proc / f"neighbors_{country}.csv"))
        unit_ids = {str(u) for u in nbr.unit_id.unique()}
        cases_path = self.need(proc / f"weekly_cases_{country}.parquet")
        alerts = pd.read_parquet(self.need(proc / f"alert_events_{country}_{tag}.parquet"))
        fc = pd.read_parquet(self.need(proc / f"forecasts_{country}_{tag}.parquet"))
        settings_json = json.load(open(self.need(proc / f"fusion_settings_{country}_{tag}.json")))
        results = pd.read_csv(self.need(proc / f"fusion_results_{country}_{tag}_imp10.csv"))
        data_version = hashlib.sha256(open(cases_path, "rb").read()).hexdigest()[:12]

        with transaction.atomic():
            # 1. units with boundaries
            bounds = self.read_boundaries(cfg, country, unit_ids, root)
            missing = unit_ids - set(bounds)
            if missing:
                raise CommandError(f"{len(missing)} units have no boundary polygon, e.g. {sorted(missing)[:3]}")
            for code, (name, region, geom) in bounds.items():
                AdminUnit.objects.update_or_create(country=country, code=code,
                                                   defaults=dict(name=name, region=region or "", geom=geom))
            units = {u.code: u for u in AdminUnit.objects.filter(country=country)}
            self.stdout.write(f"units: {len(units)}")

            # 2. weekly cases and population
            if not o["skip_cases"]:
                cases = pd.read_parquet(cases_path)
                cases = cases[cases.unit_id.astype(str).isin(unit_ids)]
                WeeklyCases.objects.filter(unit__country=country).delete()
                Population.objects.filter(unit__country=country).delete()
                rows = (WeeklyCases(unit=units[str(r.unit_id)], week_start=r.week_start.date(), cases=float(r.cases),
                                    case_definition=str(r.case_definition), imputed=bool(r.imputed), source=str(r.source))
                        for r in cases.itertuples())
                n = 0
                batch = []
                for obj in rows:
                    batch.append(obj)
                    if len(batch) == 5000:
                        WeeklyCases.objects.bulk_create(batch); n += len(batch); batch = []
                WeeklyCases.objects.bulk_create(batch); n += len(batch)
                self.stdout.write(f"weekly cases: {n}")
                if "population" in cases.columns:
                    pop = cases[~cases.pop_carried].groupby(["unit_id", "year"], as_index=False).population.first()
                    Population.objects.bulk_create([Population(unit=units[str(r.unit_id)], year=int(r.year),
                                                               value=float(r.population), source="AlertaDengue poptcu2010-2022")
                                                    for r in pop.itertuples()], batch_size=5000)
                    self.stdout.write(f"population rows: {len(pop)}")

            # 3. the model run, its forecasts and its alert events
            ModelRun.objects.filter(name=RUN_NAME, country=country, period_tag=tag).delete()
            run = ModelRun.objects.create(name=RUN_NAME, country=country, period_tag=tag, data_version=data_version,
                                          parameters=settings_json, metrics=json.loads(results.to_json(orient="records")))
            Forecast.objects.bulk_create([
                Forecast(run=run, unit=units[str(r.unit_id)], origin_week=r.origin_week.date(),
                         target_week=r.target_week.date(), horizon=int(r.horizon), mean=float(r.mean),
                         lower=None if pd.isna(r.lower) else float(r.lower), upper=None if pd.isna(r.upper) else float(r.upper))
                for r in fc.itertuples()], batch_size=5000)
            events = []
            for r in alerts.itertuples():
                ev = json.loads(r.evidence)
                mo = ev.get("moran") or {}
                events.append(AlertEvent(
                    run=run, unit=units[str(r.unit_id)], week_start=r.week_start.date(), level=r.level, group=r.group,
                    cases=float(r.cases), spatially_confirmed=bool(r.spatially_confirmed),
                    ears_c1=ev["ears"]["C1"], ears_c2=ev["ears"]["C2"], ears_c3=ev["ears"]["C3"], cusum_score=ev.get("cusum"),
                    moran_quadrant=mo.get("quadrant"), moran_p=mo.get("p_sim"), evidence=ev))
            AlertEvent.objects.bulk_create(events, batch_size=5000)
            self.stdout.write(f"model run #{run.pk}: forecasts {len(fc)}, alert events {len(events)}")

        self.spatial_check(country, nbr, units)
        self.stdout.write(self.style.SUCCESS(f"Loaded {country} ({tag})."))

    def spatial_check(self, country, nbr, units):
        """Cross-check PostGIS against the pipeline: do the polygons touch the same units as the Queen weights?"""
        queen = nbr[nbr.kind == "queen"]
        sample = list(queen.unit_id.astype(str).unique())[:3]
        for code in sample:
            u = units[code]
            db = set(AdminUnit.objects.filter(country=country, geom__touches=u.geom).values_list("code", flat=True))
            pipe = {str(x) for x in queen[queen.unit_id.astype(str) == code].neighbour_id}
            self.stdout.write(f"spatial check {u.name}: PostGIS touches={len(db)}, pipeline Queen neighbours={len(pipe)}, "
                              f"{'same set' if db == pipe else 'DIFFERENT'}")
