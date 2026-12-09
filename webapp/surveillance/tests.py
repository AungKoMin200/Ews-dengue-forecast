from datetime import date

from django.contrib.gis.geos import MultiPolygon, Polygon
from django.db import IntegrityError, transaction
from django.test import TestCase

from .models import AdminUnit, AlertEvent, ModelRun, WeeklyCases


def square(x0, y0, size=1.0):
    return MultiPolygon(Polygon(((x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size), (x0, y0))), srid=4326)


class SpatialTables(TestCase):
    def setUp(self):
        self.a = AdminUnit.objects.create(country="test", code="A", name="A", geom=square(0, 0))
        self.b = AdminUnit.objects.create(country="test", code="B", name="B", geom=square(1, 0))
        self.c = AdminUnit.objects.create(country="test", code="C", name="C", geom=square(5, 5))

    def test_postgis_touches_finds_only_the_adjacent_unit(self):
        codes = set(AdminUnit.objects.filter(geom__touches=self.a.geom).values_list("code", flat=True))
        assert codes == {"B"}

    def test_point_in_polygon_query(self):
        from django.contrib.gis.geos import Point
        hit = AdminUnit.objects.filter(geom__contains=Point(5.5, 5.5, srid=4326))
        assert [u.code for u in hit] == ["C"]

    def test_one_case_row_per_unit_week_and_disease(self):
        WeeklyCases.objects.create(unit=self.a, week_start=date(2024, 1, 1), cases=3)
        with self.assertRaises(IntegrityError), transaction.atomic():
            WeeklyCases.objects.create(unit=self.a, week_start=date(2024, 1, 1), cases=9)

    def test_alert_event_stores_evidence_and_cascades_with_run(self):
        run = ModelRun.objects.create(name="t", country="test", period_tag="validate")
        AlertEvent.objects.create(run=run, unit=self.a, week_start=date(2024, 1, 1), level="Alert", group="sparse",
                                  cases=7, evidence={"ears": {"C1": 3.2}})
        assert AlertEvent.objects.get().evidence["ears"]["C1"] == 3.2
        run.delete()
        assert AlertEvent.objects.count() == 0
