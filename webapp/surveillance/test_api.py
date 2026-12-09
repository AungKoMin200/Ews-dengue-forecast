from datetime import date, timedelta

from django.contrib.auth.models import Group, User
from django.contrib.gis.geos import MultiPolygon, Polygon
from django.test import TestCase

from .models import AdminUnit, AlertEvent, Forecast, ModelRun, WeeklyCases
from .permissions import ROLES


def square(x0, y0, s=1.0):
    return MultiPolygon(Polygon(((x0, y0), (x0 + s, y0), (x0 + s, y0 + s), (x0, y0 + s), (x0, y0))), srid=4326)


class ApiTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        for r in ROLES:
            Group.objects.create(name=r)
        cls.a = AdminUnit.objects.create(country="xx", code="A", name="Alpha", region="R", geom=square(0, 0))
        cls.b = AdminUnit.objects.create(country="xx", code="B", name="Beta", geom=square(1, 0))     # never evaluated
        cls.other = AdminUnit.objects.create(country="yy", code="Z", name="Zed", geom=square(5, 5))
        cls.mrun = ModelRun.objects.create(name="t", country="xx", period_tag="validate")
        cls.w0 = date(2024, 1, 1)
        for i in range(10):                                                    # 10 weeks of cases for both units
            for u in (cls.a, cls.b):
                WeeklyCases.objects.create(unit=u, week_start=cls.w0 + timedelta(weeks=i), cases=i + 1)
        for i in range(6):                                                     # forecasts only for unit A, origins weeks 2..7
            o = cls.w0 + timedelta(weeks=2 + i)
            for h in (1, 2):
                Forecast.objects.create(run=cls.mrun, unit=cls.a, origin_week=o, target_week=o + timedelta(weeks=h),
                                        horizon=h, mean=5 + h, lower=3, upper=9)
        AlertEvent.objects.create(run=cls.mrun, unit=cls.a, week_start=cls.w0 + timedelta(weeks=3), level="Alert", group="sparse",
                                  cases=4, ears_c3=2.5, evidence={"ears": {"C3": 2.5}})
        AlertEvent.objects.create(run=cls.mrun, unit=cls.a, week_start=cls.w0 + timedelta(weeks=4), level="Confirmed", group="sparse",
                                  cases=5, spatially_confirmed=True, evidence={"x": 1})
        cls.viewer = cls._user("viewer1", "viewer")
        cls.officer = cls._user("officer1", "health_officer")
        cls.norole = User.objects.create_user("nobody", password="pw")

    @classmethod
    def _user(cls, name, role):
        u = User.objects.create_user(name, password="pw")
        u.groups.add(Group.objects.get(name=role))
        return u

    def get(self, user, url):
        if user:
            self.client.force_login(user)
        return self.client.get(url)

    # ---- access ----
    def test_anonymous_cannot_use_api_or_dashboard(self):
        assert self.client.get("/api/runs/").status_code == 403
        r = self.client.get("/")
        assert r.status_code == 302 and "/accounts/login/" in r["Location"]

    def test_user_without_role_is_refused(self):
        assert self.get(self.norole, "/api/runs/").status_code == 403
        assert self.get(self.norole, "/").status_code == 403

    def test_viewer_sees_dashboard_and_api(self):
        assert self.get(self.viewer, "/").status_code == 200
        assert self.get(self.viewer, "/api/runs/").status_code == 200

    def test_evidence_only_for_health_officer_and_above(self):
        url = f"/api/runs/{self.mrun.id}/alerts/?week={self.w0 + timedelta(weeks=3)}"
        v = self.get(self.viewer, url).json()["results"][0]
        assert "evidence" not in v
        o = self.get(self.officer, url).json()["results"][0]
        assert o["evidence"]["ears"]["C3"] == 2.5
        assert b"const CAN_EVIDENCE = true" in self.get(self.officer, "/").content
        assert b"const CAN_EVIDENCE = false" in self.get(self.viewer, "/").content

    # ---- data ----
    def test_runs_report_evaluated_units_and_weeks(self):
        r = self.get(self.viewer, "/api/runs/").json()[0]
        assert r["evaluated_units"] == 1 and r["alert_events"] == 2
        assert r["first_week"] == "2024-01-15" and r["last_week"] == "2024-02-19"

    def test_units_geojson_marks_evaluated_units_and_only_this_country(self):
        d = self.get(self.viewer, f"/api/runs/{self.mrun.id}/units/").json()
        by = {f["properties"]["code"]: f["properties"] for f in d["features"]}
        assert set(by) == {"A", "B"} and by["A"]["evaluated"] and not by["B"]["evaluated"]
        assert d["features"][0]["geometry"]["type"] in ("Polygon", "MultiPolygon")      # simplifying may drop the Multi

    def test_overview_has_aligned_weeks_levels_and_cases(self):
        d = self.get(self.viewer, f"/api/runs/{self.mrun.id}/overview/").json()
        assert len(d["weeks"]) == 6 and d["weeks"] == sorted(d["weeks"])
        assert d["levels"]["2024-01-22"][str(self.a.id)] == 2 and d["levels"]["2024-01-29"][str(self.a.id)] == 3
        assert d["cases"][str(self.a.id)] == [3, 4, 5, 6, 7, 8]        # cases of weeks 2..7
        assert str(self.b.id) not in d["cases"]

    def test_series_has_context_weeks_forecasts_and_alerts(self):
        d = self.get(self.viewer, f"/api/runs/{self.mrun.id}/units/{self.a.id}/series/").json()
        assert d["unit"]["evaluated"] and d["unit"]["group"] == "sparse"
        assert len(d["weeks"]) == len(d["cases"]) == len(d["imputed"])
        assert d["weeks"][-1] == "2024-02-19" and d["weeks"][0] < "2024-01-01"
        assert len(d["forecasts"]) == 12 and [a["level"] for a in d["alerts"]] == ["Alert", "Confirmed"]

    def test_series_for_a_unit_of_another_country_is_404(self):
        assert self.get(self.viewer, f"/api/runs/{self.mrun.id}/units/{self.other.id}/series/").status_code == 404

    def test_alerts_without_week_are_listed_in_time_order_and_week_filter_works(self):
        d = self.get(self.viewer, f"/api/runs/{self.mrun.id}/alerts/").json()
        assert d["count"] == 2 and d["results"][0]["level"] == "Alert"
        d = self.get(self.viewer, f"/api/runs/{self.mrun.id}/alerts/?level=Confirmed").json()
        assert d["count"] == 1


class ReferrerPolicyTest(TestCase):
    def test_pages_send_a_referer_to_other_sites_so_openstreetmap_tiles_are_not_blocked(self):
        policy = self.client.get("/accounts/login/")["Referrer-Policy"]
        assert policy == "strict-origin-when-cross-origin"      # OpenStreetMap blocks "same-origin" and "no-referrer"
