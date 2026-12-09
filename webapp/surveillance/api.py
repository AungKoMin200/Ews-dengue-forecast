"""REST API behind the dashboard (all GET, read-only)."""
import json
from datetime import timedelta

from django.db.models import Count, Max, Min
from django.shortcuts import get_object_or_404
from rest_framework import serializers
from rest_framework.decorators import api_view
from rest_framework.generics import ListAPIView
from rest_framework.pagination import PageNumberPagination
from rest_framework.response import Response

from .models import AdminUnit, AlertEvent, ModelRun
from .permissions import can_see_evidence

LEVEL_CODE = {"Watch": 1, "Alert": 2, "Confirmed": 3}
CONTEXT_WEEKS = 52                    # weeks of history shown before the first replay week
_GEO_CACHE = {}


def _round_coords(c, nd=4):
    return round(c, nd) if isinstance(c, float) else [_round_coords(x, nd) for x in c]


def _unit_geometries(country):
    """Simplified polygons (about 200 m tolerance) so the whole country loads quickly in the browser.
    Cached in memory per country; restart the server after reloading boundaries."""
    key = (country, AdminUnit.objects.filter(country=country).count())
    if key not in _GEO_CACHE:
        out = []
        for u in AdminUnit.objects.filter(country=country).order_by("code"):
            g = json.loads(u.geom.simplify(0.002, preserve_topology=True).geojson)
            g["coordinates"] = _round_coords(g["coordinates"])
            out.append((u, g))
        _GEO_CACHE[key] = out
    return _GEO_CACHE[key]


def _run_weeks(run):
    return sorted(set(run.forecasts.values_list("origin_week", flat=True)))


@api_view(["GET"])
def runs(request):
    out = []
    for r in ModelRun.objects.order_by("country", "-created"):
        a = r.forecasts.aggregate(first=Min("origin_week"), last=Max("origin_week"), units=Count("unit", distinct=True))
        out.append(dict(id=r.id, country=r.country, name=r.name, period=r.period_tag, created=r.created,
                        first_week=a["first"], last_week=a["last"], evaluated_units=a["units"],
                        alert_events=r.alerts.count(), data_version=r.data_version))
    return Response(out)


@api_view(["GET"])
def run_units(request, run_id):
    run = get_object_or_404(ModelRun, pk=run_id)
    evaluated = set(run.forecasts.values_list("unit_id", flat=True).distinct())
    group = dict(run.alerts.values_list("unit_id", "group").distinct())
    feats = [dict(type="Feature", geometry=g,
                  properties=dict(id=u.id, code=u.code, name=u.name, region=u.region,
                                  evaluated=u.id in evaluated, group=group.get(u.id)))
             for u, g in _unit_geometries(run.country)]
    return Response(dict(type="FeatureCollection", features=feats))


@api_view(["GET"])
def run_overview(request, run_id):
    """Everything the map needs for replay in one request: the weeks, the non-Normal level of each unit in
    each week (1 Watch, 2 Alert, 3 Confirmed; a missing entry means Normal) and cases per evaluated unit."""
    run = get_object_or_404(ModelRun, pk=run_id)
    weeks = _run_weeks(run)
    idx = {w: i for i, w in enumerate(weeks)}
    levels = {}
    for w, uid, lv in run.alerts.values_list("week_start", "unit_id", "level"):
        levels.setdefault(w.isoformat(), {})[uid] = LEVEL_CODE[lv]
    evaluated = set(run.forecasts.values_list("unit_id", flat=True).distinct())
    cases = {u: [None] * len(weeks) for u in evaluated}
    if weeks:
        from .models import WeeklyCases
        for uid, w, c in WeeklyCases.objects.filter(unit_id__in=evaluated, week_start__in=weeks) \
                .values_list("unit_id", "week_start", "cases"):
            cases[uid][idx[w]] = c
    return Response(dict(run=run.id, country=run.country, weeks=[w.isoformat() for w in weeks],
                         levels=levels, cases=cases))


@api_view(["GET"])
def unit_series(request, run_id, unit_id):
    run = get_object_or_404(ModelRun, pk=run_id)
    unit = get_object_or_404(AdminUnit, pk=unit_id, country=run.country)
    weeks = _run_weeks(run)
    if not weeks:
        return Response(dict(unit=dict(id=unit.id, name=unit.name), weeks=[], cases=[], imputed=[], forecasts=[], alerts=[]))
    start, end = weeks[0] - timedelta(weeks=CONTEXT_WEEKS), weeks[-1]
    rows = {c.week_start: c for c in unit.weekly.filter(week_start__gte=start, week_start__lte=end)}
    grid, d = [], start
    while d <= end:
        grid.append(d)
        d += timedelta(weeks=1)
    forecasts = [dict(origin=f.origin_week.isoformat(), horizon=f.horizon, target=f.target_week.isoformat(),
                      mean=f.mean, lower=f.lower, upper=f.upper) for f in run.forecasts.filter(unit=unit)]
    alerts = [dict(week=a.week_start.isoformat(), level=a.level, cases=a.cases, spatially_confirmed=a.spatially_confirmed)
              for a in run.alerts.filter(unit=unit).order_by("week_start")]
    group = run.alerts.filter(unit=unit).values_list("group", flat=True).first()
    return Response(dict(unit=dict(id=unit.id, code=unit.code, name=unit.name, region=unit.region, group=group,
                                   evaluated=bool(forecasts)),
                         weeks=[w.isoformat() for w in grid],
                         cases=[rows[w].cases if w in rows else None for w in grid],
                         imputed=[bool(rows[w].imputed) if w in rows else None for w in grid],
                         forecasts=forecasts, alerts=alerts))


class AlertSerializer(serializers.ModelSerializer):
    unit_name = serializers.CharField(source="unit.name")
    unit_code = serializers.CharField(source="unit.code")

    class Meta:
        model = AlertEvent
        fields = ["id", "unit", "unit_code", "unit_name", "week_start", "level", "group", "cases",
                  "spatially_confirmed", "ears_c1", "ears_c2", "ears_c3", "cusum_score",
                  "moran_quadrant", "moran_p", "evidence"]

    def to_representation(self, obj):
        data = super().to_representation(obj)
        if not can_see_evidence(self.context["request"].user):
            data.pop("evidence", None)               # viewers see the alert, not its evidence record
        return data


class AlertPagination(PageNumberPagination):
    page_size = 200
    page_size_query_param = "page_size"
    max_page_size = 1000


class AlertList(ListAPIView):
    """Filters: ?week=YYYY-MM-DD  ?level=Watch|Alert|Confirmed  ?unit=<id>. Most severe first."""
    serializer_class = AlertSerializer
    pagination_class = AlertPagination

    def get_queryset(self):
        run = get_object_or_404(ModelRun, pk=self.kwargs["run_id"])
        qs = run.alerts.select_related("unit")
        p = self.request.query_params
        if p.get("week"):
            qs = qs.filter(week_start=p["week"])
        if p.get("level"):
            qs = qs.filter(level=p["level"])
        if p.get("unit"):
            qs = qs.filter(unit_id=p["unit"])
        sev = {"Confirmed": 0, "Alert": 1, "Watch": 2}
        return sorted(qs, key=lambda a: (sev[a.level], -a.cases, a.unit.name)) if p.get("week") else qs.order_by("week_start", "id")
