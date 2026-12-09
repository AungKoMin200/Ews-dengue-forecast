from django.urls import path

from . import api, views

urlpatterns = [
    path("", views.dashboard, name="dashboard"),
    path("api/runs/", api.runs, name="api-runs"),
    path("api/runs/<int:run_id>/units/", api.run_units, name="api-units"),
    path("api/runs/<int:run_id>/overview/", api.run_overview, name="api-overview"),
    path("api/runs/<int:run_id>/units/<int:unit_id>/series/", api.unit_series, name="api-series"),
    path("api/runs/<int:run_id>/alerts/", api.AlertList.as_view(), name="api-alerts"),
]
