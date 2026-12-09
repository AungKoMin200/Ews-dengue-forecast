from django.contrib import admin
from django.contrib.gis.admin import GISModelAdmin
from .models import AdminUnit, AlertEvent, Forecast, ModelRun, Population, WeeklyCases


@admin.register(AdminUnit)
class AdminUnitAdmin(GISModelAdmin):
    list_display = ("code", "name", "region", "country")
    list_filter = ("country", "region")
    search_fields = ("name", "code")


@admin.register(WeeklyCases)
class WeeklyCasesAdmin(admin.ModelAdmin):
    list_display = ("unit", "week_start", "cases", "imputed")
    list_filter = ("imputed",)
    raw_id_fields = ("unit",)
    date_hierarchy = "week_start"


@admin.register(ModelRun)
class ModelRunAdmin(admin.ModelAdmin):
    list_display = ("id", "name", "country", "period_tag", "data_version", "created")


@admin.register(Forecast)
class ForecastAdmin(admin.ModelAdmin):
    list_display = ("run", "unit", "target_week", "horizon", "mean", "lower", "upper")
    list_filter = ("horizon", "run")
    raw_id_fields = ("unit",)


@admin.register(AlertEvent)
class AlertEventAdmin(admin.ModelAdmin):
    list_display = ("week_start", "unit", "level", "group", "cases", "spatially_confirmed", "moran_quadrant")
    list_filter = ("level", "group", "run")
    raw_id_fields = ("unit",)
    date_hierarchy = "week_start"


admin.site.register(Population)
