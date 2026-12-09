"""Database tables from plan section 8 (PostGIS)."""
from django.contrib.gis.db import models


class AdminUnit(models.Model):
    """A municipality (Brazil) or district (Sri Lanka). geom is stored as WGS 84 (SRID 4326) with a GIST index.
    Brazilian boundaries come in SIRGAS 2000, which differs from WGS 84 by less than a metre; it is not reprojected."""
    country = models.CharField(max_length=20, db_index=True)
    level = models.PositiveSmallIntegerField(default=2)
    code = models.CharField(max_length=40)
    name = models.CharField(max_length=120)
    region = models.CharField(max_length=80, blank=True)          # Brazilian state abbreviation
    geom = models.MultiPolygonField(srid=4326, spatial_index=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["country", "code"], name="uniq_unit_country_code")]
        ordering = ["country", "code"]

    def __str__(self):
        return f"{self.name} ({self.code})"


class Population(models.Model):
    unit = models.ForeignKey(AdminUnit, on_delete=models.CASCADE, related_name="populations")
    year = models.PositiveSmallIntegerField()
    value = models.FloatField()
    source = models.CharField(max_length=120, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["unit", "year"], name="uniq_population_unit_year")]


class WeeklyCases(models.Model):
    unit = models.ForeignKey(AdminUnit, on_delete=models.CASCADE, related_name="weekly")
    week_start = models.DateField()                                # Monday of the week (Step 2 convention)
    disease = models.CharField(max_length=20, default="dengue")
    cases = models.FloatField()
    case_definition = models.CharField(max_length=120, blank=True)
    imputed = models.BooleanField(default=False)
    source = models.CharField(max_length=120, blank=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=["unit", "week_start", "disease"], name="uniq_weekly_unit_week")]
        indexes = [models.Index(fields=["week_start"])]


class ModelRun(models.Model):
    """One run of the pipeline (settings and metrics), so every forecast and alert is traceable."""
    name = models.CharField(max_length=80)
    country = models.CharField(max_length=20)
    period_tag = models.CharField(max_length=20)                   # validate or final
    parameters = models.JSONField(default=dict)
    metrics = models.JSONField(default=list)
    data_version = models.CharField(max_length=20, blank=True)     # hash of the weekly case file
    git_hash = models.CharField(max_length=40, blank=True)
    created = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.name} / {self.country} / {self.period_tag} (#{self.pk})"


class Forecast(models.Model):
    run = models.ForeignKey(ModelRun, on_delete=models.CASCADE, related_name="forecasts")
    unit = models.ForeignKey(AdminUnit, on_delete=models.CASCADE, related_name="forecasts")
    origin_week = models.DateField()
    target_week = models.DateField()
    horizon = models.PositiveSmallIntegerField()
    mean = models.FloatField()
    lower = models.FloatField(null=True)                           # 90% band from validation residual quantiles
    upper = models.FloatField(null=True)

    class Meta:
        indexes = [models.Index(fields=["run", "unit", "target_week"])]


class AlertEvent(models.Model):
    """A non-Normal unit-week. Normal weeks are not stored; a unit-week without a row is Normal."""
    LEVELS = [("Watch", "Watch"), ("Alert", "Alert"), ("Confirmed", "Confirmed")]
    run = models.ForeignKey(ModelRun, on_delete=models.CASCADE, related_name="alerts")
    unit = models.ForeignKey(AdminUnit, on_delete=models.CASCADE, related_name="alerts")
    week_start = models.DateField()
    level = models.CharField(max_length=10, choices=LEVELS)
    group = models.CharField(max_length=20)                        # high_volume or sparse
    cases = models.FloatField()
    spatially_confirmed = models.BooleanField(default=False)
    ears_c1 = models.FloatField(null=True)
    ears_c2 = models.FloatField(null=True)
    ears_c3 = models.FloatField(null=True)
    cusum_score = models.FloatField(null=True)
    moran_quadrant = models.PositiveSmallIntegerField(null=True)   # 1 HH, 2 LH, 3 LL, 4 HL, 0 not computed
    moran_p = models.FloatField(null=True)
    evidence = models.JSONField(default=dict)                      # full evidence record (plan R6)

    class Meta:
        indexes = [models.Index(fields=["run", "week_start"]), models.Index(fields=["run", "unit", "week_start"])]
