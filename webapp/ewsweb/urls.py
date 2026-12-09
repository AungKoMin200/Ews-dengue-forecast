from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path("admin/", admin.site.urls),
    path("accounts/", include("django.contrib.auth.urls")),      # login and logout
    path("api-auth/", include("rest_framework.urls")),           # login link for the browsable API
    path("", include("surveillance.urls")),
]
