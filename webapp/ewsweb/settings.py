"""Settings for the EWS dashboard (Stage H/I).
Secrets and machine-specific paths come from environment variables, so nothing private is stored in a file:
  EWS_DB_PASSWORD      password of the PostgreSQL user (optional: if unset, you are asked when a command starts)
  EWS_DB_NAME / EWS_DB_USER / EWS_DB_HOST / EWS_DB_PORT   optional (defaults: ews / postgres / localhost / 5432)
  GDAL_LIBRARY_PATH    full path of the GDAL DLL on Windows (set in ews_env.bat)
  GEOS_LIBRARY_PATH    optional, only if Django cannot find GEOS by itself
"""
import getpass
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _db_password():
    """Use EWS_DB_PASSWORD if it is set; otherwise ask once, with hidden typing, when running in a terminal.
    The answer is kept in this process's environment, so child processes (for example runserver's reloader)
    do not ask again. Nothing is written to disk."""
    pw = os.environ.get("EWS_DB_PASSWORD")
    if pw is None and sys.stdin is not None and sys.stdin.isatty():
        pw = getpass.getpass("PostgreSQL password for user postgres (typing is hidden): ")
        os.environ["EWS_DB_PASSWORD"] = pw
    return pw or ""


SECRET_KEY = os.environ.get("EWS_SECRET_KEY", "dev-only-key-change-before-any-deployment")
DEBUG = os.environ.get("EWS_DEBUG", "1") == "1"
ALLOWED_HOSTS = ["localhost", "127.0.0.1"]

if os.environ.get("GDAL_LIBRARY_PATH"):
    GDAL_LIBRARY_PATH = os.environ["GDAL_LIBRARY_PATH"]
if os.environ.get("GEOS_LIBRARY_PATH"):
    GEOS_LIBRARY_PATH = os.environ["GEOS_LIBRARY_PATH"]

INSTALLED_APPS = [
    "django.contrib.admin", "django.contrib.auth", "django.contrib.contenttypes",
    "django.contrib.sessions", "django.contrib.messages", "django.contrib.staticfiles",
    "django.contrib.gis",
    "rest_framework",
    "surveillance",
]
MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]
ROOT_URLCONF = "ewsweb.urls"
TEMPLATES = [{
    "BACKEND": "django.template.backends.django.DjangoTemplates", "DIRS": [], "APP_DIRS": True,
    "OPTIONS": {"context_processors": [
        "django.template.context_processors.request", "django.contrib.auth.context_processors.auth",
        "django.contrib.messages.context_processors.messages"]},
}]
WSGI_APPLICATION = "ewsweb.wsgi.application"

DATABASES = {"default": {
    "ENGINE": "django.contrib.gis.db.backends.postgis",
    "NAME": os.environ.get("EWS_DB_NAME", "ews"),
    "USER": os.environ.get("EWS_DB_USER", "postgres"),
    "PASSWORD": _db_password(),
    "HOST": os.environ.get("EWS_DB_HOST", "localhost"),
    "PORT": os.environ.get("EWS_DB_PORT", "5432"),
}}
AUTH_PASSWORD_VALIDATORS = [{"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"}]
LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True
STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
# OpenStreetMap tile servers refuse requests that arrive without a Referer header ("403r, Access blocked").
# Django's default policy, "same-origin", strips the Referer on requests to other sites, so tiles get blocked.
SECURE_REFERRER_POLICY = "strict-origin-when-cross-origin"
LOGIN_URL = "/accounts/login/"
LOGIN_REDIRECT_URL = "/"
LOGOUT_REDIRECT_URL = "/accounts/login/"
REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": ["rest_framework.authentication.SessionAuthentication"],
    "DEFAULT_PERMISSION_CLASSES": ["surveillance.permissions.HasDashboardRole"],
    "DEFAULT_PAGINATION_CLASS": "rest_framework.pagination.PageNumberPagination",
    "PAGE_SIZE": 100,
}
