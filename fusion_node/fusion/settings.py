import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = 'fusion-node-dev-key-not-for-production'
DEBUG = True
ALLOWED_HOSTS = ['*']

INSTALLED_APPS = [
    'django.contrib.contenttypes',
    'django.contrib.auth',
    'rest_framework',
    'api',
]

MIDDLEWARE = [
    'django.middleware.common.CommonMiddleware',
]

ROOT_URLCONF = 'fusion.urls'

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.sqlite3',
        'NAME': BASE_DIR / 'db.sqlite3',
    }
}

REST_FRAMEWORK = {
    'DEFAULT_RENDERER_CLASSES': ['rest_framework.renderers.JSONRenderer'],
    'DEFAULT_PARSER_CLASSES':   ['rest_framework.parsers.JSONParser'],
}

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

# ── Fusion Node tunables ──────────────────────────────────────────────────────
# Events whose t_mb_utc (or arrival time) differ by less than this are grouped
# into the same shot.
SHOT_GROUP_WINDOW_S = 2.0

# Minimum number of sensor events required to trigger auto-localization.
# LM requires n_residuals >= 5 (number of unknowns).  6 gives one degree of
# redundancy and better geometric conditioning.
MIN_SENSORS_TO_LOCALIZE = 6

# Default physical parameters used by the solver when not overridden per-request.
DEFAULT_MACH    = 2.67
DEFAULT_TAU_C   = 25.0   # air temperature [°C]
DEFAULT_N_RANDOM = 60    # multi-start restarts for algorithm C
