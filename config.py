"""Configuration for Serene (secrets from env, HTTPS-ready in production)."""

import os
import secrets
from datetime import timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

try:
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass


class Config:
    """Base application configuration."""

    APP_NAME = os.getenv("APP_NAME", "Serene")
    SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_hex(32)
    DEBUG = False
    TESTING = False
    CSRF_ENABLED = os.getenv("CSRF_ENABLED", "1") == "1"
    RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "1") == "1"

    HOST = os.getenv("FLASK_HOST", "127.0.0.1")
    PORT = int(os.getenv("FLASK_PORT", "5050"))

    MODELS_DIR = BASE_DIR / "models"
    DATA_DIR = BASE_DIR / "data"
    INSTANCE_DIR = BASE_DIR / "instance"

    DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(INSTANCE_DIR / "mindstage.db")))
    DATABASE_URL = os.getenv("DATABASE_URL", "")

    # Session, cookie & HTTPS security
    PREFERRED_URL_SCHEME = os.getenv("PREFERRED_URL_SCHEME", "http")
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    SESSION_COOKIE_SECURE = os.getenv("SESSION_COOKIE_SECURE", "0") == "1"
    PERMANENT_SESSION_LIFETIME = timedelta(days=int(os.getenv("REMEMBER_ME_DAYS", "30")))
    SESSION_IDLE_MINUTES = int(os.getenv("SESSION_IDLE_MINUTES", "60"))
    ENABLE_HSTS = os.getenv("ENABLE_HSTS", "0") == "1" or SESSION_COOKIE_SECURE

    AI_PERSONALITIES = [
        {
            "value": "empathetic",
            "label": "Empathetic Listener",
            "description": "Warm, validating, gentle reflection and emotional support.",
        },
        {
            "value": "calm_coach",
            "label": "Calm Wellness Coach",
            "description": "Grounded, practical, step-by-step coping habits.",
        },
        {
            "value": "structured",
            "label": "Structured Analyst",
            "description": "Clear, organized takeaways and actionable checklists.",
        },
        {
            "value": "concise",
            "label": "Gentle & Concise",
            "description": "Short, soothing replies without overwhelming detail.",
        },
    ]

    NAV_ITEMS = [
        {"label": "Chat", "endpoint": "main.chat", "icon": "chat"},
        {"label": "Dashboard", "endpoint": "main.dashboard", "icon": "dashboard"},
        {"label": "Analyzer", "endpoint": "main.analyzer", "icon": "analyzer"},
        {"label": "Mood Tracker", "endpoint": "main.mood", "icon": "mood"},
        {"label": "Journal", "endpoint": "main.journal", "icon": "journal"},
        {"label": "Reports", "endpoint": "main.reports", "icon": "reports"},
        {"label": "Memory", "endpoint": "main.memory", "icon": "memory"},
        {"label": "Check-in", "endpoint": "main.dass", "icon": "dass"},
    ]


class DevelopmentConfig(Config):
    """Local development settings."""

    DEBUG = True


class TestingConfig(Config):
    """Automated testing settings."""

    TESTING = True
    SECRET_KEY = "test-secret-key"
    CSRF_ENABLED = False
    RATE_LIMIT_ENABLED = True


class ProductionConfig(Config):
    """Production settings (requires SECRET_KEY in environment)."""

    DEBUG = False
    PREFERRED_URL_SCHEME = os.getenv("PREFERRED_URL_SCHEME", "https")
    SECRET_KEY = os.getenv("SECRET_KEY", "")


CONFIG_MAP = {
    "development": DevelopmentConfig,
    "testing": TestingConfig,
    "production": ProductionConfig,
}


class _EphemeralProductionConfig(ProductionConfig):
    """Non-debug fallback when ALLOW_EPHEMERAL_SECRET=1 is explicitly requested."""

    DEBUG = False
    SECRET_KEY = secrets.token_hex(32)


def get_config(config_name: str | None = None) -> type[Config]:
    """Return the config class for the requested environment."""
    env = (config_name or os.getenv("FLASK_ENV", "production")).lower()
    if env == "production" and not os.getenv("SECRET_KEY"):
        if os.getenv("ALLOW_EPHEMERAL_SECRET", "0") == "1":
            return _EphemeralProductionConfig
        raise RuntimeError(
            "SECRET_KEY environment variable must be set when FLASK_ENV=production. "
            "Set SECRET_KEY in .env or export it, or set FLASK_ENV=development for local testing."
        )
    return CONFIG_MAP.get(env, DevelopmentConfig)
