"""Flask application factory with CSRF, CSP, no-store auth headers, safe logging & error handlers."""

from __future__ import annotations

import logging
import re
from urllib.parse import urlsplit, urlunsplit

from flask import Flask, g, jsonify, redirect, render_template, request
from werkzeug.middleware.proxy_fix import ProxyFix

from app.ai import load_models
from app.ai.model_loader import ModelFilesMissingError
from app.database import init_app as init_db_app
from app.oauth import init_oauth, is_google_oauth_configured
from app.security import get_csrf_token, verify_csrf_token
from config import get_config


class _PrivacyLogFilter(logging.Filter):
    """Prevent accidental logging of user conversation bodies, passwords, tokens, or secrets."""

    _SENSITIVE_TERMS = (
        "password",
        "authorization",
        "cookie",
        "message=",
        "memory_summary",
        "client_secret",
        "access_token",
        "id_token",
        "refresh_token",
        "code_verifier",
    )
    _SECRET_PATTERNS = (
        re.compile(r"GOCSPX-[A-Za-z0-9_-]{8,}"),
        re.compile(r"AIza[0-9A-Za-z_-]{16,}"),
        re.compile(r"ya29\.[0-9A-Za-z._-]{12,}"),
        re.compile(r"eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    )

    def __init__(self, secret_literals: tuple[str, ...] = ()) -> None:
        super().__init__()
        self._secret_literals = tuple(s for s in secret_literals if len(s) >= 8)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            return True
        low = rendered.lower()
        exc_txt = str(getattr(record, "exc_text", "") or "")
        combined = f"{rendered}\n{exc_txt}"
        has_sensitive = (
            any(term in low for term in self._SENSITIVE_TERMS)
            or any(pat.search(combined) for pat in self._SECRET_PATTERNS)
            or any(lit in combined for lit in self._secret_literals)
        )
        if has_sensitive:
            record.msg = "[redacted sensitive log entry]"
            record.args = ()
            if record.exc_text:
                record.exc_text = "[redacted traceback]"
        return True


def create_app(config_name: str | None = None, config_overrides: dict | None = None) -> Flask:
    """Create, configure, and wire the Flask application."""
    app = Flask(__name__)
    app.config.from_object(get_config(config_name))
    if config_overrides:
        app.config.update(config_overrides)

    if app.config.get("TRUST_PROXY_HEADERS"):
        app.wsgi_app = ProxyFix(app.wsgi_app, x_proto=1, x_host=1)  # type: ignore[method-assign]

    # Privacy-safe log filter (never dump passwords, tokens, OAuth secrets, or chat bodies into logs)
    secret_literals = (
        str(app.config.get("SECRET_KEY") or ""),
        str(app.config.get("GOOGLE_CLIENT_SECRET") or ""),
    )
    log_filter = _PrivacyLogFilter(secret_literals=secret_literals)
    app.logger.addFilter(log_filter)
    logging.getLogger("werkzeug").addFilter(log_filter)
    logging.getLogger("authlib").addFilter(log_filter)

    # Initialize SQLite database (10 tables + WAL + safe migrations)
    init_db_app(app)

    # Initialize Google OAuth 2.0 / OIDC client (lazy; no startup network calls)
    init_oauth(app)

    # Load ML model artifacts once; degrade gracefully if missing
    app.extensions["model_error"] = None
    try:
        app.extensions["model_registry"] = load_models(app.config["MODELS_DIR"])
    except ModelFilesMissingError as exc:
        app.extensions["model_registry"] = None
        app.extensions["model_error"] = str(exc)
        app.logger.warning(str(exc))

    # Register blueprints
    from app.routes import api_bp, auth_bp, main_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(api_bp)

    # Enforce HTTPS in production / when FORCE_HTTPS is active
    @app.before_request
    def enforce_https():
        if app.config.get("FORCE_HTTPS") and not request.is_secure:
            if request.method in ("GET", "HEAD"):
                parts = urlsplit(request.url)
                https_url = urlunsplit(("https", parts.netloc, parts.path, parts.query, parts.fragment))
                return redirect(https_url, code=308)
            return jsonify({"error": "HTTPS is required for state-changing requests."}), 403
        return None

    # CSRF protection for state-changing requests
    @app.before_request
    def enforce_csrf():
        if not app.config.get("CSRF_ENABLED", True):
            return None
        if request.method not in ("POST", "PUT", "PATCH", "DELETE"):
            return None

        # Reject explicit cross-origin or null-origin requests immediately
        origin = request.headers.get("Origin")
        if origin is not None:
            origin_clean = origin.strip()
            origin_host = urlsplit(origin_clean).netloc
            if not origin_clean or origin_clean.lower() == "null" or not origin_host or origin_host != request.host:
                return jsonify({"error": "Cross-origin request blocked (CSRF)."}), 403

        json_body = request.get_json(silent=True)
        submitted = (
            request.headers.get("X-CSRF-Token")
            or request.form.get("csrf_token")
            or (json_body.get("csrf_token") if isinstance(json_body, dict) else None)
        )
        if not verify_csrf_token(submitted):
            if request.path.startswith("/api/"):
                return jsonify({"error": "Invalid or missing CSRF token."}), 403
            return render_template("errors/403.html"), 403
        return None

    # Security, CSP, HSTS & no-store headers
    @app.after_request
    def apply_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "geolocation=(), microphone=(), camera=()")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data: https://*.googleusercontent.com; "
            "font-src 'self'; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self' https://accounts.google.com",
        )
        if app.config.get("ENABLE_HSTS"):
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=31536000; includeSubDomains",
            )
        # Prevent browser back-button or landing-page caching of session-sensitive HTML
        if not request.path.startswith("/static/"):
            response.headers["Vary"] = "Cookie"
        if getattr(g, "user", None) is not None or request.path in (
            "/",
            "/home",
            "/chat",
            "/account",
            "/dashboard",
            "/analyzer",
            "/dass",
            "/mood",
            "/journal",
            "/reports",
            "/memory",
            "/models",
            "/privacy",
            "/login",
            "/signup",
            "/auth/google/link",
        ):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
            response.headers["Pragma"] = "no-cache"
            response.headers["Expires"] = "0"
        return response

    # Template globals
    @app.context_processor
    def inject_globals() -> dict:
        return {
            "app_name": app.config["APP_NAME"],
            "nav_items": app.config["NAV_ITEMS"],
            "current_user": getattr(g, "user", None),
            "user_preferences": getattr(g, "user_preferences", None),
            "csrf_token": get_csrf_token(),
            "model_error": app.extensions.get("model_error"),
            "google_oauth_enabled": is_google_oauth_configured(app),
        }

    # Error handlers (JSON for /api/* and themed HTML for pages)
    @app.errorhandler(404)
    def not_found(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint not found."}), 404
        return render_template("errors/404.html"), 404

    @app.errorhandler(405)
    def method_not_allowed(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Method not allowed."}), 405
        return render_template("errors/404.html"), 405

    @app.errorhandler(500)
    def internal_error(_error):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Something went wrong on the server. Please try again."}), 500
        return render_template("errors/500.html"), 500

    # Periodic de-identified aggregate learning job (cron: 0 2 * * * flask --app app run-learning-job)
    @app.cli.command("run-learning-job")
    def run_learning_job_command():
        """Aggregate de-identified non-crisis feedback to refine global response guidance."""
        import json as _json
        from app.ai import run_nightly_aggregate_job
        from app.database import get_db

        result = run_nightly_aggregate_job(get_db())
        print(_json.dumps(result, indent=2))

    return app
