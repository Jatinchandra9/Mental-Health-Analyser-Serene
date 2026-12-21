"""Flask application factory with CSRF, CSP, no-store auth headers, safe logging & error handlers."""

from __future__ import annotations

import logging
from urllib.parse import urlsplit

from flask import Flask, g, jsonify, render_template, request

from app.ai import load_models
from app.ai.model_loader import ModelFilesMissingError
from app.database import init_app as init_db_app
from app.security import get_csrf_token, verify_csrf_token
from config import get_config


class _PrivacyLogFilter(logging.Filter):
    """Prevent accidental logging of user conversation bodies or auth fields."""

    _SENSITIVE_TERMS = ("password", "authorization", "cookie", "message=", "memory_summary")

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage().lower()
        except Exception:
            return True
        if any(term in rendered for term in self._SENSITIVE_TERMS):
            record.msg = "[redacted sensitive log entry]"
            record.args = ()
        return True


def create_app(config_name: str | None = None, config_overrides: dict | None = None) -> Flask:
    """Create, configure, and wire the Flask application."""
    app = Flask(__name__)
    app.config.from_object(get_config(config_name))
    if config_overrides:
        app.config.update(config_overrides)

    # Privacy-safe log filter (never dump passwords or conversation contents into logs)
    log_filter = _PrivacyLogFilter()
    app.logger.addFilter(log_filter)
    logging.getLogger("werkzeug").addFilter(log_filter)

    # Initialize SQLite database (10 tables + WAL + safe migrations)
    init_db_app(app)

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

    # CSRF protection for state-changing requests
    @app.before_request
    def enforce_csrf():
        if not app.config.get("CSRF_ENABLED", True):
            return None
        if request.method not in ("POST", "PUT", "PATCH", "DELETE"):
            return None

        # Reject explicit cross-origin requests immediately
        origin = request.headers.get("Origin")
        if origin:
            origin_host = urlsplit(origin).netloc
            if origin_host and origin_host != request.host:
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
            "img-src 'self' data:; "
            "font-src 'self'; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self'",
        )
        if app.config.get("ENABLE_HSTS"):
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=31536000; includeSubDomains",
            )
        # Prevent browser back-button caching of authenticated/personal pages
        if getattr(g, "user", None) is not None or request.path in (
            "/chat",
            "/account",
            "/dashboard",
            "/mood",
            "/journal",
            "/reports",
            "/memory",
            "/login",
            "/signup",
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
