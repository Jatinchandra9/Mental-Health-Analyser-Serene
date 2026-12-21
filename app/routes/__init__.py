"""Route blueprints for Serene."""

from app.routes.api import api_bp
from app.routes.auth import auth_bp
from app.routes.main import main_bp

__all__ = ["main_bp", "auth_bp", "api_bp"]
