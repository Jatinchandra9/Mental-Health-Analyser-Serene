"""Google OAuth 2.0 / OpenID Connect integration via Authlib."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from authlib.integrations.flask_client import OAuth
from flask import Flask, url_for

GOOGLE_ISSUERS = {"https://accounts.google.com", "accounts.google.com"}
GOOGLE_OIDC_METADATA = {
    "issuer": "https://accounts.google.com",
    "authorization_endpoint": "https://accounts.google.com/o/oauth2/v2/auth",
    "token_endpoint": "https://oauth2.googleapis.com/token",
    "userinfo_endpoint": "https://openidconnect.googleapis.com/v1/userinfo",
    "jwks_uri": "https://www.googleapis.com/oauth2/v3/certs",
    "id_token_signing_alg_values_supported": ["RS256"],
}
_PLACEHOLDER_PREFIXES = ("replace-with-", "your-", "<")

oauth = OAuth()


def is_google_oauth_configured(app: Flask) -> bool:
    """Return True when real Google OAuth client credentials are configured."""
    cid = str(app.config.get("GOOGLE_CLIENT_ID") or "").strip()
    secret = str(app.config.get("GOOGLE_CLIENT_SECRET") or "").strip()
    if not cid or not secret:
        return False
    return not cid.lower().startswith(_PLACEHOLDER_PREFIXES) and not secret.lower().startswith(_PLACEHOLDER_PREFIXES)


def init_oauth(app: Flask) -> None:
    """Bind Authlib OAuth extension to the Flask app without startup network calls."""
    oauth.init_app(app)
    if is_google_oauth_configured(app):
        oauth.register(
            name="google",
            client_id=app.config["GOOGLE_CLIENT_ID"],
            client_secret=app.config["GOOGLE_CLIENT_SECRET"],
            authorize_url=GOOGLE_OIDC_METADATA["authorization_endpoint"],
            access_token_url=GOOGLE_OIDC_METADATA["token_endpoint"],
            userinfo_endpoint=GOOGLE_OIDC_METADATA["userinfo_endpoint"],
            jwks_uri=GOOGLE_OIDC_METADATA["jwks_uri"],
            server_metadata=dict(GOOGLE_OIDC_METADATA),
            client_kwargs={
                "scope": "openid email profile",
                "code_challenge_method": "S256",
            },
        )


def get_google_client(app: Flask) -> Any:
    """Return the configured Authlib Google client, or None if unavailable."""
    if not is_google_oauth_configured(app):
        return None
    client = getattr(oauth, "google", None)
    if client is None:
        init_oauth(app)
        client = getattr(oauth, "google", None)
    return client


_LOCAL_DEV_HOSTS = {"127.0.0.1", "localhost"}


def is_valid_google_redirect_uri(uri: str, app: Flask) -> bool:
    """Validate that an OAuth redirect URI exactly matches HTTPS/local callback policy."""
    if not uri:
        return False
    parts = urlsplit(uri)
    if parts.path != "/auth/google/callback" or parts.query or parts.fragment:
        return False
    host = (parts.hostname or "").lower()
    if not host:
        return False
    require_https = bool(app.config.get("FORCE_HTTPS")) or (
        not app.config.get("DEBUG")
        and not app.config.get("TESTING")
        and app.config.get("PREFERRED_URL_SCHEME") == "https"
    )
    if require_https:
        if parts.scheme != "https":
            return False
    elif parts.scheme == "http":
        if host not in _LOCAL_DEV_HOSTS:
            return False
    elif parts.scheme != "https":
        return False

    explicit_allowed = [str(u).strip() for u in (app.config.get("GOOGLE_ALLOWED_REDIRECT_URIS") or []) if str(u).strip()]
    if explicit_allowed and uri not in explicit_allowed:
        return False
    return True


def get_google_redirect_uri(app: Flask) -> str:
    """Return strictly validated Google OAuth callback URI (fails closed if invalid)."""
    configured = str(app.config.get("GOOGLE_REDIRECT_URI") or "").strip()
    if configured:
        if not is_valid_google_redirect_uri(configured, app):
            raise ValueError("Configured GOOGLE_REDIRECT_URI failed security validation.")
        return configured

    candidate = url_for("auth.google_callback", _external=True)
    if not is_valid_google_redirect_uri(candidate, app):
        raise ValueError("Generated OAuth redirect URI did not match exact HTTPS/local allowlist policy.")
    return candidate


def sanitize_avatar_url(raw_url: str | None) -> str:
    """Permit only HTTPS Google-hosted profile avatar URLs."""
    if not raw_url:
        return ""
    candidate = str(raw_url).strip()
    parts = urlsplit(candidate)
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or not host:
        return ""
    if not (host == "googleusercontent.com" or host.endswith(".googleusercontent.com")):
        return ""
    return candidate[:512]


def verify_google_identity(
    claims: dict[str, Any] | None,
    *,
    expected_client_id: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """
    Validate verified OIDC ID-token claims (issuer, audience, sub, verified email).

    Returns (identity_dict, error_message).
    """
    if not isinstance(claims, dict):
        return None, "Google did not return valid identity information."

    issuer = str(claims.get("iss") or "").strip()
    if issuer not in GOOGLE_ISSUERS:
        return None, "Google token issuer check failed."

    aud = claims.get("aud")
    if isinstance(aud, (list, tuple)):
        aud_valid = expected_client_id in aud and str(claims.get("azp") or "") in ("", expected_client_id)
    else:
        aud_valid = str(aud or "") == expected_client_id
    if not expected_client_id or not aud_valid:
        return None, "Google token audience check failed."

    sub = str(claims.get("sub") or "").strip()
    email = str(claims.get("email") or "").strip().lower()
    email_verified = claims.get("email_verified") is True
    if not sub or not email or "@" not in email:
        return None, "Google account did not supply a valid email and subject ID."
    if not email_verified:
        return None, "Your Google email address must be verified before signing in."

    name = str(claims.get("name") or "").strip() or email.split("@")[0].replace(".", " ").title()
    return (
        {
            "sub": sub,
            "email": email,
            "name": name[:80],
            "avatar_url": sanitize_avatar_url(claims.get("picture")),
            "email_verified": True,
        },
        None,
    )
