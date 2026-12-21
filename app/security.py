"""Lightweight security utilities: CSRF helpers, sliding-window rate limiter, URL validation."""

from __future__ import annotations

import ipaddress
import os
import secrets
import socket
import threading
import time
from urllib.parse import urlsplit

from flask import session


# ---------------------------------------------------------------------
# CSRF token helpers
# ---------------------------------------------------------------------

def get_csrf_token() -> str:
    """Return (and lazily create) the session's CSRF token."""
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["csrf_token"] = token
    return token


def verify_csrf_token(submitted: str | None) -> bool:
    """Constant-time validation of a submitted CSRF token against session state."""
    expected = session.get("csrf_token")
    if not expected or not submitted:
        return False
    return secrets.compare_digest(str(expected), str(submitted))


# ---------------------------------------------------------------------
# Sliding-window in-memory rate limiter
# ---------------------------------------------------------------------

class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, list[float]] = {}

    def check(self, key: str, limit: int, window_seconds: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            if len(self._buckets) > 1000:
                stale_keys = [
                    k for k, vals in self._buckets.items() if not vals or vals[-1] <= cutoff
                ]
                for k in stale_keys:
                    self._buckets.pop(k, None)
            hits = [ts for ts in self._buckets.get(key, []) if ts > cutoff]
            if len(hits) >= limit:
                retry_after = max(1, int(window_seconds - (now - hits[0])) + 1)
                self._buckets[key] = hits
                return False, retry_after
            hits.append(now)
            self._buckets[key] = hits
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()


rate_limiter = SlidingWindowRateLimiter()


# ---------------------------------------------------------------------
# SSRF-safe local LLM endpoint validation
# ---------------------------------------------------------------------

DEFAULT_ALLOWED_LLM_HOSTS = {"localhost", "127.0.0.1", "::1"}


def validate_llm_endpoint(endpoint: str) -> tuple[bool, str]:
    """
    Restrict optional LLM endpoint URLs to http/https on explicitly allowlisted hosts
    and block cloud-metadata / link-local addresses.
    """
    if not endpoint:
        return True, ""

    parsed = urlsplit(endpoint.strip())
    if parsed.scheme not in ("http", "https"):
        return False, "LLM endpoint must use http:// or https://."
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False, "LLM endpoint is missing a valid hostname."

    extra_hosts = {
        h.strip().lower()
        for h in os.getenv("ALLOWED_LLM_HOSTS", "").split(",")
        if h.strip()
    }
    allowed_hosts = DEFAULT_ALLOWED_LLM_HOSTS | extra_hosts

    if host not in allowed_hosts:
        return (
            False,
            "Only localhost/127.0.0.1 (or hosts listed in ALLOWED_LLM_HOSTS) are allowed for LLM endpoints.",
        )

    # Defensively block link-local / cloud metadata IPs even if misconfigured
    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_link_local or ip_obj.is_multicast:
            return False, "Link-local or metadata IP addresses are not permitted."
    except ValueError:
        try:
            for info in socket.getaddrinfo(host, None):
                resolved_ip = ipaddress.ip_address(info[4][0])
                if resolved_ip.is_link_local or resolved_ip.is_multicast:
                    return False, "Endpoint resolves to a blocked link-local or metadata IP."
        except OSError:
            pass

    return True, ""
