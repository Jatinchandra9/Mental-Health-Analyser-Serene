"""Security utilities: CSRF tokens, Argon2id hashing, password policy, rate limiting/backoff, SSRF & URL checks."""

from __future__ import annotations

import base64
import hmac
import ipaddress
import math
import os
import re
import secrets
import socket
import threading
import time
from urllib.parse import urlsplit

from cryptography.hazmat.primitives.kdf.argon2 import Argon2id
from flask import session
from werkzeug.security import check_password_hash

# ---------------------------------------------------------------------
# Argon2id password hashing (RFC 9106 / OWASP recommended parameters)
# ---------------------------------------------------------------------

ARGON2_MEMORY_COST = 19456  # 19 MiB
ARGON2_TIME_COST = 2
ARGON2_LANES = 1
ARGON2_HASH_LEN = 32
ARGON2_SALT_LEN = 16


def _b64_nopad(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii").rstrip("=")


def _b64_decode_nopad(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.b64decode(text + pad)


def hash_password(password: str) -> str:
    """Hash a password using Argon2id encoded in standard PHC format."""
    salt = os.urandom(ARGON2_SALT_LEN)
    kdf = Argon2id(
        salt=salt,
        length=ARGON2_HASH_LEN,
        iterations=ARGON2_TIME_COST,
        lanes=ARGON2_LANES,
        memory_cost=ARGON2_MEMORY_COST,
    )
    digest = kdf.derive(password.encode("utf-8"))
    return (
        f"$argon2id$v=19$m={ARGON2_MEMORY_COST},t={ARGON2_TIME_COST},p={ARGON2_LANES}"
        f"${_b64_nopad(salt)}${_b64_nopad(digest)}"
    )


def needs_rehash(stored_hash: str | None) -> bool:
    """Return True if stored hash is legacy (non-Argon2id) or below current parameters."""
    if not stored_hash or not stored_hash.startswith("$argon2id$v=19$"):
        return True
    expected_params = f"m={ARGON2_MEMORY_COST},t={ARGON2_TIME_COST},p={ARGON2_LANES}"
    parts = stored_hash.split("$")
    return len(parts) != 6 or parts[3] != expected_params


def verify_password(stored_hash: str | None, password: str) -> bool:
    """Verify password against Argon2id PHC hashes or legacy Werkzeug hashes in constant time."""
    if not stored_hash or not password:
        return False
    if stored_hash.startswith("$argon2id$"):
        try:
            parts = stored_hash.split("$")
            if len(parts) != 6 or parts[2] != "v=19":
                return False
            param_map = dict(kv.split("=", 1) for kv in parts[3].split(","))
            salt = _b64_decode_nopad(parts[4])
            expected = _b64_decode_nopad(parts[5])
            kdf = Argon2id(
                salt=salt,
                length=len(expected),
                iterations=int(param_map["t"]),
                lanes=int(param_map["p"]),
                memory_cost=int(param_map["m"]),
            )
            derived = kdf.derive(password.encode("utf-8"))
            return hmac.compare_digest(derived, expected)
        except Exception:
            return False
    try:
        return check_password_hash(stored_hash, password)
    except Exception:
        return False


# ---------------------------------------------------------------------
# Password strength & common/breached blocklist policy
# ---------------------------------------------------------------------

MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 128

COMMON_PASSWORDS = {
    "123456", "1234567", "12345678", "123456789", "1234567890", "123456789012",
    "password", "password1", "password123", "password1234", "passw0rd", "p@ssword",
    "qwerty", "qwerty123", "qwertyuiop", "qwerty123456", "1q2w3e4r5t6y",
    "admin", "admin123", "admin1234", "administrator", "root",
    "letmein", "letmein123", "welcome", "welcome123", "welcome1234",
    "iloveyou", "iloveyou123", "sunshine", "princess", "football",
    "baseball", "dragon", "monkey", "shadow", "master", "trustno1",
    "abc123", "abc12345", "abcdef", "abcdef123456", "000000", "111111",
    "changeme", "default", "secret", "serene", "mindcare", "mentalhealth",
    "anonymous", "guest", "login", "pass1234", "test1234", "testing123",
    "india123", "india1234", "zxcvbnm", "asdfghjkl",
}

_SEQUENCES = ("0123456789", "9876543210", "abcdefghijklmnopqrstuvwxyz", "qwertyuiop", "asdfghjkl", "zxcvbnm")


def _shannon_entropy_bits(text: str) -> float:
    if not text:
        return 0.0
    freq: dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return sum(-(c / n) * math.log2(c / n) for c in freq.values()) * n


def validate_password_strength(
    password: str,
    *,
    name: str = "",
    email: str = "",
) -> str | None:
    """Enforce strong length, entropy/complexity, sequence, and breached-password rules."""
    if not isinstance(password, str) or len(password) < MIN_PASSWORD_LENGTH:
        return f"Password must be at least {MIN_PASSWORD_LENGTH} characters long (a long, unique passphrase is best)."
    if len(password) > MAX_PASSWORD_LENGTH:
        return f"Password cannot exceed {MAX_PASSWORD_LENGTH} characters."
    if password != password.strip():
        return "Password cannot start or end with spaces."

    low = password.lower()
    stripped_core = re.sub(r"[\d\W_]+$", "", re.sub(r"^[\d\W_]+", "", low))
    if low in COMMON_PASSWORDS or (stripped_core and stripped_core in COMMON_PASSWORDS):
        return "That password matches a commonly breached password. Choose a long, unique passphrase instead."

    if len(set(password)) < 6:
        return "Password is too repetitive. Use more varied characters or a multi-word passphrase."

    if re.search(r"(.)\1{3,}", low):
        return "Avoid repeating the same character four or more times in a row."

    for seq in _SEQUENCES:
        for i in range(len(seq) - 3):
            if seq[i : i + 4] in low:
                return "Avoid predictable keyboard or number sequences like '1234' or 'abcd'."

    # Block clear name / email overlap (including alpha stem before digits like user99@)
    local_part = email.strip().lower().split("@")[0] if email and "@" in email else ""
    tokens = [t for t in re.split(r"[\s._-]+", (name or "").lower()) if len(t) >= 3]
    if len(local_part) >= 3:
        tokens.append(local_part)
    for stem in re.split(r"[._+-]+", local_part):
        alpha_stem = re.sub(r"\d+$", "", stem)
        if len(alpha_stem) >= 4:
            tokens.append(alpha_stem)
    for tok in tokens:
        if tok in low:
            return "Avoid using your name or email inside your password."

    has_upper = any(c.isupper() for c in password)
    has_lower = any(c.islower() for c in password)
    has_digit = any(c.isdigit() for c in password)
    has_special = any(not c.isalnum() and not c.isspace() for c in password)
    classes = sum((has_upper, has_lower, has_digit, has_special))
    entropy = _shannon_entropy_bits(password)

    # Either 16+ char diverse passphrase (>= 2 classes) OR 12+ char strong password (>= 3 classes)
    is_passphrase = len(password) >= 16 and len(set(password)) >= 8 and classes >= 2
    if not is_passphrase and classes < 3:
        return (
            "Use at least 3 character types (uppercase, lowercase, numbers, symbols), "
            "or a 16+ character passphrase."
        )
    if entropy < 34.0:
        return "Password has low entropy. Mix unrelated words or add more variety."
    return None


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


def rotate_csrf_token() -> str:
    """Force generation of a new session CSRF token."""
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
# Sliding-window rate limiter + progressive exponential backoff
# ---------------------------------------------------------------------

class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter with exponential failure backoff."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, list[float]] = {}
        self._failures: dict[str, tuple[int, float]] = {}  # key -> (fail_count, locked_until_mono)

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

    def check_backoff(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds) if progressive failure lockout is active."""
        now = time.monotonic()
        with self._lock:
            entry = self._failures.get(key)
            if not entry:
                return True, 0
            count, until = entry
            if now < until:
                return False, max(1, int(until - now) + 1)
            return True, 0

    def record_failure(self, key: str, *, threshold: int = 3, base_delay: int = 5, max_delay: int = 300) -> int:
        """Record a failed auth attempt and apply exponential backoff once past threshold."""
        now = time.monotonic()
        with self._lock:
            prev_count, _ = self._failures.get(key, (0, 0.0))
            next_count = prev_count + 1
            delay = 0
            if next_count >= threshold:
                delay = min(max_delay, int(base_delay * (2 ** (next_count - threshold))))
            until = now + delay if delay > 0 else 0.0
            self._failures[key] = (next_count, until)
            return delay

    def clear_failures(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._failures.clear()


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
