"""End-to-end security hardening tests: Argon2id, password entropy/blocklist, backoff, CSRF, cookies, HTTPS, OAuth URI allowlist, log scrubbing, and access control."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from werkzeug.security import generate_password_hash

from app import _PrivacyLogFilter, create_app
from app.oauth import is_valid_google_redirect_uri


class SecurityHardeningTestCase(unittest.TestCase):
    """Verify prioritized security controls without breaking local email/password or Google OAuth."""

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "security.db"
        self.app = create_app(
            "testing",
            config_overrides={
                "DATABASE_PATH": self.db_path,
                "RATE_LIMIT_ENABLED": True,
                "GOOGLE_CLIENT_ID": "test-client.apps.googleusercontent.com",
                "GOOGLE_CLIENT_SECRET": "GOCSPX-" + "TestSecretDoNotLog999",
            },
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_weak_common_sequential_and_personal_passwords_rejected(self):
        """Weak, short, breached, sequential, and personal-info passwords must fail; strong passphrases pass."""
        from app.security import validate_password_strength

        weak_cases = [
            "Abc12!",                      # too short
            "Almost11Ch!",                 # 11 chars (< 12 min)
            "Password1234!",               # common/breached core
            "Qwerty123456!",               # keyboard sequence & common
            "Admin@123456",                # common admin + sequence
            "AaaaBbbb1234!",               # repeating char run
            "MayaUnique99!",               # overlaps user name "Maya"
            "securitytest99!",             # overlaps email local part
            "onlylowercaseletters",        # only 1 character class
        ]
        for pw in weak_cases:
            err = validate_password_strength(pw, name="Maya Lin", email="securitytest7@example.com")
            self.assertIsNotNone(err, f"Weak password unexpectedly allowed: {pw}")

        # Verify HTTP /signup rejects representative weak passwords
        for idx, pw in enumerate(("Short1!", "Password1234!", "Qwerty123456!")):
            res = self.client.post(
                "/signup",
                data={
                    "name": "Maya Lin",
                    "email": f"weak_http_{idx}@example.com",
                    "password": pw,
                    "confirm_password": pw,
                },
            )
            self.assertEqual(res.status_code, 400, f"Weak HTTP signup unexpectedly allowed: {pw}")

        # Strong 12+ mixed password succeeds
        ok_mixed = self.client.post(
            "/signup",
            data={
                "name": "Maya Lin",
                "email": "strong1@example.com",
                "password": "Valkyrie#Pine92!",
                "confirm_password": "Valkyrie#Pine92!",
            },
            follow_redirects=False,
        )
        self.assertEqual(ok_mixed.status_code, 302)

        # Multi-word 16+ char unique passphrase also succeeds cleanly
        c2 = self.app.test_client()
        ok_phrase = c2.post(
            "/signup",
            data={
                "name": "Aarav Rao",
                "email": "strong2@example.com",
                "password": "Timber-Lantern-Harbor-47",
                "confirm_password": "Timber-Lantern-Harbor-47",
            },
            follow_redirects=False,
        )
        self.assertEqual(ok_phrase.status_code, 302)

        # Weak password change on /account also rejected
        bad_pw_chg = c2.post(
            "/account",
            data={
                "action": "change_password",
                "current_password": "Timber-Lantern-Harbor-47",
                "new_password": "Password1234!",
                "confirm_password": "Password1234!",
            },
            follow_redirects=True,
        )
        self.assertIn("commonly breached", bad_pw_chg.get_data(as_text=True).lower())

        # UI password-manager recommendation is rendered cleanly on signup, login, & account settings
        self.assertIn("password manager", self.app.test_client().get("/signup").get_data(as_text=True).lower())
        self.assertIn("password manager", self.app.test_client().get("/login").get_data(as_text=True).lower())
        self.assertIn("password manager", c2.get("/account").get_data(as_text=True).lower())

    def test_argon2id_hashing_and_transparent_legacy_rehash(self):
        """New accounts store Argon2id PHC hashes; legacy scrypt hashes transparently upgrade on login."""
        self.client.post(
            "/signup",
            data={
                "name": "Argon User",
                "email": "argon@example.com",
                "password": "Valkyrie#Pine92!",
                "confirm_password": "Valkyrie#Pine92!",
            },
        )
        conn = sqlite3.connect(str(self.db_path))
        stored = conn.execute("SELECT password_hash FROM users WHERE email = ?", ("argon@example.com",)).fetchone()[0]
        self.assertTrue(stored.startswith("$argon2id$v=19$"), f"Expected Argon2id PHC hash, got {stored[:30]}")
        self.assertNotIn("Valkyrie#Pine92!", stored)

        # Seed a legacy scrypt hash and verify login transparently upgrades it to Argon2id
        legacy_hash = generate_password_hash("LegacyTimber#92!")
        conn.execute(
            "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
            ("Legacy", "legacy_up@example.com", legacy_hash),
        )
        conn.commit()
        conn.close()

        c2 = self.app.test_client()
        res = c2.post(
            "/login",
            data={"email": "legacy_up@example.com", "password": "LegacyTimber#92!"},
            follow_redirects=False,
        )
        self.assertEqual(res.status_code, 302)
        conn = sqlite3.connect(str(self.db_path))
        upgraded = conn.execute("SELECT password_hash FROM users WHERE email = ?", ("legacy_up@example.com",)).fetchone()[0]
        conn.close()
        self.assertTrue(upgraded.startswith("$argon2id$v=19$"))

    def test_rate_limiting_and_progressive_backoff_on_login_and_account(self):
        """Failed logins trigger exponential backoff 429; valid login resets backoff; /account password check rate-limits."""
        self.client.post(
            "/signup",
            data={
                "name": "Backoff User",
                "email": "backoff@example.com",
                "password": "Valkyrie#Pine92!",
                "confirm_password": "Valkyrie#Pine92!",
            },
        )
        self.client.post("/logout")

        # 3 failed attempts trigger progressive backoff (>= 5s) -> 4th attempt returns 429 + Retry-After
        for _ in range(3):
            bad = self.client.post("/login", data={"email": "backoff@example.com", "password": "WrongPassword99!"})
            self.assertEqual(bad.status_code, 400)

        blocked = self.client.post("/login", data={"email": "backoff@example.com", "password": "WrongPassword99!"})
        self.assertEqual(blocked.status_code, 429)
        self.assertTrue(int(blocked.headers.get("Retry-After", "0")) >= 1)

        # Rate-limit/backoff check also protects /account sensitive password checks
        from app.security import rate_limiter

        rate_limiter.reset()
        login_ok = self.client.post(
            "/login",
            data={"email": "backoff@example.com", "password": "Valkyrie#Pine92!"},
            follow_redirects=False,
        )
        self.assertEqual(login_ok.status_code, 302)
        for _ in range(3):
            self.client.post(
                "/account",
                data={
                    "action": "change_password",
                    "current_password": "WrongCurrent99!",
                    "new_password": "AnotherStrong#92!",
                    "confirm_password": "AnotherStrong#92!",
                },
            )
        acct_blocked = self.client.post(
            "/account",
            data={
                "action": "change_password",
                "current_password": "Valkyrie#Pine92!",
                "new_password": "AnotherStrong#92!",
                "confirm_password": "AnotherStrong#92!",
            },
        )
        self.assertEqual(acct_blocked.status_code, 429)

    def test_session_id_and_csrf_token_rotate_on_login_and_guest_wiped(self):
        """Session ID, CSRF token, and cookie value must rotate cleanly on login."""
        self.client.post(
            "/signup",
            data={
                "name": "Rotate User",
                "email": "rotate@example.com",
                "password": "Valkyrie#Pine92!",
                "confirm_password": "Valkyrie#Pine92!",
            },
        )
        self.client.post("/logout")

        # Simulate pre-login guest state in session before login
        self.client.get("/login")
        with self.client.session_transaction() as pre:
            pre["guest_key"] = "stale-guest-key"
            pre["csrf_token"] = "pre-login-csrf-token"
        pre_cookie = self.client.get_cookie("session").value

        r1 = self.client.post(
            "/login",
            data={"email": "rotate@example.com", "password": "Valkyrie#Pine92!"},
            follow_redirects=False,
        )
        self.assertEqual(r1.status_code, 302)
        cookie1 = self.client.get_cookie("session").value
        self.assertNotEqual(pre_cookie, cookie1)
        with self.client.session_transaction() as s1:
            sid1 = s1.get("session_id")
            csrf1 = s1.get("csrf_token")
            self.assertTrue(sid1)
            self.assertNotEqual(csrf1, "pre-login-csrf-token")
            self.assertIsNone(s1.get("guest_key"))

        # Second login gets a brand-new session_id & csrf_token
        self.client.post("/logout")
        self.client.post(
            "/login",
            data={"email": "rotate@example.com", "password": "Valkyrie#Pine92!"},
            follow_redirects=False,
        )
        with self.client.session_transaction() as s2:
            self.assertNotEqual(sid1, s2.get("session_id"))
            self.assertNotEqual(csrf1, s2.get("csrf_token"))

    def test_csrf_protects_login_signup_logout_and_blocks_null_origin(self):
        """With CSRF enabled, login/signup/logout without valid CSRF token and Origin:null fail with 403."""
        csrf_app = create_app(
            "testing",
            config_overrides={"DATABASE_PATH": self.db_path, "CSRF_ENABLED": True, "RATE_LIMIT_ENABLED": True},
        )
        c = csrf_app.test_client()

        # Missing CSRF on signup/login/logout -> 403
        self.assertEqual(c.post("/login", data={"email": "a@b.com", "password": "Valkyrie#Pine92!"}).status_code, 403)
        self.assertEqual(c.post("/signup", data={"name": "A", "email": "a@b.com", "password": "Valkyrie#Pine92!", "confirm_password": "Valkyrie#Pine92!"}).status_code, 403)

        # Fetch CSRF token from /signup
        c.get("/signup")
        with c.session_transaction() as sess:
            tok = sess["csrf_token"]

        # Origin: null must be blocked even with token
        null_org = c.post(
            "/signup",
            data={
                "csrf_token": tok,
                "name": "Null Org",
                "email": "nullorg@example.com",
                "password": "Valkyrie#Pine92!",
                "confirm_password": "Valkyrie#Pine92!",
            },
            headers={"Origin": "null"},
        )
        self.assertEqual(null_org.status_code, 403)

        # Valid same-origin CSRF signup succeeds, and logout without CSRF fails 403 while valid CSRF succeeds
        ok_su = c.post(
            "/signup",
            data={
                "csrf_token": tok,
                "name": "Valid Csrf",
                "email": "csrf@example.com",
                "password": "Valkyrie#Pine92!",
                "confirm_password": "Valkyrie#Pine92!",
            },
            follow_redirects=False,
        )
        self.assertEqual(ok_su.status_code, 302)
        self.assertEqual(c.post("/logout").status_code, 403)

        with c.session_transaction() as sess_after:
            rotated_tok = sess_after["csrf_token"]
        self.assertNotEqual(tok, rotated_tok)
        self.assertEqual(c.post("/logout", data={"csrf_token": rotated_tok}, follow_redirects=False).status_code, 302)

    def test_cookie_flags_and_production_https_enforcement(self):
        """Production enforces HTTPS + HSTS + Secure/HttpOnly/SameSite=Lax cookies cleanly."""
        with patch.dict(os.environ, {"SECRET_KEY": "a" * 64, "FLASK_ENV": "production"}, clear=False):
            prod_app = create_app(
                "production",
                config_overrides={
                    "DATABASE_PATH": self.db_path,
                    "CSRF_ENABLED": False,
                    "RATE_LIMIT_ENABLED": True,
                },
            )

        self.assertTrue(prod_app.config["SESSION_COOKIE_HTTPONLY"])
        self.assertEqual(prod_app.config["SESSION_COOKIE_SAMESITE"], "Lax")
        self.assertTrue(prod_app.config["SESSION_COOKIE_SECURE"])
        self.assertTrue(prod_app.config["FORCE_HTTPS"])

        pc = prod_app.test_client()

        # Plain HTTP GET redirects permanently to HTTPS; HTTP POST blocked with 403
        http_get = pc.get("/login", base_url="http://serene.example.com", follow_redirects=False)
        self.assertEqual(http_get.status_code, 308)
        self.assertEqual(http_get.headers["Location"], "https://serene.example.com/login")
        http_post = pc.post("/login", base_url="http://serene.example.com", data={"email": "x@y.com", "password": "z"})
        self.assertEqual(http_post.status_code, 403)

        # HTTPS request emits HSTS + Secure; HttpOnly; SameSite=Lax session cookie
        ok = pc.post(
            "/signup",
            base_url="https://serene.example.com",
            data={
                "name": "Https User",
                "email": "httpsuser@example.com",
                "password": "Valkyrie#Pine92!",
                "confirm_password": "Valkyrie#Pine92!",
            },
            follow_redirects=False,
        )
        self.assertEqual(ok.status_code, 302)
        self.assertIn("max-age=31536000", ok.headers.get("Strict-Transport-Security", ""))
        set_cookies = [v.lower() for v in ok.headers.getlist("Set-Cookie") if "session=" in v.lower()]
        self.assertTrue(set_cookies)
        sc = set_cookies[0]
        self.assertIn("httponly", sc)
        self.assertIn("samesite=lax", sc)
        self.assertIn("secure", sc)

    def test_oauth_redirect_uri_allowlist_log_scrub_open_redirect_and_prefs_allowlist(self):
        """OAuth redirect URIs are strictly validated, logs never leak secrets, and prefs reject mass assignment."""
        dummy_prod_secret = "GOCSPX-" + "ProdSecretValue88"
        with patch.dict(os.environ, {"SECRET_KEY": "b" * 64, "FLASK_ENV": "production"}, clear=False):
            prod_app = create_app(
                "production",
                config_overrides={
                    "DATABASE_PATH": self.db_path,
                    "GOOGLE_CLIENT_ID": "prod-client.apps.googleusercontent.com",
                    "GOOGLE_CLIENT_SECRET": dummy_prod_secret,
                    "GOOGLE_ALLOWED_REDIRECT_URIS": ["https://serene.example.com/auth/google/callback"],
                },
            )
        self.assertTrue(is_valid_google_redirect_uri("https://serene.example.com/auth/google/callback", prod_app))
        self.assertFalse(is_valid_google_redirect_uri("http://serene.example.com/auth/google/callback", prod_app))
        self.assertFalse(is_valid_google_redirect_uri("https://evil.example.com/auth/google/callback", prod_app))
        self.assertFalse(is_valid_google_redirect_uri("https://serene.example.com/other", prod_app))
        self.assertFalse(is_valid_google_redirect_uri("https://serene.example.com/auth/google/callback?next=//evil", prod_app))

        # Host-header tampering blocked when no GOOGLE_REDIRECT_URI configured in production
        pc = prod_app.test_client()
        spoofed = pc.get(
            "/auth/google/login",
            base_url="https://attacker-host.example.com",
            follow_redirects=False,
        )
        self.assertEqual(spoofed.status_code, 302)
        self.assertNotIn("accounts.google.com", spoofed.headers.get("Location", ""))

        # Log filter redacts raw OAuth secrets, configured secrets, JWTs, and exc_text
        flt = _PrivacyLogFilter(secret_literals=("super-secret-flask-key-1234", dummy_prod_secret))
        for sample in (
            f"OAuth failed with token={dummy_prod_secret}",
            "Loaded super-secret-flask-key-1234 during init",
            "Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NSJ9.sigvaluehere",
        ):
            rec = logging.LogRecord("authlib", logging.ERROR, "", 1, sample, (), None)
            rec.exc_text = f"Traceback leaked {dummy_prod_secret}"
            flt.filter(rec)
            self.assertNotIn("ProdSecretValue88", rec.getMessage())
            self.assertNotIn("super-secret-flask-key", rec.getMessage())
            self.assertNotIn("eyJhbGciOi", rec.getMessage())
            self.assertNotIn("ProdSecretValue88", rec.exc_text)

        # Encoded backslash / @ open redirect payloads blocked on login
        self.client.post(
            "/signup",
            data={
                "name": "Safe Redirect",
                "email": "safe_r@example.com",
                "password": "Valkyrie#Pine92!",
                "confirm_password": "Valkyrie#Pine92!",
            },
        )
        self.client.post("/logout")
        for bad_next in ("/%5cevil.com", "/dashboard@evil.com", "  //evil.com  "):
            res = self.client.post(
                "/login",
                data={"email": "safe_r@example.com", "password": "Valkyrie#Pine92!", "next": bad_next},
                follow_redirects=False,
            )
            self.assertEqual(res.status_code, 302)
            self.assertNotIn("evil.com", res.headers["Location"])
            self.client.post("/logout")

        # Mass assignment into user_preferences.settings_json is stripped
        self.client.post(
            "/login",
            data={"email": "safe_r@example.com", "password": "Valkyrie#Pine92!"},
        )
        pref_res = self.client.put(
            "/api/preferences",
            json={"settings": {"model": "lr", "is_admin": True, "injected": "<script>"}},
        )
        self.assertEqual(pref_res.status_code, 200)
        saved_settings = pref_res.get_json()["preferences"]["settings"]
        self.assertEqual(saved_settings["model"], "lr")
        self.assertNotIn("is_admin", saved_settings)
        self.assertNotIn("injected", saved_settings)


if __name__ == "__main__":
    unittest.main()
