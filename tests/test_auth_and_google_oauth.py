"""Tests for session persistence across Home navigation and Google OAuth 2.0 / OIDC login."""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from authlib.integrations.base_client import OAuthError
from flask import redirect

from app import create_app


class _FakeGoogleClient:
    """Minimal mock of Authlib's Google OAuth2 client (no network required)."""

    def __init__(self, *, claims: dict | None = None, error: Exception | None = None) -> None:
        self.claims = claims or {}
        self.error = error
        self.token = None
        self.last_redirect_uri = None

    def authorize_redirect(self, redirect_uri=None, **_kwargs):
        self.last_redirect_uri = redirect_uri
        return redirect("https://accounts.google.com/o/oauth2/v2/auth?state=fake-state")

    def authorize_access_token(self, **_kwargs):
        if self.error is not None:
            raise self.error
        self.token = {"access_token": "fake-access-token", "id_token": "fake-id-token"}
        return {
            "access_token": "fake-access-token",
            "id_token": "fake-id-token",
            "userinfo": self.claims,
        }


class AuthLogoutAndGoogleOAuthTestCase(unittest.TestCase):
    """Covers Home navigation session persistence, DB migration, and all OAuth flows/edge cases."""

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "auth_test.db"
        self.app = create_app(
            "testing",
            config_overrides={
                "DATABASE_PATH": self.db_path,
                "GOOGLE_CLIENT_ID": "test-google-client-id.apps.googleusercontent.com",
                "GOOGLE_CLIENT_SECRET": "test-google-client-secret",
                "RATE_LIMIT_ENABLED": True,
            },
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _signup(self, client, name="Maya", email="maya@example.com", password="StrongPass9!", remember=False):
        data = {"name": name, "email": email, "password": password, "confirm_password": password}
        if remember:
            data["remember_me"] = "1"
        return client.post("/signup", data=data, follow_redirects=False)

    def test_persistent_dev_secret_key_survives_server_restart(self):
        from config import _load_or_create_dev_secret_key

        inst_dir = Path(self.tmpdir.name) / "inst"
        key1 = _load_or_create_dev_secret_key(inst_dir)
        key2 = _load_or_create_dev_secret_key(inst_dir)
        self.assertEqual(key1, key2)
        self.assertTrue(len(key1) >= 64)

        # Simulate two separate Flask app restarts using the persisted local secret key
        app1 = create_app(
            "development",
            config_overrides={
                "SECRET_KEY": key1,
                "DATABASE_PATH": self.db_path,
                "CSRF_ENABLED": False,
                "TESTING": True,
            },
        )
        c1 = app1.test_client()
        su = self._signup(c1, "Restart User", "restart@example.com")
        self.assertEqual(su.status_code, 302)

        # Extract signed session cookie from c1 and replay it against a newly started app instance
        cookie_val = c1.get_cookie("session").value

        app2 = create_app(
            "development",
            config_overrides={
                "SECRET_KEY": _load_or_create_dev_secret_key(inst_dir),
                "DATABASE_PATH": self.db_path,
                "CSRF_ENABLED": False,
                "TESTING": True,
            },
        )
        c2 = app2.test_client()
        c2.set_cookie("session", cookie_val, domain="localhost")

        home_resp = c2.get("/home")
        self.assertEqual(home_resp.status_code, 200)
        self.assertIn("Open Chat", home_resp.get_data(as_text=True))
        self.assertNotIn('href="/login?next=/chat">Sign in</a>', home_resp.get_data(as_text=True))

        root_resp = c2.get("/")
        self.assertEqual(root_resp.status_code, 200)
        self.assertIn('data-authenticated="true"', root_resp.get_data(as_text=True))

    def test_navigation_across_home_and_all_pages_preserves_session(self):
        self._signup(self.client, "Nav User", "nav@example.com", remember=False)
        for path in ("/chat", "/dashboard", "/home", "/", "/analyzer", "/mood", "/journal", "/reports", "/memory", "/dass", "/account", "/privacy", "/home"):
            resp = self.client.get(path, follow_redirects=False)
            self.assertEqual(resp.status_code, 200, path)
            self.assertIn("no-store", resp.headers.get("Cache-Control", ""), path)
            self.assertIn("Cookie", resp.headers.get("Vary", ""), path)
            html = resp.get_data(as_text=True)
            if path == "/home":
                self.assertIn("Open Chat", html)
                self.assertIn("Account settings", html)
            else:
                self.assertIn('data-authenticated="true"', html, path)

        # Explicitly logging out revokes access to protected routes
        self.client.post("/logout")
        self.assertEqual(self.client.get("/chat", follow_redirects=False).status_code, 302)
        guest_home = self.client.get("/home").get_data(as_text=True)
        self.assertIn("Sign in", guest_home)

    def test_legacy_users_table_migration_preserves_accounts(self):
        legacy_db = Path(self.tmpdir.name) / "legacy.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.execute(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        from werkzeug.security import generate_password_hash

        conn.execute(
            "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
            ("Legacy User", "legacy@example.com", generate_password_hash("LegacyPass9!")),
        )
        conn.commit()
        conn.close()

        migrated_app = create_app("testing", config_overrides={"DATABASE_PATH": legacy_db})
        mc = migrated_app.test_client()
        resp = mc.post("/login", data={"email": "legacy@example.com", "password": "LegacyPass9!"}, follow_redirects=False)
        self.assertEqual(resp.status_code, 302)
        self.assertEqual(mc.get("/account").status_code, 200)

    def test_google_button_outside_password_form_and_missing_credentials_graceful(self):
        unconfigured = create_app(
            "testing",
            config_overrides={"DATABASE_PATH": self.db_path, "GOOGLE_CLIENT_ID": "", "GOOGLE_CLIENT_SECRET": ""},
        )
        uc = unconfigured.test_client()
        for page in ("/login", "/signup"):
            html = uc.get(page).get_data(as_text=True)
            self.assertIn("Continue with Google", html)
            self.assertIn('id="googleAuthBtn"', html)
            # Ensure googleAuthBtn is NOT inside a password <form>
            form_body = re.search(r'<form[^>]*class="auth-form"[^>]*>([\s\S]*?)</form>', html).group(1)
            self.assertNotIn("googleAuthBtn", form_body)

        redir = uc.get("/auth/google/login", follow_redirects=True)
        self.assertEqual(redir.status_code, 200)
        self.assertIn("Google Sign-In is not configured yet", redir.get_data(as_text=True))

    def test_google_oauth_case_a_new_user_and_case_b_returning_user(self):
        fake = _FakeGoogleClient(
            claims={
                "iss": "https://accounts.google.com",
                "aud": "test-google-client-id.apps.googleusercontent.com",
                "sub": "google-sub-001",
                "email": "serene.gmail@gmail.com",
                "email_verified": True,
                "name": "Serene Gmail",
                "picture": "https://lh3.googleusercontent.com/a/valid-avatar",
            }
        )
        with patch("app.routes.auth.get_google_client", return_value=fake):
            start = self.client.get("/auth/google/login?remember_me=1", follow_redirects=False)
            self.assertEqual(start.status_code, 302)
            self.assertIn("accounts.google.com", start.headers["Location"])

            cb = self.client.get("/auth/google/callback?code=ok&state=fake", follow_redirects=False)
            self.assertEqual(cb.status_code, 302)
            self.assertTrue(cb.headers["Location"].endswith("/dashboard"))

        # User remains logged in across Home, Dashboard, Chat, Analyzer, Account
        for route in ("/dashboard", "/home", "/", "/chat", "/analyzer", "/account"):
            self.assertEqual(self.client.get(route).status_code, 200, route)
        acct_html = self.client.get("/account").get_data(as_text=True)
        self.assertIn("Linked to your verified Google account", acct_html)
        self.assertIn("Set a Local Password", acct_html)
        self.assertIsNone(fake.token)  # never keep raw tokens lingering on client

        # Log out and verify protected pages blocked
        self.client.post("/logout")
        self.assertEqual(self.client.get("/chat", follow_redirects=False).status_code, 302)

        # Case B: Returning user (even with changed display email, matched strictly by sub)
        fake.claims["email"] = "serene.updated@gmail.com"
        with patch("app.routes.auth.get_google_client", return_value=fake):
            self.client.get("/auth/google/login")
            cb2 = self.client.get("/auth/google/callback?code=ok&state=fake", follow_redirects=False)
            self.assertEqual(cb2.status_code, 302)
            self.assertTrue(cb2.headers["Location"].endswith("/dashboard"))

        conn = sqlite3.connect(str(self.db_path))
        rows = conn.execute("SELECT id, email, google_sub, auth_provider, password_hash FROM users").fetchall()
        conn.close()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2], "google-sub-001")
        self.assertEqual(rows[0][3], "google")
        self.assertEqual(rows[0][4], "")

    def test_google_oauth_case_c_existing_email_password_requires_verification(self):
        self._signup(self.client, "Local Owner", "owner@gmail.com", password="AmberVault#99!")
        self.client.post("/logout")

        fake = _FakeGoogleClient(
            claims={
                "iss": "accounts.google.com",
                "aud": "test-google-client-id.apps.googleusercontent.com",
                "sub": "google-sub-owner",
                "email": "owner@gmail.com",
                "email_verified": True,
                "name": "Spoofer Or Owner",
            }
        )
        with patch("app.routes.auth.get_google_client", return_value=fake):
            self.client.get("/auth/google/login")
            cb = self.client.get("/auth/google/callback?code=ok&state=fake", follow_redirects=False)
            self.assertEqual(cb.status_code, 302)
            self.assertTrue(cb.headers["Location"].endswith("/auth/google/link"))

        # Must NOT be signed in yet before confirming password
        self.assertEqual(self.client.get("/chat", follow_redirects=False).status_code, 302)

        # Wrong password rejected
        bad = self.client.post("/auth/google/link", data={"password": "WrongPassword1!"})
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(self.client.get("/chat", follow_redirects=False).status_code, 302)

        # Correct password links Google and authenticates
        ok = self.client.post("/auth/google/link", data={"password": "AmberVault#99!"}, follow_redirects=False)
        self.assertEqual(ok.status_code, 302)
        self.assertTrue(ok.headers["Location"].endswith("/dashboard"))
        self.assertEqual(self.client.get("/chat").status_code, 200)

        # Password login STILL works afterwards
        self.client.post("/logout")
        pw_login = self.client.post(
            "/login",
            data={"email": "owner@gmail.com", "password": "AmberVault#99!"},
            follow_redirects=False,
        )
        self.assertEqual(pw_login.status_code, 302)

    def test_google_account_link_and_unlink_from_settings_and_edge_cases(self):
        # Authenticated local user links and unlinks Google via /account
        self._signup(self.client, "Settings User", "settings@gmail.com", password="HarborLantern#99!")
        fake = _FakeGoogleClient(
            claims={
                "iss": "https://accounts.google.com",
                "aud": "test-google-client-id.apps.googleusercontent.com",
                "sub": "sub-settings",
                "email": "settings@gmail.com",
                "email_verified": True,
                "picture": "https://evil.site/bad.png",
            }
        )
        with patch("app.routes.auth.get_google_client", return_value=fake):
            self.client.get("/auth/google/login?intent=link")
            cb = self.client.get("/auth/google/callback?code=ok&state=fake", follow_redirects=True)
            self.assertEqual(cb.status_code, 200)
            self.assertIn("Google Sign-In has been linked", cb.get_data(as_text=True))

        # Untrusted avatar host sanitized away
        conn = sqlite3.connect(str(self.db_path))
        row = conn.execute("SELECT google_sub, avatar_url, auth_provider FROM users WHERE email = ?", ("settings@gmail.com",)).fetchone()
        conn.close()
        self.assertEqual(row[0], "sub-settings")
        self.assertEqual(row[1], "")
        self.assertEqual(row[2], "local+google")

        # Unlink works because user has a local password
        un = self.client.post("/account", data={"action": "unlink_google"}, follow_redirects=True)
        self.assertIn("Google Sign-In disconnected", un.get_data(as_text=True))
        self.client.post("/logout")

        # Edge cases: denied authorization, invalid state (OAuthError), unverified email, wrong iss/aud, open redirect
        with patch("app.routes.auth.get_google_client", return_value=fake):
            self.client.get("/auth/google/login?next=https://evil.com/phish")
            with self.client.session_transaction() as sess:
                self.assertEqual(sess["google_oauth_context"]["next"], "")

            denied = self.client.get("/auth/google/callback?error=access_denied", follow_redirects=True)
            self.assertIn("cancelled", denied.get_data(as_text=True))

            fake.error = OAuthError(error="mismatching_state", description="bad state")
            bad_state = self.client.get("/auth/google/callback?code=x&state=tampered", follow_redirects=True)
            self.assertIn("verification failed", bad_state.get_data(as_text=True))
            fake.error = None

            # Unverified Google email rejected
            fake.claims = {
                "iss": "https://accounts.google.com",
                "aud": "test-google-client-id.apps.googleusercontent.com",
                "sub": "sub-unverified",
                "email": "unverified@gmail.com",
                "email_verified": False,
            }
            unver = self.client.get("/auth/google/callback?code=ok&state=fake", follow_redirects=True)
            self.assertIn("must be verified", unver.get_data(as_text=True))

            # Wrong issuer rejected
            fake.claims["email_verified"] = True
            fake.claims["iss"] = "https://rogue-issuer.example"
            bad_iss = self.client.get("/auth/google/callback?code=ok&state=fake", follow_redirects=True)
            self.assertIn("issuer check failed", bad_iss.get_data(as_text=True))

    def test_google_only_user_can_set_password_and_delete_account(self):
        fake = _FakeGoogleClient(
            claims={
                "iss": "https://accounts.google.com",
                "aud": "test-google-client-id.apps.googleusercontent.com",
                "sub": "sub-del",
                "email": "gdelete@gmail.com",
                "email_verified": True,
                "name": "Google Delete",
            }
        )
        with patch("app.routes.auth.get_google_client", return_value=fake):
            self.client.get("/auth/google/login")
            self.client.get("/auth/google/callback?code=ok&state=fake")

        # Cannot delete without typing DELETE
        fail_del = self.client.post(
            "/account",
            data={"action": "delete_account", "confirm_delete": "1", "delete_confirm_phrase": "NOPE"},
            follow_redirects=True,
        )
        self.assertIn("Please type", fail_del.get_data(as_text=True))

        # Deleting with DELETE removes account cleanly
        ok_del = self.client.post(
            "/account",
            data={"action": "delete_account", "confirm_delete": "1", "delete_confirm_phrase": "DELETE"},
            follow_redirects=False,
        )
        self.assertEqual(ok_del.status_code, 302)
        conn = sqlite3.connect(str(self.db_path))
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0], 0)
        conn.close()

    def test_authlib_real_state_csrf_rejection_expired_link_and_naive_timestamp(self):
        # 1. Real Authlib state check rejects forged/missing OAuth state without network calls
        cb_bad = self.client.get("/auth/google/callback?code=fake&state=forged-csrf-state", follow_redirects=True)
        self.assertEqual(cb_bad.status_code, 200)
        self.assertIn("verification failed", cb_bad.get_data(as_text=True))
        self.assertEqual(self.client.get("/chat", follow_redirects=False).status_code, 302)

        # 2. Expired pending_google_link clears cleanly without authenticating
        with self.client.session_transaction() as sess:
            sess["pending_google_link"] = {
                "user_id": 999,
                "google_sub": "sub-exp",
                "email": "exp@gmail.com",
                "expires_at": (datetime.now(timezone.utc) - timedelta(minutes=20)).isoformat(),
            }
        exp_resp = self.client.get("/auth/google/link", follow_redirects=True)
        self.assertIn("expired", exp_resp.get_data(as_text=True))

        # 3. Naive ISO last_activity timestamp never crashes (no 500 error)
        self._signup(self.client, "TZ User", "tz@example.com")
        with self.client.session_transaction() as sess:
            sess["last_activity"] = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
        home_ok = self.client.get("/home")
        self.assertEqual(home_ok.status_code, 200)
        self.assertIn("Open Chat", home_ok.get_data(as_text=True))

    def test_expired_session_on_saved_chat_returns_401_and_loads_fast_offline(self):
        self._signup(self.client, "History User", "hist@example.com", remember=False)
        chat_res = self.client.post("/api/chat", json={"message": "hello there"})
        self.assertEqual(chat_res.status_code, 200)
        cid = chat_res.get_json()["conversation"]["id"]

        # Opening a valid saved conversation must succeed cleanly with messages & checkin
        ok_open = self.client.get(f"/api/conversations/{cid}")
        self.assertEqual(ok_open.status_code, 200)
        self.assertEqual(ok_open.get_json()["conversation"]["id"], cid)
        self.assertGreaterEqual(len(ok_open.get_json()["messages"]), 2)

        # Simulate idle session expiration (> SESSION_IDLE_MINUTES) -> 401 auth_required (NOT 404!)
        with self.client.session_transaction() as sess:
            sess["last_activity"] = (datetime.now(timezone.utc) - timedelta(minutes=120)).isoformat()

        exp_open = self.client.get(f"/api/conversations/{cid}")
        self.assertEqual(exp_open.status_code, 401)
        self.assertTrue(exp_open.get_json().get("auth_required"))

        # Subsequent stale-client request after session.clear() also gets 401 rather than 404
        exp_open2 = self.client.get(f"/api/conversations/{cid}", headers={"X-Authenticated-Client": "1"})
        self.assertEqual(exp_open2.status_code, 401)
        self.assertTrue(exp_open2.get_json().get("auth_required"))

        sess_status = self.client.get("/api/session")
        self.assertEqual(sess_status.status_code, 200)
        self.assertFalse(sess_status.get_json()["authenticated"])


if __name__ == "__main__":
    unittest.main()
