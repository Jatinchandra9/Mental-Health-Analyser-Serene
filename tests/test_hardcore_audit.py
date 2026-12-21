"""Hardcore full-project QA suite: auth-bypass, XSS, SQLi, fuzzing, CSRF, rate-limit, concurrency."""

import concurrent.futures
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path

from app import create_app


class HardcoreProjectAuditTestCase(unittest.TestCase):
    """Comprehensive stress, security, link, and flow checks across the entire Serene app."""

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "hardcore.db"
        self.app = create_app(
            "testing",
            config_overrides={"DATABASE_PATH": self.db_path, "RATE_LIMIT_ENABLED": True},
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _signup(self, client, name, email, password="StrongPass9!", next_url=None):
        data = {"name": name, "email": email, "password": password, "confirm_password": password}
        if next_url:
            data["next"] = next_url
        return client.post("/signup", data=data, follow_redirects=False)

    def test_no_chat_login_bypass_via_logo_or_new_chat_or_direct_url(self):
        # Reproduce exact user-reported glitch path:
        # 1. Start at / (Home) -> click Sign in (/login?next=/chat)
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn('/login?next=/chat', home.get_data(as_text=True))

        login_page = self.client.get("/login?next=/chat")
        self.assertEqual(login_page.status_code, 200)
        html = login_page.get_data(as_text=True)

        # 2. Upper-left Serene logo link MUST NOT point to /chat!
        brand_match = re.search(r'<a[^>]*href="([^"]+)"[^>]*class="brand"', html)
        self.assertIsNotNone(brand_match)
        self.assertEqual(brand_match.group(1), "/")

        # 3. "+ New Chat" button MUST link to /login?next=/chat when logged out!
        nc_match = re.search(r'href="([^"]+)"[^>]*id="newChatBtn"', html)
        self.assertIsNotNone(nc_match)
        self.assertIn("/login", nc_match.group(1))
        self.assertIn("next=/chat", nc_match.group(1))

        # 4. Clicking signup from /login?next=/chat preserves next=/chat
        self.assertIn('/signup?next=/chat', html)

        # 5. Direct /chat access when logged out MUST redirect to /login?next=/chat
        chat_resp = self.client.get("/chat", follow_redirects=False)
        self.assertEqual(chat_resp.status_code, 302)
        self.assertIn("/login?next=/chat", chat_resp.headers["Location"])

        # 6. Error page back link MUST NOT bypass login into /chat
        nf = self.client.get("/definitely-does-not-exist")
        self.assertEqual(nf.status_code, 404)
        self.assertNotIn('href="/chat"', nf.get_data(as_text=True))

        # 7. After signup with next=/chat, redirects straight to /chat and loads 200
        su = self._signup(self.client, "Flow User", "flow@example.com", next_url="/chat")
        self.assertEqual(su.status_code, 302)
        self.assertTrue(su.headers["Location"].endswith("/chat"))
        self.assertEqual(self.client.get("/chat").status_code, 200)

    def test_open_redirect_attempts_blocked(self):
        self._signup(self.client, "Redir User", "redir@example.com")
        self.client.post("/logout")
        for evil in ("//evil.com", "https://evil.com", "/\\evil.com", "javascript:alert(1)"):
            resp = self.client.post(
                "/login",
                data={"email": "redir@example.com", "password": "StrongPass9!", "next": evil},
                follow_redirects=False,
            )
            self.assertEqual(resp.status_code, 302, evil)
            self.assertNotIn("evil", resp.headers["Location"].lower(), evil)
            self.assertNotIn("javascript", resp.headers["Location"].lower(), evil)
            self.client.post("/logout")

    def test_no_store_headers_prevent_back_button_cache(self):
        for route in ("/chat", "/account", "/dashboard", "/mood", "/journal", "/reports", "/memory", "/login", "/signup"):
            resp = self.client.get(route)
            self.assertIn("no-store", resp.headers.get("Cache-Control", ""), route)

    def test_account_delete_redirects_home_and_cascades_all_tables(self):
        self._signup(self.client, "Del User", "deluser@example.com")
        r = self.client.post("/api/chat", json={"message": "Testing delete cascade."}).get_json()
        self.client.post("/api/chat/feedback", json={"assistant_message_id": r["assistant_message"]["id"], "rating": "up"})
        self.client.post("/api/mood-logs", json={"mood": "Calm", "note": "Good"})
        self.client.post("/api/journal", json={"title": "T", "content": "Body", "mood": "Calm"})
        self.client.post("/api/self-care", json={"activity": "Walk"})

        del_resp = self.client.post(
            "/account",
            data={"action": "delete_account", "delete_password": "StrongPass9!", "confirm_delete": "1"},
            follow_redirects=False,
        )
        self.assertEqual(del_resp.status_code, 302)
        self.assertTrue(del_resp.headers["Location"].endswith("/home"))
        self.assertEqual(self.client.get("/home").status_code, 200)

        conn = sqlite3.connect(str(self.db_path))
        for table in (
            "users",
            "conversations",
            "messages",
            "analyses",
            "mood_logs",
            "user_preferences",
            "memory",
            "journal_entries",
            "self_care_logs",
            "conversation_memories",
            "chat_learning_logs",
            "learned_preferences",
        ):
            self.assertEqual(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0, table)
        conn.close()

    def test_xss_sqli_and_malformed_json_fuzzing(self):
        xss = "<script>alert('xss')</script>"
        self._signup(self.client, xss, "xss@example.com")

        # Profile name escaped in sidebar HTML
        chat_html = self.client.get("/chat").get_data(as_text=True)
        self.assertNotIn("<script>alert('xss')</script>", chat_html)
        self.assertIn("&lt;script&gt;", chat_html)

        # Malformed / wrong-type / oversized payloads never return 500
        for endpoint in ("/api/chat", "/api/chat/stream", "/api/analyze", "/api/assess", "/api/mood-logs", "/api/journal", "/api/chat/feedback"):
            for bad_body in (None, "[]", '"hello"', "123", "{bad-json", '{"message": 999, "text": 999, "answers": []}'):
                resp = self.client.post(endpoint, data=bad_body, content_type="application/json")
                self.assertLess(resp.status_code, 500, f"{endpoint} failed on {bad_body}")

        # Oversized chat message rejected with 400
        huge = self.client.post("/api/chat", json={"message": "x" * 10000})
        self.assertEqual(huge.status_code, 400)

        # SQLi payloads fail safely on fresh unauthenticated client
        anon = self.app.test_client()
        for sqli in ("' OR '1'='1", "admin'--", "1; DROP TABLE users;"):
            r = anon.post("/login", data={"email": sqli, "password": sqli})
            self.assertEqual(r.status_code, 400, sqli)

        # Nonexistent/negative IDs return 404 (not 500)
        for path in ("/api/conversations/999999", "/api/analyses/999999", "/api/journal/999999", "/api/memories/999999"):
            self.assertEqual(self.client.delete(path).status_code, 404, path)

    def test_brute_force_login_rate_limited(self):
        self._signup(self.client, "RL User", "rl@example.com")
        self.client.post("/logout")
        statuses = [
            self.client.post("/login", data={"email": "rl@example.com", "password": "wrong"}).status_code
            for _ in range(12)
        ]
        self.assertIn(429, statuses)

    def test_all_static_assets_load_with_nonzero_bytes(self):
        for asset in (
            "/static/images/serene-logo.svg",
            "/static/images/serene-hero.jpg",
            "/static/css/theme.css",
            "/static/css/styles.css",
            "/static/css/landing.css",
            "/static/js/theme-init.js",
            "/static/js/app.js",
        ):
            r = self.client.get(asset)
            self.assertEqual(r.status_code, 200, asset)
            self.assertGreater(len(r.data), 100, asset)

    def test_concurrent_multi_user_isolation_and_no_db_locks(self):
        def worker(idx: int):
            c = self.app.test_client()
            email = f"conc_{idx}@example.com"
            su = c.post(
                "/signup",
                data={"name": f"User {idx}", "email": email, "password": "StrongPass9!", "confirm_password": "StrongPass9!"},
            )
            assert su.status_code in (200, 302), su.status_code
            chat = c.post("/api/chat", json={"message": f"User {idx} feeling stressed about deadlines."})
            assert chat.status_code == 200, chat.status_code
            msg_id = chat.get_json()["assistant_message"]["id"]
            fb = c.post("/api/chat/feedback", json={"assistant_message_id": msg_id, "rating": "up"})
            assert fb.status_code == 200, fb.status_code
            convs = c.get("/api/conversations").get_json()["conversations"]
            assert len(convs) == 1, f"Expected 1 conv for user {idx}, got {len(convs)}"
            return convs[0]["id"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            conv_ids = list(ex.map(worker, range(5)))
        self.assertEqual(len(set(conv_ids)), 5)


if __name__ == "__main__":
    unittest.main()
