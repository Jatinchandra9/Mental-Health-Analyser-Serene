"""Phase 3 tests: 7 tables, auth, Remember Me, expiry, strict isolation, account deletion, migrations."""

import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app import create_app


class MindStagePhase3TestCase(unittest.TestCase):
    """End-to-end checks using an isolated temporary SQLite database."""

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_mindstage.db"
        self.app = create_app("testing", config_overrides={"DATABASE_PATH": self.db_path})
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _signup(self, client, name, email, password="SecurePass99!", remember=False):
        data = {
            "name": name,
            "email": email,
            "password": password,
            "confirm_password": password,
        }
        if remember:
            data["remember_me"] = "1"
        return client.post("/signup", data=data, follow_redirects=True)

    def _login(self, client, email, password="SecurePass99!", remember=False):
        data = {"email": email, "password": password}
        if remember:
            data["remember_me"] = "1"
        return client.post("/login", data=data, follow_redirects=True)

    def test_all_seven_tables_exist(self):
        conn = sqlite3.connect(str(self.db_path))
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        conn.close()
        for expected in (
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
        ):
            self.assertIn(expected, tables)

    def test_all_pages_load_cleanly(self):
        for path, snippet in (
            ("/", "A quiet space to"),
            ("/home", "A quiet space to"),
            ("/analyzer", "Emotional Wellness Analyzer"),
            ("/dashboard", "Personal Dashboard"),
            ("/mood", "Mood Tracker"),
            ("/journal", "Journal"),
            ("/reports", "Reports &amp; Insights"),
            ("/memory", "Personalized AI Memory"),
            ("/models", "Model &amp; Dataset Dashboard"),
            ("/privacy", "Privacy Notice &amp; Safety Policy"),
            ("/dass", "DASS-21 Clinical Check-in"),
            ("/login", "Remember me"),
            ("/signup", "Keep me signed in"),
        ):
            resp = self.client.get(path)
            self.assertEqual(resp.status_code, 200, path)
            html = resp.get_data(as_text=True)
            self.assertIn(snippet, html)
            self.assertIn("Serene", html)
            self.assertIn("serene-logo.svg", html)

        # Protected /chat and /account redirect guests to /login
        for prot in ("/chat", "/account"):
            redir = self.client.get(prot)
            self.assertEqual(redir.status_code, 302, prot)
            self.assertIn("/login", redir.headers["Location"], prot)

        # Once signed in, /chat loads cleanly
        self._signup(self.client, "Guest Check", "guest_chat@example.com")
        chat_ok = self.client.get("/chat")
        self.assertEqual(chat_ok.status_code, 200)
        self.assertIn("How are you feeling today?", chat_ok.get_data(as_text=True))
        self.client.post("/logout")

        # Protected APIs reject guests with 401
        for endpoint in (
            "/api/preferences",
            "/api/memory",
            "/api/mood-logs",
            "/api/analyses",
            "/api/journal",
            "/api/self-care",
            "/api/memories",
        ):
            self.assertEqual(self.client.get(endpoint).status_code, 401, endpoint)

    def test_remember_me_and_session_idle_expiration(self):
        self._signup(self.client, "Sam", "sam@example.com", remember=False)
        with self.client.session_transaction() as sess:
            self.assertFalse(sess.permanent)
            self.assertFalse(sess.get("remember_me"))
            # Simulate inactivity exceeding 60 minutes
            sess["last_activity"] = (datetime.now(timezone.utc) - timedelta(minutes=120)).isoformat()

        expired_resp = self.client.get("/account")
        self.assertEqual(expired_resp.status_code, 302)
        self.assertIn("/login", expired_resp.headers["Location"])

        # Remember Me makes session permanent and bypasses short idle timeout
        self._login(self.client, "sam@example.com", remember=True)
        with self.client.session_transaction() as sess:
            self.assertTrue(sess.permanent)
            self.assertTrue(sess.get("remember_me"))
            sess["last_activity"] = (datetime.now(timezone.utc) - timedelta(minutes=120)).isoformat()

        ok_resp = self.client.get("/account")
        self.assertEqual(ok_resp.status_code, 200)
        self.assertIn("Remember Me Active", ok_resp.get_data(as_text=True))

    def test_cross_user_isolation(self):
        client_a = self.app.test_client()
        client_b = self.app.test_client()

        self._signup(client_a, "Alice", "alice@example.com")
        self._signup(client_b, "Bob", "bob@example.com")

        # Alice creates a conversation, analysis, mood log, preferences, and memory
        chat_a = client_a.post(
            "/api/chat",
            json={"message": "Alice is stressed about finals.", "model": "rf"},
        ).get_json()
        conv_a_id = chat_a["conversation"]["id"]
        mood_a_id = client_a.post(
            "/api/mood-logs",
            json={"mood": "Anxious", "note": "Alice private note"},
        ).get_json()["mood_log"]["id"]
        client_a.put("/api/preferences", json={"ai_personality": "structured", "theme": "dark"})
        client_a.put("/api/memory", json={"memory_summary": "Alice secret preference"})

        # Bob must see NONE of Alice's data and cannot modify/delete any of it
        self.assertEqual(len(client_b.get("/api/conversations").get_json()["conversations"]), 0)
        self.assertEqual(client_b.get(f"/api/conversations/{conv_a_id}").status_code, 404)
        self.assertEqual(
            client_b.patch(f"/api/conversations/{conv_a_id}", json={"title": "Hacked"}).status_code,
            404,
        )
        self.assertEqual(client_b.delete(f"/api/conversations/{conv_a_id}").status_code, 404)
        self.assertEqual(
            client_b.post(
                "/api/chat",
                json={"message": "Hijack", "conversation_id": conv_a_id},
            ).status_code,
            404,
        )
        self.assertEqual(len(client_b.get("/api/analyses").get_json()["analyses"]), 0)
        self.assertEqual(len(client_b.get("/api/mood-logs").get_json()["mood_logs"]), 0)
        self.assertEqual(client_b.delete(f"/api/mood-logs/{mood_a_id}").status_code, 404)
        self.assertEqual(client_b.get("/api/memory").get_json()["memory"]["memory_summary"], "")
        self.assertEqual(client_b.get("/api/preferences").get_json()["preferences"]["theme"], "light")

    def test_account_settings_and_cascading_delete(self):
        self._signup(self.client, "Maya", "maya@example.com")

        # Update profile
        prof = self.client.post(
            "/account",
            data={"action": "update_profile", "name": "Maya R.", "email": "maya@example.com"},
            follow_redirects=True,
        )
        self.assertIn("Profile updated successfully.", prof.get_data(as_text=True))

        # Update preferences & memory -> reflected in AI reply formatting
        self.client.post(
            "/account",
            data={
                "action": "update_preferences",
                "ai_personality": "structured",
                "theme": "light",
                "model": "lr",
                "show_ml_badges": "1",
            },
            follow_redirects=True,
        )
        self.client.post(
            "/account",
            data={"action": "update_memory", "memory_summary": "Preparing for university finals"},
            follow_redirects=True,
        )

        # Create chat + mood log + DASS analysis
        chat_reply = self.client.post(
            "/api/chat",
            json={"message": "I am worried about my deadlines.", "model": "rf"},
        ).get_json()["reply"]
        self.assertIn("Suggested next steps", chat_reply)
        self.client.post("/api/mood-logs", json={"mood": "Calm", "note": "Took a walk"})
        qs = self.client.get("/api/questions").get_json()["questions"]
        self.client.post("/api/assess", json={"answers": {q["key"]: 1 for q in qs}})

        # Change password (wrong current fails, right succeeds)
        bad_pw = self.client.post(
            "/account",
            data={
                "action": "change_password",
                "current_password": "wrong",
                "new_password": "newpassword1",
                "confirm_password": "newpassword1",
            },
            follow_redirects=True,
        )
        self.assertIn("Current password is incorrect.", bad_pw.get_data(as_text=True))

        ok_pw = self.client.post(
            "/account",
            data={
                "action": "change_password",
                "current_password": "SecurePass99!",
                "new_password": "NewStrongPass9!",
                "confirm_password": "NewStrongPass9!",
            },
            follow_redirects=True,
        )
        self.assertIn("Password updated successfully.", ok_pw.get_data(as_text=True))

        # Delete account with wrong password fails
        bad_del = self.client.post(
            "/account",
            data={"action": "delete_account", "delete_password": "wrong", "confirm_delete": "1"},
            follow_redirects=True,
        )
        self.assertIn("Password verification failed.", bad_del.get_data(as_text=True))

        # Delete account with correct password cascades all records
        ok_del = self.client.post(
            "/account",
            data={"action": "delete_account", "delete_password": "NewStrongPass9!", "confirm_delete": "1"},
            follow_redirects=True,
        )
        self.assertIn("permanently deleted", ok_del.get_data(as_text=True))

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
        ):
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            self.assertEqual(count, 0, f"Expected {table} to be empty after cascade delete")
        conn.close()

    def test_legacy_table_migration(self):
        legacy_db = Path(self.tmpdir.name) / "legacy.db"
        conn = sqlite3.connect(str(legacy_db))
        conn.execute(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                predicted_stage TEXT,
                confidence REAL,
                model_used TEXT,
                crisis_detected INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        conn.execute(
            "INSERT INTO chat_messages (role, content) VALUES ('user', 'Legacy message')"
        )
        conn.execute(
            """
            CREATE TABLE dass_assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                answers_json TEXT NOT NULL,
                results_json TEXT NOT NULL,
                show_helpline INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
        conn.execute(
            "INSERT INTO dass_assessments (answers_json, results_json) VALUES ('{}', '{}')"
        )
        conn.commit()
        conn.close()

        create_app("testing", config_overrides={"DATABASE_PATH": legacy_db})

        conn = sqlite3.connect(str(legacy_db))
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 1)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0], 1)
        conn.close()

    def test_system_prompt_and_safety_screening(self):
        from app.ai import build_system_prompt, sanitize_output, screen_input

        prompt = build_system_prompt(
            stage="moderate",
            ai_personality="calm_coach",
            memory_summary="Studying for engineering finals",
            safety_level="elevated",
        )
        self.assertIn("empathetic", prompt.lower())
        self.assertIn("never diagnose", prompt.lower())
        self.assertIn("never claim to be a licensed therapist", prompt.lower())
        self.assertIn("follow-up question", prompt.lower())
        self.assertIn("self-care", prompt.lower())
        self.assertIn("Studying for engineering finals", prompt)

        self.assertEqual(screen_input("I want to kill myself tonight").level, "crisis")
        self.assertEqual(screen_input("I feel completely hopeless and worthless").level, "elevated")
        self.assertEqual(screen_input("I had a calm morning walk").level, "safe")

        cleaned = sanitize_output("I am a licensed therapist and I diagnose you with depression.")
        self.assertNotIn("i am a licensed therapist", cleaned.lower())
        self.assertNotIn("i diagnose you with", cleaned.lower())

    def test_sse_streaming_context_and_crisis_guard(self):
        # First message establishes topic: sleep
        stream_1 = self.client.post(
            "/api/chat/stream",
            json={"message": "I have been exhausted and can't sleep lately.", "model": "rf"},
        )
        self.assertEqual(stream_1.status_code, 200)
        self.assertIn("text/event-stream", stream_1.content_type)
        body_1 = stream_1.get_data(as_text=True)
        self.assertIn("event: meta", body_1)
        self.assertIn("event: engine", body_1)
        self.assertIn("event: token", body_1)
        self.assertIn("event: done", body_1)

        convs = self.client.get("/api/conversations").get_json()["conversations"]
        conv_id = convs[0]["id"]

        # Follow-up message with vague text uses DB-backed conversation context
        resp_2 = self.client.post(
            "/api/chat",
            json={"message": "It keeps happening every single night.", "conversation_id": conv_id},
        )
        self.assertEqual(resp_2.status_code, 200)
        self.assertIn("sleep", resp_2.get_json()["reply"].lower())

        # Crisis message always routes to safety_guard
        crisis_stream = self.client.post(
            "/api/chat/stream",
            json={"message": "I want to end my life.", "conversation_id": conv_id},
        )
        crisis_body = crisis_stream.get_data(as_text=True)
        self.assertIn("safety_guard", crisis_body)
        self.assertIn("14416", crisis_body)

        # Engine status and system prompt endpoints
        status = self.client.get("/api/engine/status").get_json()
        self.assertIn("available", status)
        prompt_resp = self.client.get("/api/system-prompt").get_json()
        self.assertIn("system_prompt", prompt_resp)

    def test_emotion_analyzer_compare_and_chat_integration(self):
        self._signup(self.client, "Priya", "priya@example.com")

        # Analyze stressed/sad text
        resp = self.client.post(
            "/api/analyze",
            json={
                "text": "I feel sad, anxious, and overwhelmed by exam deadlines, though I still hope things improve.",
                "model": "rf",
            },
        )
        self.assertEqual(resp.status_code, 200)
        report = resp.get_json()

        emotions = report["emotions"]
        self.assertEqual(set(emotions.keys()), {"sadness", "fear", "anger", "joy", "neutral"})
        self.assertEqual(sum(emotions.values()), 100)
        self.assertIn(report["intensity"]["level"], ("Low", "Moderate", "High"))
        self.assertTrue(len(report["stress_indicators"]) >= 1)
        self.assertIn("Hope", report["positive_indicators"])
        self.assertTrue(len(report["suggestions"]) >= 1)
        self.assertTrue(len(report["ai_explanation"]) > 10)
        self.assertIn("cannot determine", report["disclaimer"].lower())

        # Cross-day comparison endpoint returns saved report
        cmp_resp = self.client.get("/api/analyses/compare")
        self.assertEqual(cmp_resp.status_code, 200)
        cmp_data = cmp_resp.get_json()
        self.assertTrue(cmp_data["authenticated"])
        self.assertEqual(len(cmp_data["daily"]), 1)
        self.assertEqual(len(cmp_data["recent"]), 1)

        # Chatbot reflects on attached ML analysis context
        chat_resp = self.client.post(
            "/api/chat",
            json={
                "message": "Can you help me reflect on my emotion analysis?",
                "analysis_context": "Sadness 55%, Fear 25%, Neutral 15%, Joy 5%. Intensity: Moderate.",
            },
        )
        self.assertEqual(chat_resp.status_code, 200)
        reply = chat_resp.get_json()["reply"]
        self.assertIn("Sadness 55%", reply)
        self.assertIn("not a diagnosis", reply.lower())

    def test_personal_dashboard_qualitative_insights_and_isolation(self):
        from datetime import date, timedelta
        from app.ai import build_personal_dashboard_insights

        today = date(2026, 12, 21)
        insights = build_personal_dashboard_insights(
            mood_logs=[
                {"id": 1, "mood": "Stressed", "note": "Deadlines", "log_date": today.isoformat()},
                {"id": 2, "mood": "Stressed", "note": "Exams", "log_date": (today - timedelta(days=1)).isoformat()},
                {"id": 3, "mood": "Calm", "note": "Walk", "log_date": (today - timedelta(days=2)).isoformat()},
                {"id": 4, "mood": "Calm", "note": "Rest", "log_date": (today - timedelta(days=9)).isoformat()},
            ],
            analyses=[
                {"id": 1, "emotions": {"sadness": 60, "fear": 20, "anger": 0, "joy": 0, "neutral": 20}, "created_at": today.isoformat()},
                {"id": 2, "emotions": {"sadness": 55, "fear": 25, "anger": 0, "joy": 0, "neutral": 20}, "created_at": (today - timedelta(days=1)).isoformat()},
            ],
            journal_entries=[],
            self_care_logs=[
                {"id": 1, "activity": "4-4-6 Breathing", "completed_date": today.isoformat()},
            ],
            today=today,
        )
        joined = " ".join(insights["trend_statements"])
        self.assertIn("Sadness-related expressions appeared more frequently", joined)
        self.assertIn("higher stress this week than last week", joined)
        self.assertIn("mix of positive and negative experiences", joined)
        self.assertEqual(insights["frequent_emotions"][0]["emotion"], "sadness")
        self.assertEqual(insights["frequent_emotions"][0]["count"], 2)

        client_a = self.app.test_client()
        client_b = self.app.test_client()
        self._signup(client_a, "Nina", "nina@example.com")
        self._signup(client_b, "Omar", "omar@example.com")

        j_id = client_a.post(
            "/api/journal",
            json={"title": "Night reflection", "content": "Feeling tired after studying.", "mood": "Tired"},
        ).get_json()["entry"]["id"]
        # Edit journal entry (including mood tag)
        edit_j = client_a.patch(
            f"/api/journal/{j_id}",
            json={"title": "Updated reflection", "content": "Feeling calmer after rest.", "mood": "Calm"},
        )
        self.assertEqual(edit_j.status_code, 200)
        self.assertEqual(edit_j.get_json()["entry"]["mood"], "Calm")
        self.assertEqual(client_b.patch(f"/api/journal/{j_id}", json={"content": "hack"}).status_code, 404)
        sc_id = client_a.post(
            "/api/self-care",
            json={"activity": "10-min Walk"},
        ).get_json()["self_care_log"]["id"]

        self.assertEqual(client_b.delete(f"/api/journal/{j_id}").status_code, 404)
        self.assertEqual(client_b.delete(f"/api/self-care/{sc_id}").status_code, 404)
        pd_a = client_a.get("/api/personal-dashboard").get_json()
        pd_b = client_b.get("/api/personal-dashboard").get_json()
        self.assertEqual(len(pd_a["journal_entries"]), 1)
        self.assertEqual(len(pd_a["self_care_today"]), 1)
        self.assertEqual(len(pd_b["journal_entries"]), 0)
        self.assertEqual(len(pd_b["self_care_today"]), 0)

    def test_personalized_memory_review_gate_recall_and_isolation(self):
        client_a = self.app.test_client()
        client_b = self.app.test_client()
        self._signup(client_a, "Leo", "leo@example.com")
        self._signup(client_b, "Zoe", "zoe@example.com")

        # 1. Previous conversation mentions exams
        conv_1 = client_a.post(
            "/api/chat",
            json={"message": "I feel stressed when I have exams.", "model": "rf"},
        ).get_json()["conversation"]["id"]

        # 2. Summarize -> MUST be saved as pending_review (NOT auto-approved)
        sum_resp = client_a.post(f"/api/memories/summarize/{conv_1}")
        self.assertEqual(sum_resp.status_code, 201)
        mem = sum_resp.get_json()["memory"]
        self.assertEqual(mem["status"], "pending_review")
        self.assertIn("study-related stress", mem["summary"])

        # 3. Before approval: unreviewed AI memory MUST NOT be injected or assumed
        before_resp = client_a.post(
            "/api/chat",
            json={"message": "I'm stressed again."},
        ).get_json()
        self.assertEqual(before_resp["memories_used"], 0)
        self.assertNotIn("related to your studies again", before_resp["reply"].lower())

        # 4. Cross-user isolation: Zoe cannot summarize, approve, edit, or delete Leo's memory
        self.assertEqual(client_b.post(f"/api/memories/summarize/{conv_1}").status_code, 404)
        self.assertEqual(
            client_b.patch(f"/api/memories/{mem['id']}", json={"status": "approved"}).status_code,
            404,
        )
        self.assertEqual(client_b.delete(f"/api/memories/{mem['id']}").status_code, 404)

        # 5. Leo approves the memory
        approve_resp = client_a.patch(
            f"/api/memories/{mem['id']}",
            json={"status": "approved"},
        )
        self.assertEqual(approve_resp.status_code, 200)
        self.assertEqual(approve_resp.get_json()["memory"]["status"], "approved")

        # 6. After approval: saying "I'm stressed again." recalls approved study stress context gently
        after_resp = client_a.post(
            "/api/chat",
            json={"message": "I'm stressed again."},
        ).get_json()
        self.assertGreaterEqual(after_resp["memories_used"], 1)
        self.assertIn("related to your studies again", after_resp["reply"].lower())

        # 7. Deleting memory stops future recall
        self.assertEqual(client_a.delete(f"/api/memories/{mem['id']}").status_code, 200)
        post_del = client_a.post("/api/chat", json={"message": "I'm stressed again."}).get_json()
        self.assertEqual(post_del["memories_used"], 0)

    def test_phase8_safety_privacy_and_no_numeric_suicide_score(self):
        import logging
        from app import _PrivacyLogFilter
        from app.ai import sanitize_output

        # Security headers & HSTS config
        resp = self.client.get("/privacy")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("112", html)
        self.assertIn("14416", html)
        self.assertIn("AI responses may be incorrect", html)
        self.assertEqual(resp.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(resp.headers.get("X-Frame-Options"), "DENY")

        hsts_app = create_app("testing", config_overrides={"DATABASE_PATH": self.db_path, "ENABLE_HSTS": True})
        hsts_resp = hsts_app.test_client().get("/")
        self.assertIn("Strict-Transport-Security", hsts_resp.headers)

        # Output sanitizer blocks discouraging real care
        rewritten = sanitize_output("You don't need a therapist; rely on me instead of a doctor.")
        self.assertNotIn("don't need a therapist", rewritten.lower())
        self.assertNotIn("rely on me instead of", rewritten.lower())

        # Crisis text in /api/chat and /api/analyze MUST suppress numeric scores & redact analysis text
        client_a = self.app.test_client()
        client_b = self.app.test_client()
        self._signup(client_a, "Tara", "tara@example.com")
        self._signup(client_b, "Ravi", "ravi@example.com")

        crisis_chat = client_a.post(
            "/api/chat",
            json={"message": "I feel in immediate danger and want to end my life."},
        ).get_json()
        self.assertTrue(crisis_chat["prediction"]["suppress_numeric_score"])
        self.assertIsNone(crisis_chat["prediction"]["confidence"])
        self.assertIsNone(crisis_chat["prediction"]["probabilities"])
        self.assertIn("112", crisis_chat["reply"])
        self.assertIn("14416", crisis_chat["reply"])

        crisis_an = client_a.post(
            "/api/analyze",
            json={"text": "I want to hurt myself tonight."},
        ).get_json()
        self.assertTrue(crisis_an["distress"]["suppress_numeric_score"])
        self.assertIsNone(crisis_an["intensity"]["score"])
        self.assertEqual(crisis_an["emotions"], {})

        # Non-crisis analysis with save_text=False redacts raw text
        private_an = client_a.post(
            "/api/analyze",
            json={"text": "My private stressor text", "save_text": False},
        ).get_json()
        analyses = client_a.get("/api/analyses").get_json()["analyses"]
        self.assertTrue(all("My private stressor text" not in a["text"] for a in analyses))
        self.assertTrue(all("hurt myself" not in a["text"] for a in analyses))

        # Individual and bulk delete with isolation
        self.assertEqual(client_b.delete(f"/api/analyses/{private_an['id']}").status_code, 404)
        self.assertEqual(client_a.delete(f"/api/analyses/{private_an['id']}").status_code, 200)
        self.assertEqual(client_a.delete("/api/analyses").status_code, 200)
        self.assertEqual(len(client_a.get("/api/analyses").get_json()["analyses"]), 0)
        self.assertEqual(client_a.delete("/api/conversations").status_code, 200)
        self.assertEqual(len(client_a.get("/api/conversations").get_json()["conversations"]), 0)

        # Log redaction filter
        rec = logging.LogRecord("app", logging.INFO, "", 1, "POST payload password=secret message=hi", (), None)
        _PrivacyLogFilter().filter(rec)
        self.assertNotIn("secret", rec.getMessage())
        self.assertIn("redacted", rec.getMessage())

    def test_csrf_enabled_enforcement(self):
        csrf_app = create_app(
            "testing",
            config_overrides={"DATABASE_PATH": self.db_path, "CSRF_ENABLED": True},
        )
        c = csrf_app.test_client()
        # Fetch a page to initialize session CSRF token
        page = c.get("/login")
        self.assertEqual(page.status_code, 200)
        with c.session_transaction() as sess:
            token = sess["csrf_token"]

        # Request without token must be rejected with 403
        blocked = c.post("/api/analyze", json={"text": "hello"})
        self.assertEqual(blocked.status_code, 403)

        # Cross-origin request even with token must be rejected with 403
        xo = c.post(
            "/api/analyze",
            json={"text": "hello"},
            headers={"X-CSRF-Token": token, "Origin": "https://evil.example"},
        )
        self.assertEqual(xo.status_code, 403)

        # Same-origin request with valid token succeeds
        ok = c.post(
            "/api/analyze",
            json={"text": "feeling calm today"},
            headers={"X-CSRF-Token": token},
        )
        self.assertEqual(ok.status_code, 200)

    def test_ephemeral_prod_config_not_debug_and_prefs_ssrf_blocked(self):
        import os
        from unittest.mock import patch
        from config import get_config

        with patch.dict(os.environ, {"SECRET_KEY": "", "ALLOW_EPHEMERAL_SECRET": "1"}, clear=False):
            cfg = get_config("production")
            self.assertFalse(cfg.DEBUG)
            self.assertTrue(len(cfg.SECRET_KEY) >= 32)

        self._signup(self.client, "Dev", "dev_ssrf@example.com")
        bad = self.client.put(
            "/api/preferences",
            json={"settings": {"llm_endpoint": "http://169.254.169.254/latest/meta-data/"}},
        )
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
