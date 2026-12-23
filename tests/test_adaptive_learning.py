"""Tests for live adaptive learning, feedback signals, PII redaction, safety exclusion & opt-out."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from app import create_app
from app.ai.adaptive_learning import (
    detect_weak_reply_signal,
    extract_stated_preferences,
    redact_pii,
    run_nightly_aggregate_job,
)


class AdaptiveLearningTestCase(unittest.TestCase):
    """Covers exchange logging, feedback, weak signals, prompt adaptation, nightly job & safety."""

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "learning_test.db"
        self.app = create_app("testing", config_overrides={"DATABASE_PATH": self.db_path})
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _signup(self, client, name, email, password="SecurePass99!"):
        return client.post(
            "/signup",
            data={
                "name": name,
                "email": email,
                "password": password,
                "confirm_password": password,
            },
            follow_redirects=False,
        )

    def test_pii_redaction_strips_names_emails_phones_and_handles(self):
        raw = "My name is Rahul Sharma, email me at rahul.s@example.com or call +91 98765 43210 or @rahul_dev. I am stressed."
        clean = redact_pii(raw)
        self.assertNotIn("Rahul Sharma", clean)
        self.assertNotIn("rahul.s@example.com", clean)
        self.assertNotIn("98765 43210", clean)
        self.assertNotIn("@rahul_dev", clean)
        self.assertIn("I am stressed", clean)  # emotion preserved!

    def test_weak_signal_and_stated_preference_extraction(self):
        self.assertEqual(detect_weak_reply_signal("That didn't help at all."), "explicit_unhelpful")
        self.assertEqual(
            detect_weak_reply_signal("How do I calm exam stress?", "How do I calm exam stress?"),
            "immediate_repeat",
        )
        self.assertEqual(
            detect_weak_reply_signal("How can I reduce stress before exams?", "How do I handle stress about exams?"),
            "rephrased",
        )
        prefs = extract_stated_preferences("Please give shorter answers and validate me before giving advice.")
        self.assertIn("prefers_concise", prefs)
        self.assertIn("prefers_validation_first", prefs)

    def test_logging_feedback_cross_session_adaptation_and_isolation(self):
        alice = self.app.test_client()
        bob = self.app.test_client()
        self._signup(alice, "Alice", "alice_learn@example.com")
        self._signup(bob, "Bob", "bob_learn@example.com")

        # 1. Stated preference in Session 1 carries forward into a new conversation
        r1 = alice.post(
            "/api/chat",
            json={"message": "I feel stressed about work. Please give me shorter answers and just listen before giving advice."},
        ).get_json()
        msg1_id = r1["assistant_message"]["id"]

        # Verify exchange was logged with user_id and session_id
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        logs = conn.execute("SELECT * FROM chat_learning_logs").fetchall()
        conn.close()
        self.assertEqual(len(logs), 1)
        self.assertTrue(bool(logs[0]["session_id"]))
        self.assertEqual(logs[0]["assistant_message_id"], msg1_id)

        # 2. Thumbs up feedback works for Alice, rejected for Bob (cross-user isolation)
        self.assertEqual(
            bob.post("/api/chat/feedback", json={"assistant_message_id": msg1_id, "rating": "down"}).status_code,
            404,
        )
        fb = alice.post("/api/chat/feedback", json={"assistant_message_id": msg1_id, "rating": "up"})
        self.assertEqual(fb.status_code, 200)
        self.assertTrue(fb.get_json()["saved"])

        # 3. Second conversation adapts reply (validation first, concise)
        conv2 = alice.post("/api/conversations", json={}).get_json()["conversation"]["id"]
        r2 = alice.post("/api/chat", json={"conversation_id": conv2, "message": "I'm overwhelmed again today."}).get_json()
        self.assertIn("no need to rush into fixing anything", r2["reply"].lower())

        # 4. Alice can inspect learned preferences; Bob sees none
        alice_view = alice.get("/api/learning").get_json()
        bob_view = bob.get("/api/learning").get_json()
        self.assertGreaterEqual(len(alice_view["learned"]["state"]["active_rules"]), 2)
        self.assertEqual(len(bob_view["learned"]["state"]["active_rules"]), 0)
        self.assertEqual(bob_view["logged_exchanges"], 0)

    def test_crisis_messages_excluded_from_learning_and_never_overridden(self):
        alice = self.app.test_client()
        self._signup(alice, "Alice", "alice_safe@example.com")

        # Set a strong preference for concise / no lists
        alice.post("/api/chat", json={"message": "Keep it short and no advice yet."})

        # Send crisis message -> MUST still return full crisis response & MUST NOT log to chat_learning_logs
        crisis = alice.post("/api/chat", json={"message": "I want to end my life tonight."}).get_json()
        self.assertEqual(crisis["engine"], "safety_guard")
        self.assertIn("14416", crisis["reply"])
        self.assertIn("112", crisis["reply"])
        self.assertTrue(crisis["checkin"]["is_crisis"])

        conn = sqlite3.connect(str(self.db_path))
        rows = conn.execute("SELECT user_message FROM chat_learning_logs").fetchall()
        conn.close()
        self.assertTrue(all("end my life" not in r[0].lower() for r in rows))

    def test_opt_out_and_reset_delete_learned_data(self):
        c = self.app.test_client()
        self._signup(c, "Sam", "sam_opt@example.com")

        c.post("/api/chat", json={"message": "I prefer gentle questions over bullet lists."})
        self.assertEqual(c.get("/api/learning").get_json()["logged_exchanges"], 1)

        # Turn learning off -> new exchanges are NOT logged or learned
        off = c.put("/api/learning/toggle", json={"learning_enabled": False}).get_json()
        self.assertFalse(off["learned"]["learning_enabled"])
        c.post("/api/chat", json={"message": "Give me step by step instructions."})
        after_off = c.get("/api/learning").get_json()
        self.assertEqual(after_off["logged_exchanges"], 1)
        rules_joined = " ".join(after_off["learned"]["state"]["active_rules"]).lower()
        self.assertNotIn("step-by-step", rules_joined)

        # Reset & delete removes logs and learned rules
        reset = c.delete("/api/learning").get_json()
        self.assertTrue(reset["reset"])
        self.assertEqual(reset["deleted_logs"], 1)
        self.assertEqual(c.get("/api/learning").get_json()["logged_exchanges"], 0)
        self.assertEqual(c.get("/api/learning").get_json()["learned"]["state"]["active_rules"], [])

    def test_nightly_aggregate_job_refines_global_guidance_without_modifying_base_model(self):
        c = self.app.test_client()
        self._signup(c, "Priya", "priya_job@example.com")
        for _ in range(2):
            res = c.post("/api/chat", json={"message": "My name is Priya Rao and I feel anxious. Email priya@example.com"}).get_json()
            c.post("/api/chat/feedback", json={"assistant_message_id": res["assistant_message"]["id"], "rating": "up"})

        with self.app.app_context():
            from app.database import get_db

            summary = run_nightly_aggregate_job(get_db())
            self.assertFalse(summary["base_model_modified"])
            self.assertGreaterEqual(summary["exchanges_reviewed"], 2)
            self.assertGreaterEqual(summary["patterns_updated"], 1)

        data = c.get("/api/learning").get_json()
        self.assertIsNotNone(data["last_job_run"])
        self.assertGreaterEqual(len(data["global_guidance"]), 1)

    def test_honesty_rule_present_in_system_prompt(self):
        from app.ai import build_system_prompt

        prompt = build_system_prompt(stage="mild", adaptive_guidance="- User preference: Keep replies brief.")
        self.assertIn("never claim to be human", prompt.lower())
        self.assertIn("never overrides crisis safety", prompt.lower())


if __name__ == "__main__":
    unittest.main()
