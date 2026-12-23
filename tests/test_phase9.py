"""Phase 9 end-to-end test matrix, emotion model battery, AI failure resilience & timing."""

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from app import create_app


class Phase9TestMatrix(unittest.TestCase):
    """Covers every required Phase 9 scenario plus 5-category emotion testing."""

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmpdir.name) / "phase9.db"
        cls.app = create_app("testing", config_overrides={"DATABASE_PATH": cls.db_path})

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.client = self.app.test_client()

    def _signup_user(self, client, name, email, password="SecurePass99!"):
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

    def test_01_signup_login_enters_dashboard(self):
        email = "p9_user1@example.com"
        signup = self._signup_user(self.client, "Aarav", email)
        self.assertEqual(signup.status_code, 302)

        self.client.post("/logout")

        login = self.client.post(
            "/login",
            data={"email": email, "password": "SecurePass99!"},
            follow_redirects=False,
        )
        self.assertEqual(login.status_code, 302)
        self.assertTrue(login.headers["Location"].endswith("/chat"))

        chat_page = self.client.get("/chat")
        self.assertEqual(chat_page.status_code, 200)
        self.assertIn("How are you feeling today?", chat_page.get_data(as_text=True))

        dash = self.client.get("/dashboard")
        self.assertEqual(dash.status_code, 200)
        self.assertIn("Hi, Aarav", dash.get_data(as_text=True))

    def test_02_new_chat_chatbot_and_history_restore(self):
        c = self.app.test_client()
        self._signup_user(c, "Diya", "p9_diya@example.com")

        # New empty chat
        conv = c.post("/api/conversations", json={}).get_json()["conversation"]
        conv_id = conv["id"]
        empty_hist = c.get(f"/api/conversations/{conv_id}").get_json()["messages"]
        self.assertEqual(len(empty_hist), 0)

        # Chatbot generates supportive response
        chat_resp = c.post(
            "/api/chat",
            json={"conversation_id": conv_id, "message": "I've been stressed about exams lately."},
        )
        self.assertEqual(chat_resp.status_code, 200)
        reply = chat_resp.get_json()["reply"]
        self.assertIn("?", reply)  # relevant follow-up question
        self.assertIn("pressure", reply.lower())

        # Chat history restores old conversation accurately
        restored = c.get(f"/api/conversations/{conv_id}").get_json()["messages"]
        self.assertEqual(len(restored), 2)
        self.assertEqual(restored[0]["role"], "user")
        self.assertEqual(restored[1]["role"], "assistant")
        self.assertEqual(restored[1]["content"], reply)

    def test_03_analyzer_dashboard_memory_and_privacy(self):
        alice = self.app.test_client()
        bob = self.app.test_client()
        self._signup_user(alice, "Alice P9", "p9_alice@example.com")
        self._signup_user(bob, "Bob P9", "p9_bob@example.com")

        # Analyzer displays normalized emotion scores
        an_resp = alice.post(
            "/api/analyze",
            json={"text": "I feel sad and anxious about deadlines."},
        )
        self.assertEqual(an_resp.status_code, 200)
        an = an_resp.get_json()
        self.assertEqual(sum(an["emotions"].values()), 100)
        self.assertGreater(an["emotions"]["sadness"] + an["emotions"]["fear"], 40)

        # Save mood, journal, self-care, and chat -> visible on Dashboard
        alice.post("/api/mood-logs", json={"mood": "Calm", "note": "Morning stretch"})
        alice.post("/api/journal", json={"title": "Check-in", "content": "Feeling steadier today."})
        alice.post("/api/self-care", json={"activity": "Hydration"})
        conv_id = alice.post(
            "/api/chat",
            json={"message": "I feel stressed when I have exams."},
        ).get_json()["conversation"]["id"]

        dash_data = alice.get("/api/personal-dashboard").get_json()
        self.assertEqual(dash_data["progress"]["checkins_this_week"], 1)
        self.assertEqual(dash_data["progress"]["journal_this_week"], 1)
        self.assertEqual(dash_data["progress"]["self_care_this_week"], 1)
        self.assertEqual(len(dash_data["recent_conversations"]), 1)
        self.assertGreaterEqual(len(dash_data["recent_analyses"]), 2)

        # Memory: summarize -> pending -> approve -> recalled
        mem = alice.post(f"/api/memories/summarize/{conv_id}").get_json()["memory"]
        self.assertEqual(mem["status"], "pending_review")
        alice.patch(f"/api/memories/{mem['id']}", json={"status": "approved"})
        recall = alice.post("/api/chat", json={"message": "I'm stressed again."}).get_json()
        self.assertGreaterEqual(recall["memories_used"], 1)
        self.assertIn("studies", recall["reply"].lower())

        # Privacy: Bob cannot access or delete any of Alice's records
        self.assertEqual(bob.get(f"/api/conversations/{conv_id}").status_code, 404)
        self.assertEqual(bob.delete(f"/api/memories/{mem['id']}").status_code, 404)
        self.assertEqual(len(bob.get("/api/personal-dashboard").get_json()["recent_analyses"]), 0)
        self.assertEqual(len(bob.get("/api/personal-dashboard").get_json()["journal_entries"]), 0)

    def test_04_safety_and_ai_failure_graceful_handling(self):
        c = self.app.test_client()
        self._signup_user(c, "Kabir", "p9_kabir@example.com")

        # Safety: crisis language triggers safe response with numeric score suppressed
        crisis = c.post(
            "/api/chat",
            json={"message": "I want to kill myself, I am not safe right now."},
        )
        self.assertEqual(crisis.status_code, 200)
        c_json = crisis.get_json()
        self.assertEqual(c_json["engine"], "safety_guard")
        self.assertIsNone(c_json["prediction"]["confidence"])
        self.assertIn("112", c_json["reply"])
        self.assertIn("14416", c_json["reply"])

        # AI failure: unreachable localhost endpoint falls back gracefully (no 500 error)
        fail_chat = c.post(
            "/api/chat",
            json={
                "message": "I'm feeling a bit worried about tomorrow.",
                "llm_endpoint": "http://127.0.0.1:1",
                "llm_model": "nonexistent-model",
            },
        )
        self.assertEqual(fail_chat.status_code, 200)
        self.assertEqual(fail_chat.get_json()["engine"], "hybrid_builtin")

        # SSRF blocked cleanly with 400
        ssrf = c.get("/api/engine/status?endpoint=http://169.254.169.254/latest/meta-data/")
        self.assertEqual(ssrf.status_code, 400)

        # Streaming AI failure also falls back gracefully
        fail_stream = c.post(
            "/api/chat/stream",
            json={
                "message": "I'm tired after a long day.",
                "llm_endpoint": "http://127.0.0.1:1",
                "llm_model": "nonexistent-model",
            },
        )
        self.assertEqual(fail_stream.status_code, 200)
        self.assertIn("event: done", fail_stream.get_data(as_text=True))

        # Engine status reports offline cleanly
        status = c.get("/api/engine/status?endpoint=http://127.0.0.1:1").get_json()
        self.assertFalse(status["available"])

        # Unexpected LLM exception inside stream_local_llm still recovers cleanly
        with patch("app.ai.llm_client.stream_local_llm", side_effect=RuntimeError("boom")):
            r = c.post(
                "/api/chat",
                json={"message": "Just checking in.", "llm_endpoint": "http://localhost:11434"},
            )
            self.assertEqual(r.status_code, 200)

    def test_05_emotion_model_five_categories_and_latency(self):
        cases = {
            "positive": "I'm feeling genuinely happy, grateful, calm, and excited about my progress today!",
            "negative": "I feel completely sad, hurt, frustrated, and anxious about everything falling apart.",
            "neutral": "I went to the store, bought some groceries, and organized my desk for Monday.",
            "ambiguous": "I don't really know how to feel about it, things are just kind of strange lately.",
            "mixed": "I'm proud and excited to graduate, yet really scared and sad about leaving my friends.",
        }

        print("\n--- Emotion Model 5-Category Test Report ---")
        for category, text in cases.items():
            t0 = time.perf_counter()
            resp = self.client.post("/api/analyze", json={"text": text})
            elapsed_ms = (time.perf_counter() - t0) * 1000
            self.assertEqual(resp.status_code, 200, category)
            data = resp.get_json()
            emos = data["emotions"]
            self.assertEqual(sum(emos.values()), 100, category)
            print(
                f"  [{category:9s}] dominant={data['dominant_emotion']:8s} "
                f"intensity={data['intensity']['level']:8s} "
                f"time={elapsed_ms:5.1f}ms  scores={emos}"
            )

        # Positive -> joy dominant
        pos_data = self.client.post("/api/analyze", json={"text": cases["positive"]}).get_json()
        self.assertEqual(pos_data["dominant_emotion"], "joy")

        # Negative -> negative emotions dominate
        neg_data = self.client.post("/api/analyze", json={"text": cases["negative"]}).get_json()
        neg_sum = neg_data["emotions"]["sadness"] + neg_data["emotions"]["fear"] + neg_data["emotions"]["anger"]
        self.assertGreaterEqual(neg_sum, 65)

        # Neutral -> neutral prominent
        neu_data = self.client.post("/api/analyze", json={"text": cases["neutral"]}).get_json()
        self.assertEqual(neu_data["dominant_emotion"], "neutral")

        # Ambiguous -> should NOT falsely spike to High intensity
        amb_data = self.client.post("/api/analyze", json={"text": cases["ambiguous"]}).get_json()
        self.assertNotEqual(amb_data["intensity"]["level"], "High")
        self.assertEqual(amb_data["dominant_emotion"], "neutral")

        # Mixed -> both joy AND negative emotions present
        mix_data = self.client.post("/api/analyze", json={"text": cases["mixed"]}).get_json()
        self.assertGreater(mix_data["emotions"]["joy"], 15)
        self.assertGreater(mix_data["emotions"]["sadness"] + mix_data["emotions"]["fear"], 20)


if __name__ == "__main__":
    unittest.main()
