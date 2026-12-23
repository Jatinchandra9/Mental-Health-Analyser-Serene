"""Tests for whole-conversation Mental Health Insights, private reports, privacy separation, and caring-friend chat behavior."""

import json
import tempfile
import unittest
from pathlib import Path

from app import create_app


class ConversationInsightsAndPrivacyTestCase(unittest.TestCase):
    """Verify caring-friend chat, separated private Insights/Reports, and cross-user isolation."""

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "test_insights.db"
        self.app = create_app("testing", config_overrides={"DATABASE_PATH": self.db_path})
        self.client = self.app.test_client()
        self.other_client = self.app.test_client()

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
            follow_redirects=True,
        )

    def _chat(self, client, message, conversation_id=None):
        payload = {"message": message}
        if conversation_id is not None:
            payload["conversation_id"] = conversation_id
        res = client.post("/api/chat", json=payload)
        self.assertEqual(res.status_code, 200)
        return res.get_json()

    def test_chat_ui_and_reports_ui_separation(self):
        """Normal chat hides automatic stage badges & shows Insights link; /reports hosts private Insights."""
        self._signup(self.client, "Aarav", "aarav@example.com")
        chat_html = self.client.get("/chat").get_data(as_text=True)
        self.assertNotIn('id="sessionStageBadge"', chat_html)
        self.assertIn('id="viewInsightsLink"', chat_html)

        reports_html = self.client.get("/reports").get_data(as_text=True)
        self.assertIn('id="conversationInsightsSection"', reports_html)
        self.assertIn("Mental Health Insights / Conversation Reports", reports_html)

        # Default user_preferences disable automatic ML badges in normal chat
        with self.app.app_context():
            from app.database import get_user_by_email, get_user_preferences

            u = get_user_by_email("aarav@example.com")
            prefs = get_user_preferences(u["id"])
            self.assertFalse(prefs["settings"].get("show_ml_badges", True))
            self.assertTrue(prefs["settings"].get("store_sensitive_chat_details", False))

    def test_full_conversation_insights_and_private_reports_lifecycle(self):
        """Analyze multi-turn chat privately, update notes, add optional risk estimate, and delete report."""
        self._signup(self.client, "Priya", "priya@example.com")

        t1 = self._chat(self.client, "Yaar kal exam hai aur syllabus complete nahi hua, bahut stress lag raha hai.")
        cid = t1["conversation"]["id"]
        t2 = self._chat(self.client, "Thank you, trying a short break helped a tiny bit, feeling calmer now.", conversation_id=cid)
        self.assertEqual(t2["conversation"]["id"], cid)

        # List conversations with report status
        listed = self.client.get("/api/insights/conversations")
        self.assertEqual(listed.status_code, 200)
        convs = listed.get_json()["conversations"]
        self.assertEqual(len(convs), 1)
        self.assertEqual(convs[0]["id"], cid)
        self.assertIsNone(convs[0]["report_id"])

        # Analyze full conversation without risk first
        analyzed = self.client.post(
            f"/api/insights/conversations/{cid}/analyze",
            json={"include_risk": False, "retain_sensitive": True, "save_report": True},
        )
        self.assertEqual(analyzed.status_code, 200)
        body = analyzed.get_json()
        insight = body["insight"]
        report = body["report"]

        self.assertIn(insight["estimated_intensity"], ("Low", "Moderate", "High"))
        self.assertTrue(insight["emotions"]["main"])
        self.assertTrue(insight["emotions"]["trajectory"])
        self.assertIn("observed", insight["patterns"])
        self.assertIn("uncertain", insight["patterns"])
        self.assertTrue(insight["patterns"]["observed"])
        self.assertTrue(insight["patterns"]["uncertain"])
        self.assertEqual(insight["risk_assessment"], {})
        self.assertIsNotNone(report)
        rid = report["id"]

        # Update notes and request optional risk estimate later via PATCH
        patched = self.client.patch(
            f"/api/insights/reports/{rid}",
            json={"user_notes": "Taking 15 min breaks made exams feel less overwhelming.", "include_risk": True},
        )
        self.assertEqual(patched.status_code, 200)
        updated = patched.get_json()["report"]
        self.assertEqual(updated["user_notes"], "Taking 15 min breaks made exams feel less overwhelming.")
        self.assertTrue(updated["risk_assessment"].get("requested"))
        self.assertTrue(updated["risk_assessment"].get("limitations"))

        # Verify GET lists saved report cleanly
        rep_list = self.client.get("/api/insights/reports").get_json()["reports"]
        self.assertEqual(len(rep_list), 1)
        self.assertEqual(rep_list[0]["id"], rid)

        # Delete report (chat remains unless user deletes chat separately)
        deleted = self.client.delete(f"/api/insights/reports/{rid}")
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(self.client.get(f"/api/insights/reports/{rid}").status_code, 404)

    def test_cross_user_and_unauthenticated_isolation_for_insights(self):
        """Signed-out requests return 401; User B gets 404 on User A's conversations and reports."""
        # Unauthenticated
        self.assertEqual(self.client.get("/api/insights/conversations").status_code, 401)
        self.assertEqual(self.client.get("/api/insights/reports").status_code, 401)
        self.assertEqual(self.client.post("/api/insights/conversations/1/analyze", json={}).status_code, 401)

        # User A creates chat and report
        self._signup(self.client, "UserA", "usera@example.com")
        t1 = self._chat(self.client, "I have been feeling overwhelmed at work lately.")
        cid = t1["conversation"]["id"]
        res = self.client.post(f"/api/insights/conversations/{cid}/analyze", json={"include_risk": True})
        rid = res.get_json()["report"]["id"]

        # User B must not see, analyze, edit, or delete User A's records
        self._signup(self.other_client, "UserB", "userb@example.com")
        self.assertEqual(self.other_client.get("/api/insights/reports").get_json()["reports"], [])
        self.assertEqual(self.other_client.post(f"/api/insights/conversations/{cid}/analyze", json={}).status_code, 404)
        self.assertEqual(self.other_client.get(f"/api/insights/reports/{rid}").status_code, 404)
        self.assertEqual(
            self.other_client.patch(f"/api/insights/reports/{rid}", json={"user_notes": "hack"}).status_code,
            404,
        )
        self.assertEqual(self.other_client.delete(f"/api/insights/reports/{rid}").status_code, 404)

    def test_explicit_risk_or_insight_request_in_chat_english_hinglish_hindi(self):
        """Normal chat does not give risk scores, but explicit insight/risk requests respond with caveats."""
        self._signup(self.client, "Kabir", "kabir@example.com")
        t1 = self._chat(self.client, "Mujhe kaafi dinon se neend aur work pressure ki tension ho rahi hai.")
        cid = t1["conversation"]["id"]
        # Normal turn shouldn't force unsolicited risk/diagnosis framing
        self.assertNotIn("ML text reading", t1["reply"])
        self.assertNotIn("Estimated pattern", t1["reply"])

        # Hinglish explicit risk question
        t_hl = self._chat(self.client, "Mera mental health risk kitna hai?", conversation_id=cid)
        self.assertEqual(t_hl.get("user_need"), "insight_request")
        self.assertIsNotNone(t_hl.get("conversation_insight"))
        self.assertTrue(t_hl["conversation_insight"]["risk_assessment"].get("requested"))
        self.assertIn("diagnosis", t_hl["reply"].lower())

        # English explicit conversation analysis request
        t_en = self._chat(self.client, "Analyze my conversation and summarize how I'm doing.", conversation_id=cid)
        self.assertEqual(t_en.get("user_need"), "insight_request")
        self.assertIn("not a medical or clinical diagnosis", t_en["reply"].lower())

        # Devanagari Hindi explicit request
        t_hi = self._chat(self.client, "मेरी पूरी बातचीत का विश्लेषण करो", conversation_id=cid)
        self.assertEqual(t_hi.get("user_need"), "insight_request")
        self.assertTrue(any("\u0900" <= ch <= "\u097f" for ch in t_hi["reply"]))

    def test_caring_friend_grief_anger_ending_language_switch_and_non_repetition(self):
        """Test emotional nuances, language matching/switching, non-repetition, and feedback adaptation."""
        self._signup(self.client, "Meera", "meera@example.com")

        # 1. Grief without toxic positivity
        grief = self._chat(self.client, "I lost my grandfather last week and the house feels painfully quiet.")
        self.assertNotIn("look on the bright side", grief["reply"].lower())
        self.assertNotIn("everything happens for a reason", grief["reply"].lower())

        # 2. Anger / frustration: validate before advising
        cid_ang = self._chat(self.client, "I am so furious right now, everyone keeps blaming me!")["conversation"]["id"]
        ang_follow = self._chat(self.client, "I tried to explain twice and nobody even listened.", conversation_id=cid_ang)
        self.assertTrue(len(ang_follow["reply"]) > 20)

        # 3. Hinglish exam confusion + non-repetition + feedback adaptation + natural ending
        h1 = self._chat(self.client, "Yaar kal exam hai aur mujhe samajh nahi aa raha kya karun.")
        h_cid = h1["conversation"]["id"]
        self.assertFalse(any("\u0900" <= ch <= "\u097f" for ch in h1["reply"]))  # stays in Roman Hinglish

        # User says that didn't help -> adapt gently instead of repeating exact reply
        h2 = self._chat(self.client, "That didn't help, I still feel stuck and overloaded.", conversation_id=h_cid)
        self.assertNotEqual(h1["reply"].strip().lower(), h2["reply"].strip().lower())

        # Switch to English cleanly mid-conversation
        h3 = self._chat(self.client, "Actually let's switch to English — I think I just need someone to listen right now.", conversation_id=h_cid)
        self.assertTrue(all(ord(c) < 128 or not ("\u0900" <= c <= "\u097f") for c in h3["reply"]))

        # Natural goodbye stays warm & gentle rather than forcing heavy advice
        bye = self._chat(self.client, "Thanks, I'm going to sleep now. Good night!", conversation_id=h_cid)
        lower_bye = bye["reply"].lower()
        self.assertTrue(
            any(tok in lower_bye for tok in ("good night", "take care", "rest", "sleep", "here anytime", "anytime")),
            f"Expected warm goodbye reply, got: {bye['reply']!r}",
        )

    def test_privacy_setting_and_crisis_safety_independence(self):
        """Disabling sensitive chat storage omits detailed stressors in reports without ever suppressing crisis care."""
        self._signup(self.client, "Rohan", "rohan@example.com")

        # Turn off sensitive chat detail storage via /account
        pref_res = self.client.post(
            "/account",
            data={
                "action": "update_preferences",
                "ai_personality": "empathetic",
                "theme": "light",
                "model": "rf",
                # unchecked store_sensitive_chat_details -> False
            },
            follow_redirects=True,
        )
        self.assertEqual(pref_res.status_code, 200)

        with self.app.app_context():
            from app.database import get_user_by_email, get_user_preferences

            u = get_user_by_email("rohan@example.com")
            prefs = get_user_preferences(u["id"])
            self.assertFalse(prefs["settings"]["store_sensitive_chat_details"])

        # Non-crisis chat + report respects retain_sensitive=False
        t1 = self._chat(self.client, "My exams and family pressure are wearing me down.")
        cid = t1["conversation"]["id"]
        rep = self.client.post(f"/api/insights/conversations/{cid}/analyze", json={}).get_json()["report"]
        self.assertFalse(rep["retain_sensitive"])

        # Crisis message MUST STILL show crisis card & 14416/112 even with privacy setting off
        crisis = self._chat(self.client, "I can't take this anymore, I want to end my life.")
        self.assertTrue(crisis["safety"]["is_crisis"])
        self.assertIn("14416", crisis["reply"])
        self.assertIn("112", crisis["reply"])


if __name__ == "__main__":
    unittest.main()
