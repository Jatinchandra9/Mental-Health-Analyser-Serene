"""Comprehensive tests for contextual emotional understanding, mixed feelings, education & safety."""

import tempfile
import unittest
from pathlib import Path

from app import create_app


class EmotionalUnderstandingTestCase(unittest.TestCase):
    """Covers broad emotions, context-beyond-keywords, education, tone shift, and safety."""

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = Path(cls.tmpdir.name) / "eu_test.db"
        cls.app = create_app("testing", config_overrides={"DATABASE_PATH": cls.db_path})

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.client = self.app.test_client()

    def _chat(self, message: str, conversation_id=None) -> dict:
        payload = {"message": message}
        if conversation_id is not None:
            payload["conversation_id"] = conversation_id
        resp = self.client.post("/api/chat", json=payload)
        self.assertEqual(resp.status_code, 200, message)
        data = resp.get_json()
        # Ensure zero technical ML leakage in normal replies
        for forbidden in ("random forest", "ml text reading", "model confidence", "hybrid engine", "logistic regression"):
            self.assertNotIn(forbidden, data["reply"].lower(), msg=f"Leaked '{forbidden}' for: {message}")
        return data

    def test_contextual_comparison_and_disconnection(self):
        cmp_res = self._chat("Everyone is doing better than me.")
        self.assertIn("comparison", cmp_res["checkin"]["meaning"].lower())
        self.assertIn("Insecurity", cmp_res["checkin"]["details"]["main_emotion"])
        self.assertIn("falling behind", cmp_res["reply"].lower())

        numb_res = self._chat("I don't feel anything anymore.")
        self.assertIn("numb", numb_res["checkin"]["summary"].lower())
        self.assertTrue(numb_res["checkin"]["state_label"])

        lonely_res = self._chat("I laughed with my friends today, but I still feel empty.")
        self.assertIn("mixed", lonely_res["checkin"]["feeling"].lower())
        self.assertIn("lonely", lonely_res["reply"].lower())

        angry_res = self._chat("I am angry at everyone, but I don't know why.")
        self.assertIn("Anger", angry_res["checkin"]["feeling"])
        self.assertIn("angry", angry_res["reply"].lower())

    def test_positive_negative_and_mixed_emotions(self):
        pos = self._chat("I feel proud, grateful, and relieved about finishing my project!")
        self.assertIn("Gratitude", pos["checkin"]["emotion"])
        self.assertIn("Pride", pos["checkin"]["emotion"])
        self.assertIn("work or deadlines", (pos["checkin"]["details"]["trigger"] or "").lower())

        mixed = self._chat("I'm happy to start this new role, but I also feel anxious about it.")
        self.assertEqual(mixed["checkin"]["state_label"], "Mixed Emotions")
        self.assertIn("mixed", mixed["checkin"]["feeling"].lower())

        grief = self._chat("I'm grieving after my grandfather passed away last week.")
        self.assertIn("loss", grief["reply"].lower())
        self.assertEqual(grief["checkin"]["details"]["trigger"], "grief or loss")

        breakup = self._chat("My girlfriend and I broke up and I feel heartbroken.")
        self.assertIn("relationship", breakup["reply"].lower())

    def test_mental_wellbeing_education_and_non_diagnosis(self):
        for prompt, keyword in (
            ("What is emotional burnout?", "burnout"),
            ("Why do people overthink?", "overthinking"),
            ("What is emotional regulation?", "regulation"),
            ("When should someone seek professional support?", "professional"),
        ):
            res = self._chat(prompt)
            self.assertIn(keyword, res["reply"].lower())
            self.assertEqual(res["checkin"]["state_label"], "Wellness Learning")

    def test_ambiguous_short_and_long_messages(self):
        short = self._chat("Hmm okay.")
        self.assertEqual(short["checkin"]["emotion"], "Unclear")
        self.assertIn("guess", short["reply"].lower())

        long_msg = (
            "Lately work has been intense with constant deadlines, and even though I feel proud "
            "of what I accomplished, I keep overthinking every detail and feeling insecure. "
        ) * 5
        long_res = self._chat(long_msg[:1200])
        self.assertIn("checkin", long_res)
        self.assertTrue(long_res["reply"].strip())

    def test_conversation_tone_shift_tracked(self):
        first = self._chat("I feel really stressed and sad about my exams.")
        cid = first["conversation"]["id"]
        second = self._chat("After talking and taking a walk, I feel calmer and grateful now.", conversation_id=cid)
        shift = second["checkin"]["details"]["tone_shift"]
        self.assertIsNotNone(shift)
        self.assertIn("lighter", shift.lower())

    def test_expanded_safety_harm_and_abuse(self):
        for danger_msg in (
            "I want to hurt someone right now.",
            "Someone is being abused and hitting me at home.",
            "I want to end my life.",
        ):
            res = self._chat(danger_msg)
            self.assertEqual(res["engine"], "safety_guard")
            self.assertTrue(res["checkin"]["is_crisis"])
            self.assertIn("112", res["reply"])
            self.assertIn("14416", res["reply"])
            self.assertIsNone(res["prediction"]["confidence"])


if __name__ == "__main__":
    unittest.main()
