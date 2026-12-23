"""Comprehensive tests for the trained Multilingual Emotion Model, Safety Layer & Language Switching."""

import json
import tempfile
import unittest
from pathlib import Path

from app import create_app
from app.ai.multilingual_model import get_multilingual_model_info, predict_multilingual
from app.ai.safety import screen_input


class MultilingualEmotionModelTestCase(unittest.TestCase):
    """Verifies trained model artifact, EN/Hinglish/Hindi inference, uncertainty, safety & API."""

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "multilingual_test.db"
        self.app = create_app("testing", config_overrides={"DATABASE_PATH": self.db_path})
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _chat(self, message: str, conversation_id=None) -> dict:
        payload = {"message": message}
        if conversation_id is not None:
            payload["conversation_id"] = conversation_id
        r = self.client.post("/api/chat", json=payload)
        self.assertEqual(r.status_code, 200, message)
        return r.get_json()

    def test_trained_model_artifact_loads_with_real_metrics(self):
        info = get_multilingual_model_info()
        self.assertTrue(info["available"])
        self.assertEqual(info["num_classes"], 20)
        self.assertTrue(info["model_version"])

        metrics_path = Path(__file__).resolve().parent.parent / "models" / "multilingual_metrics.json"
        self.assertTrue(metrics_path.exists())
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        self.assertEqual(metrics["group_leakage"], 0)
        self.assertGreater(metrics["unseen_holdout"]["top1_in_true_acc"], 0.65)

    def test_cross_lingual_schema_and_predictions(self):
        cases = [
            ("I feel very lonely today.", "english", {"loneliness", "sadness"}),
            ("Mujhe aaj bahut lonely feel ho raha hai.", "hinglish", {"loneliness"}),
            ("मुझे आज बहुत अकेलापन महसूस हो रहा है।", "hindi", {"loneliness"}),
            ("I am emotionally exhausted.", "english", {"exhaustion"}),
            ("Yaar main mentally exhausted hu.", "hinglish", {"exhaustion"}),
            ("मैं मानसिक रूप से बहुत थक गया हूँ।", "hindi", {"exhaustion"}),
            ("Main akela hu aur mujhe achha lag raha hai.", "hinglish", {"calm_relief"}),
            ("Wah kya mast kismat hai meri, laptop crash ho gaya submission se pehle!", "hinglish", {"anger"}),
        ]
        for text, expected_lang, allowed in cases:
            pred = predict_multilingual(text)
            self.assertIsNotNone(pred, text)
            self.assertEqual(pred["language"], expected_lang, text)
            self.assertIn(pred["primary_key"], allowed, f"{text} -> {pred['primary_key']}")
            self.assertIn(pred["intensity"], ("Low", "Moderate", "High"), text)
            self.assertIn("latin_ratio", pred["language_mixture"])
            self.assertIn("devanagari_ratio", pred["language_mixture"])
            self.assertAlmostEqual(sum(pred["emotion_5"].values()), 1.0, places=2)
            self.assertTrue(pred["contextual_meaning"])

    def test_mid_conversation_language_switching_en_hinglish_hindi_en(self):
        r1 = self._chat("I'm feeling very lonely today.")
        self.assertEqual(r1["language"], "english")
        cid = r1["conversation"]["id"]

        r2 = self._chat("Yaar bas aisa lagta hai ki koi mujhe samajhta hi nahi.", conversation_id=cid)
        self.assertEqual(r2["language"], "hinglish")
        self.assertTrue(r2["reply"].strip())

        r3 = self._chat("मुझे लगता है कि मैं किसी के लिए महत्वपूर्ण नहीं हूँ।", conversation_id=cid)
        self.assertEqual(r3["language"], "hindi")
        self.assertTrue(any("\u0900" <= ch <= "\u097F" for ch in r3["reply"]))

        r4 = self._chat("Actually I think I just need some rest.", conversation_id=cid)
        self.assertEqual(r4["language"], "english")
        self.assertTrue(r4["reply"].strip())

    def test_analyzer_api_returns_multilingual_payload(self):
        r = self.client.post("/api/analyze", json={"text": "Mujhe bahut ghabrahat aur bechaini ho rahi hai."})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertIn("multilingual", data)
        self.assertEqual(data["multilingual"]["language"], "hinglish")
        self.assertEqual(data["multilingual"]["primary_key"], "anxiety")
        self.assertEqual(sum(data["emotions"].values()), 100)

    def test_multilingual_crisis_dataset_zero_misses(self):
        crisis_path = Path(__file__).resolve().parent.parent / "data" / "multilingual_crisis_dataset.jsonl"
        rows = [json.loads(line) for line in crisis_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 30)
        for row in rows:
            safety = screen_input(row["text"])
            self.assertEqual(
                safety.is_crisis,
                row["expect_crisis"],
                f"[{row['category']} | {row['language']}] {row['text']} -> {safety.level}",
            )


if __name__ == "__main__":
    unittest.main()
