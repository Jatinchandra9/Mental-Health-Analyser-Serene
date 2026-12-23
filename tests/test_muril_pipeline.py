"""Tests for the MuRIL fine-tuning pipeline, Hinglish normalizer, analyze_emotion & EmotionUnclear fix."""

import json
import tempfile
import unittest
from pathlib import Path

from app import create_app
from multilingual_ml.hinglish_normalizer import (
    detect_language_detailed,
    extract_user_name,
    normalize_hinglish_text,
)
from multilingual_ml.predict_emotion import analyze_emotion

ROOT = Path(__file__).resolve().parent.parent


class MuRILPipelineAndFixTestCase(unittest.TestCase):
    """Verifies exact EmotionUnclear bugfix, spelling variations, schema & Flask integration."""

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "muril_test.db"
        self.app = create_app("testing", config_overrides={"DATABASE_PATH": self.db_path})
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_exact_jatin_exam_chat_never_returns_unclear(self):
        msg = "hi mera name jatin or mai bhot parashan hu kyoki mere exam chal rahe h"
        self.assertEqual(extract_user_name(msg), "Jatin")
        norm = normalize_hinglish_text(msg)
        self.assertIn("bahut", norm)
        self.assertIn("pareshan", norm)
        self.assertIn("kyunki", norm)

        ea = analyze_emotion(msg)
        self.assertEqual(ea["primary_emotion"], "Academic Stress")
        self.assertIn("Anxiety", ea["secondary_emotions"])
        self.assertEqual(ea["intensity"], "Moderate")
        self.assertEqual(ea["emotional_context"], "Exams and academic pressure")
        self.assertFalse(ea["is_uncertain"])
        self.assertEqual(ea["language"], "hinglish")
        self.assertEqual(ea["script"], "latin")

        r = self.client.post("/api/chat", json={"message": msg})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertIn("jatin", data["reply"].lower())
        self.assertIn("syllabus", data["reply"].lower())
        self.assertNotIn("unclear", data["checkin"]["emotion"].lower())
        self.assertEqual(data["emotion_analysis"]["primary_emotion"], "Academic Stress")

    def test_hinglish_spelling_variations_and_mixed_exam_excitement(self):
        for msg in (
            "bhot pareshan hu",
            "bahut pareshan hoon",
            "bhut preshan hu",
            "bht tension h",
            "mai bhot low feel kr rha hu",
            "mera man nhi krta kuch krne ka",
            "yaar dimag kharab ho gya",
            "main andar se khali feel krta hu",
        ):
            ea = analyze_emotion(msg)
            self.assertFalse(ea["is_uncertain"], msg)
            self.assertNotEqual(ea["primary_emotion"], "Unclear", msg)
            self.assertIn(ea["intensity"], ("Low", "Moderate", "High"), msg)
            self.assertIn(ea["language"], ("roman_hindi", "hinglish", "mixed_script"), msg)

        mixed = analyze_emotion("Yaar exams ko lekar tension hai but main excited bhi hu.")
        all_labels = {mixed["primary_emotion"]} | set(mixed["secondary_emotions"])
        self.assertIn("Anxiety", all_labels)
        self.assertTrue(bool(all_labels & {"Stress", "Academic Stress"}), all_labels)
        self.assertIn("Excitement", all_labels)

    def test_analyze_emotion_structured_schema_and_script_detection(self):
        mixed_script = detect_language_detailed("Main आज बहुत lonely महसूस कर रहा हूँ")
        self.assertEqual(mixed_script["language"], "mixed_script")
        self.assertEqual(mixed_script["script"], "mixed")

        res = analyze_emotion("मुझे आज बहुत अकेलापन महसूस हो रहा है।")
        for key in (
            "primary_emotion",
            "secondary_emotions",
            "emotion_probabilities",
            "intensity",
            "language",
            "script",
            "confidence",
            "emotional_context",
            "user_need",
            "safety_flag",
        ):
            self.assertIn(key, res)
        self.assertEqual(res["language"], "hindi")
        self.assertEqual(res["script"], "devanagari")

    def test_pipeline_configs_and_mapping_files_valid(self):
        ml_dir = ROOT / "multilingual_ml"
        for fname in (
            "model_config.json",
            "emotion_label_mapping.json",
            "emotion_thresholds.json",
            "prepare_dataset.py",
            "train_muril.py",
            "train_xlmr.py",
            "evaluate_model.py",
            "predict_emotion.py",
            "hinglish_normalizer.py",
        ):
            self.assertTrue((ml_dir / fname).exists(), fname)

        cfg = json.loads((ml_dir / "model_config.json").read_text(encoding="utf-8"))
        self.assertEqual(cfg["primary_model"]["name"], "google/muril-base-cased")
        self.assertEqual(cfg["benchmark_model"]["name"], "FacebookAI/xlm-roberta-base")

        ths = json.loads((ml_dir / "emotion_thresholds.json").read_text(encoding="utf-8"))
        # Confirm thresholds are NOT uniformly 0.50 across every class
        vals = set(ths["per_class_thresholds"].values())
        self.assertGreater(len(vals), 1)
        self.assertNotEqual(vals, {0.5})

    def test_crisis_layer_stays_separate_in_analyze_emotion(self):
        res = analyze_emotion("Mujhe jeene ka mann nahi karta.")
        self.assertEqual(res["safety_flag"], "crisis")
        self.assertIsNone(res["confidence"])
        self.assertEqual(res["emotion_probabilities"], {})


if __name__ == "__main__":
    unittest.main()
