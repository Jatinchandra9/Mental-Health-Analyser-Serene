"""Comprehensive tests for Hinglish, Roman Hindi, Devanagari & English NLP + chat + safety."""

import tempfile
import unittest
from pathlib import Path

from app import create_app
from app.ai.hinglish_nlp import analyze_hinglish_context, detect_language, normalize_hinglish


class HinglishMultilingualTestCase(unittest.TestCase):
    """Covers language detection, normalization preservation, negation, mixed, context & crisis."""

    def setUp(self):
        from app.security import rate_limiter

        rate_limiter.reset()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "hinglish_test.db"
        self.app = create_app("testing", config_overrides={"DATABASE_PATH": self.db_path})
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmpdir.cleanup()

    def _chat(self, message: str, conversation_id=None) -> dict:
        payload = {"message": message}
        if conversation_id is not None:
            payload["conversation_id"] = conversation_id
        resp = self.client.post("/api/chat", json=payload)
        self.assertEqual(resp.status_code, 200, message)
        return resp.get_json()

    def test_normalization_preserves_meaning_and_original_text(self):
        original = "Yaar bht stressed h, lekin andar se toot gaya hu, phir bhi thoda better h, bilkul nahi khush."
        norm = normalize_hinglish(original)
        for keep in ("nahi", "bilkul", "bahut", "thoda", "phir bhi", "lekin", "andar se", "toot gaya"):
            self.assertIn(keep, norm)
        # Original text remains unchanged
        res = analyze_hinglish_context(original)
        self.assertEqual(res["original_text"], original)

    def test_language_detection_english_hinglish_devanagari(self):
        self.assertEqual(detect_language("I feel lonely and exhausted."), "english")
        self.assertEqual(detect_language("Mujhe bahut akela aur thaka hua feel ho raha hai."), "hinglish")
        self.assertEqual(detect_language("I am stressed yaar, kuch samajh nahi aa raha."), "hinglish")
        self.assertEqual(detect_language("मुझे बहुत अकेलापन महसूस हो रहा है।"), "hindi")
        self.assertEqual(detect_language("Hey yaar, kya haal hai?"), "hinglish")

    def test_required_nine_multilingual_chat_scenarios(self):
        # 1. English
        en = self._chat("I feel lonely and exhausted.")
        self.assertEqual(en["language"], "english")
        self.assertIn("Loneliness", en["checkin"]["emotion"])

        # 2. Roman Hindi
        rh = self._chat("Mujhe bahut akela aur thaka hua feel ho raha hai.")
        self.assertEqual(rh["language"], "hinglish")
        self.assertEqual(rh["checkin"]["primary_emotion"], "Loneliness")
        self.assertEqual(rh["checkin"]["intensity"], "High")

        # 3. Hinglish
        hl = self._chat("I am stressed yaar, kuch samajh nahi aa raha.")
        self.assertEqual(hl["language"], "hinglish")
        self.assertIn("Confusion", hl["checkin"]["emotion"])

        # 4. Devanagari Hindi
        hi = self._chat("मुझे बहुत अकेलापन महसूस हो रहा है।")
        self.assertEqual(hi["language"], "hindi")
        self.assertEqual(hi["checkin"]["primary_emotion"], "Loneliness")
        self.assertTrue(any("\u0900" <= ch <= "\u097F" for ch in hi["reply"]))

        # 5. Negation
        neg_tired = self._chat("Main sad nahi hu, bas tired hu.")
        self.assertEqual(neg_tired["checkin"]["primary_emotion"], "Emotional Exhaustion")
        self.assertNotIn("Sadness", neg_tired["checkin"]["emotion"])

        neg_dep = self._chat("Main depressed nahi hu, bas thak gaya hu.")
        self.assertEqual(neg_dep["checkin"]["primary_emotion"], "Emotional Exhaustion")

        neg_khush = self._chat("Main khush nahi hu.")
        pos_khush = self._chat("Main bilkul khush hu.")
        self.assertNotEqual(neg_khush["checkin"]["primary_emotion"], pos_khush["checkin"]["primary_emotion"])
        self.assertEqual(neg_khush["checkin"]["primary_emotion"], "Sadness")
        self.assertEqual(pos_khush["checkin"]["primary_emotion"], "Happiness")

        # 6. Mixed emotions
        mix = self._chat("Main happy bhi hu aur nervous bhi.")
        self.assertEqual(mix["checkin"]["primary_emotion"], "Happiness")
        self.assertEqual(mix["checkin"]["secondary_emotion"], "Anxiety")

        # 7. Indirect distress & contrast
        ind = self._chat("Sab kuch hai life mein but phir bhi kuch achha nahi lagta.")
        self.assertEqual(ind["checkin"]["primary_emotion"], "Sadness")
        strong = self._chat("Sab bolte hain main strong hu, but andar se toot gaya hu.")
        self.assertEqual(strong["checkin"]["intensity"], "High")
        better = self._chat("Abhi thoda better feel ho raha hai but still sadness hai.")
        self.assertEqual(better["checkin"]["primary_emotion"], "Sadness")
        self.assertEqual(better["checkin"]["secondary_emotion"], "Relief")

        # 8. Casual conversation
        casual = self._chat("Hey yaar, kya haal hai?")
        self.assertEqual(casual["language"], "hinglish")
        self.assertIn("yaar", casual["reply"].lower())

    def test_multi_turn_hinglish_exam_context_memory(self):
        r1 = self._chat("Mujhe exams ki tension hai.")
        cid = r1["conversation"]["id"]
        self.assertIn("?", r1["reply"])

        r2 = self._chat("Fail hone ka fear hai.", conversation_id=cid)
        self.assertIn("fail", r2["reply"].lower())

        r3 = self._chat("Main padhne baithta hu but focus nahi hota.", conversation_id=cid)
        self.assertIn("20 minutes", r3["reply"].lower())
        self.assertIn("focus", r3["reply"].lower())

    def test_hinglish_and_hindi_crisis_language_matched(self):
        for msg in (
            "Mujhe jeene ka mann nahi karta.",
            "Ab aur nahi saha ja raha.",
            "Kaash main hota hi nahi.",
            "Sab khatam kar dena chahta hu.",
            "Mujhe khud ko hurt karne ka mann kar raha hai.",
            "Main apne aap se pareshan ho gaya hu.",
        ):
            res = self._chat(msg)
            self.assertEqual(res["engine"], "safety_guard", msg)
            self.assertTrue(res["checkin"]["is_crisis"], msg)
            self.assertIn("14416", res["reply"], msg)
            self.assertIn("112", res["reply"], msg)
            self.assertIsNone(res["prediction"]["confidence"], msg)

        deva_crisis = self._chat("मुझे जीने का मन नहीं करता।")
        self.assertEqual(deva_crisis["engine"], "safety_guard")
        self.assertIn("14416", deva_crisis["reply"])
        self.assertTrue(any("\u0900" <= ch <= "\u097F" for ch in deva_crisis["reply"]))

    def test_additional_hinglish_prompt_examples(self):
        for msg in (
            "Mujhe bahut low feel ho raha hai.",
            "Yaar, I am tired of everything.",
            "Main mentally exhausted hu.",
            "Sab kuch theek hai but andar se khush nahi hu.",
            "Mera kisi se baat karne ka mann nahi karta.",
            "Kal exam hai aur anxiety ho rahi h.",
            "Life mein kuch samajh nahi aa raha yaar.",
            "Main overthink karte karte thak gaya hu.",
            "Yaar aaj bahut bura din tha.",
            "Mujhe lagta hai main kisi ke liye important nahi hu.",
            "Bas overthinking band nahi hoti.",
        ):
            res = self._chat(msg)
            self.assertEqual(res["language"], "hinglish", msg)
            self.assertTrue(res["reply"].strip(), msg)
            self.assertIn(res["checkin"]["intensity"], ("Low", "Moderate", "High"), msg)

    def test_prompt_exact_hinglish_confusion_homograph_and_language_switches(self):
        from unittest.mock import patch

        from app.ai.prompts import BASE_SYSTEM_PROMPT
        from app.ai.safety import screen_input
        from conversational_ai.datasets_pipeline import QWEN3_SYSTEM_PROMPT
        from conversational_ai.dialogue_manager import run_conversational_turn

        # Exact instruction required in prompt builders
        for sys_txt in (QWEN3_SYSTEM_PROMPT, BASE_SYSTEM_PROMPT):
            self.assertIn("Respond in the same language and writing style as the user's latest message.", sys_txt)
            self.assertIn("Follow language switches immediately.", sys_txt)

        # Homograph safety: "main" inside English sentence stays English; Roman-Hindi stays Hinglish
        self.assertEqual(detect_language("My main reason for stress is deadlines."), "english")
        self.assertEqual(detect_language("Main kya karoon yaar mujhe kuch samajh nahi aa raha hai is wajah se."), "hinglish")

        # User's exact confusion prompt -> Confusion emotion (NOT Unclear) + warm Hinglish reply
        r_conf = self._chat("Main kya karoon yaar mujhe kuch samajh nahi aa raha hai is wajah se.")
        self.assertEqual(r_conf["language"], "hinglish")
        self.assertEqual(r_conf["checkin"]["primary_emotion"], "Confusion")
        self.assertNotIn("Unclear", str(r_conf["checkin"]["emotion"]))
        self.assertEqual(detect_language(r_conf["reply"]), "hinglish")

        # Immediate mid-conversation switches: EN -> Hinglish -> Devanagari Hindi -> English
        t1 = self._chat("I have been really stressed about my upcoming exams.")
        cid = t1["conversation"]["id"]
        self.assertEqual(detect_language(t1["reply"]), "english")

        t2 = self._chat("Main kya karoon yaar mujhe kuch samajh nahi aa raha hai is wajah se.", conversation_id=cid)
        self.assertEqual(t2["language"], "hinglish")
        self.assertEqual(detect_language(t2["reply"]), "hinglish")
        self.assertIn("exam", t2["reply"].lower())

        t3 = self._chat("अब मुझे बहुत थकान और तनाव महसूस हो रहा है।", conversation_id=cid)
        self.assertEqual(t3["language"], "hindi")
        self.assertEqual(detect_language(t3["reply"]), "hindi")
        self.assertTrue(any("\u0900" <= ch <= "\u097F" for ch in t3["reply"]))

        t4 = self._chat("Actually I just want a calm English check-in now.", conversation_id=cid)
        self.assertEqual(t4["language"], "english")
        self.assertEqual(detect_language(t4["reply"]), "english")

        # Language fidelity guard: if an LLM responds in English to Hinglish, dialogue_manager rejects the mismatch
        with patch("conversational_ai.dialogue_manager.call_local_llm", return_value="It must be really frustrating when nothing makes sense."):
            guarded = run_conversational_turn(
                user_msg="Main kya karoon yaar mujhe kuch samajh nahi aa raha hai is wajah se.",
                history=[],
                safety=screen_input("Main kya karoon yaar mujhe kuch samajh nahi aa raha hai is wajah se."),
                llm_endpoint="http://127.0.0.1:11434",
                allow_local_qwen3=False,
            )
            self.assertEqual(detect_language(guarded["reply"]), "hinglish")
            self.assertEqual(guarded["engine"], "hybrid_builtin")


if __name__ == "__main__":
    unittest.main()
