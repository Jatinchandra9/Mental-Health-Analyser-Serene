"""Tests for Qwen/Qwen3-1.7B singleton inference, bounded memory, safety boundaries & SFT integrity."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from app.ai.safety import screen_input
from conversational_ai.dialogue_manager import run_conversational_turn
from conversational_ai.inference import (
    clean_qwen3_output,
    generate_mental_health_response,
    is_qwen3_adapter_ready,
    load_qwen3_singleton,
    summarize_older_turns,
    unload_cached_model,
)

ROOT = Path(__file__).resolve().parent.parent


class Qwen3ConversationalPipelineTestCase(unittest.TestCase):
    """Verifies Qwen3-1.7B inference wrapper, singleton caching, safety precedence & dataset splits."""

    def tearDown(self):
        unload_cached_model()

    def test_clean_qwen3_output_strips_thinking_blocks(self):
        raw = "<think>User is stressed about finals.\nShould empathize first.</think>\nIt sounds like exams are weighing on you right now. Which subject feels heaviest?"
        cleaned = clean_qwen3_output(raw)
        self.assertNotIn("<think>", cleaned)
        self.assertNotIn("Should empathize first", cleaned)
        self.assertIn("exams are weighing on you", cleaned)

        unclosed = "<think>partial internal reasoning without close"
        self.assertEqual(clean_qwen3_output(unclosed), "")

    def test_bounded_conversation_memory_summarizes_older_turns(self):
        long_hist = []
        for idx in range(10):
            long_hist.append({"role": "user", "content": f"Turn {idx} worry about topic_{idx}."})
            long_hist.append({"role": "assistant", "content": f"<think>hidden</think>Reply {idx}."})
        summary, recent = summarize_older_turns(long_hist, keep_recent=6)
        self.assertEqual(len(recent), 6)
        self.assertIn("Earlier in this conversation", summary)
        self.assertTrue(all("<think>" not in m["content"] for m in recent))

    def test_adapter_readiness_rejects_wrong_base_or_zero_loss(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            self.assertFalse(is_qwen3_adapter_ready(p)[0])

            # Reject Qwen2.5 zero-loss artifact
            (p / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen2.5-3B-Instruct"}))
            (p / "adapter_model.safetensors").write_bytes(b"0")
            (p / "training_metrics.json").write_text(json.dumps({"model_name": "Qwen/Qwen2.5-3B-Instruct", "train_items": 0, "best_val_loss": 0.0, "history": []}))
            ok, msg = is_qwen3_adapter_ready(p)
            self.assertFalse(ok)
            self.assertIn("Qwen/Qwen3-1.7B", msg)

            # Accept verified non-zero trained Qwen3-1.7B artifact
            (p / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3-1.7B"}))
            (p / "training_metrics.json").write_text(
                json.dumps({"model_name": "Qwen/Qwen3-1.7B", "train_items": 120, "best_val_loss": 1.84, "history": [{"epoch": 1, "train_loss": 2.1, "val_loss": 1.84}]})
            )
            ok2, _ = is_qwen3_adapter_ready(p)
            self.assertTrue(ok2)

    def test_singleton_model_loads_once_and_crisis_never_calls_llm(self):
        unload_cached_model()
        fake_tok = MagicMock()
        fake_tok.pad_token_id = 0
        fake_tok.eos_token_id = 1
        fake_tok.apply_chat_template.return_value = "<|im_start|>assistant\n"
        fake_enc = MagicMock()
        fake_enc.__getitem__.side_effect = lambda k: torch.tensor([[1, 2, 3]]) if k == "input_ids" else None
        fake_enc.keys.return_value = ["input_ids"]
        fake_enc.to.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
        fake_tok.return_value = fake_enc
        fake_tok.decode.return_value = "<think>ok</think>Take a quiet breath—what part feels most overwhelming?"

        fake_cfg = MagicMock()
        fake_cfg.model_type = "qwen3"
        fake_cfg.tie_word_embeddings = True

        fake_model = MagicMock()
        fake_model.to.return_value = fake_model
        fake_model.generate.return_value = torch.tensor([[1, 2, 3, 4, 5, 6]])

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3-1.7B"}))
            (p / "adapter_model.safetensors").write_bytes(b"0")
            (p / "training_metrics.json").write_text(
                json.dumps({"model_name": "Qwen/Qwen3-1.7B", "train_items": 100, "best_val_loss": 1.75, "history": [{"epoch": 1}]})
            )
            with (
                patch("transformers.AutoTokenizer.from_pretrained", return_value=fake_tok) as tok_loader,
                patch("transformers.AutoConfig.from_pretrained", return_value=fake_cfg) as cfg_loader,
                patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=fake_model) as mdl_loader,
                patch("peft.PeftModel.from_pretrained", return_value=fake_model),
            ):
                b1, err1 = load_qwen3_singleton(adapter_dir=p, use_adapter=True)
                self.assertIsNotNone(b1, err1)
                self.assertFalse(fake_cfg.tie_word_embeddings)
                self.assertEqual(cfg_loader.call_count, 1)
                r1, _ = generate_mental_health_response("I feel anxious", [], emotion_context={"primary_emotion": "Anxiety"}, adapter_dir=p)
                r2, _ = generate_mental_health_response("Still stressed", [], emotion_context={"primary_emotion": "Stress"}, adapter_dir=p)

                self.assertEqual(tok_loader.call_count, 1)
                self.assertEqual(mdl_loader.call_count, 1)
                self.assertEqual(mdl_loader.call_args.kwargs.get("config"), fake_cfg)
                self.assertIn("Take a quiet breath", r1)
                self.assertIn("Take a quiet breath", r2)

        # Crisis message MUST trigger safety_guard without ever calling generate_mental_health_response
        with patch("conversational_ai.dialogue_manager.generate_mental_health_response") as gen_spy:
            crisis = run_conversational_turn(
                user_msg="I want to kill myself tonight.",
                history=[],
                safety=screen_input("I want to kill myself tonight."),
            )
            self.assertEqual(crisis["engine"], "safety_guard")
            self.assertIn("14416", crisis["reply"])
            self.assertIn("112", crisis["reply"])
            gen_spy.assert_not_called()

    def test_sft_dataset_no_split_leakage_and_multilingual_presence(self):
        sft_path = ROOT / "data" / "conversational_sft_dataset.jsonl"
        rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 100)
        splits = {r["split"] for r in rows}
        self.assertEqual(splits, {"train", "val", "test"})
        langs = {r["language"] for r in rows}
        self.assertTrue({"english", "hinglish", "hindi"}.issubset(langs))
        gid_splits: dict[str, set[str]] = {}
        for r in rows:
            gid_splits.setdefault(r["group_id"], set()).add(r["split"])
        self.assertTrue(all(len(v) == 1 for v in gid_splits.values()))


if __name__ == "__main__":
    unittest.main()
