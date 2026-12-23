"""Singleton inference engine and bounded conversation memory for Serene (`Qwen/Qwen3-1.7B` + LoRA).

Design rules:
  - Lazy singleton loader protected by a thread lock: NEVER loads during Flask startup and NEVER
    reloads weights per request.
  - Strictly verifies `models/serene_qwen3_lora/` matches base model `Qwen/Qwen3-1.7B` and has valid
    non-zero `training_metrics.json` before activating.
  - Uses Qwen3's chat template with `enable_thinking=False` and strips any residual `<think>...</think>`.
  - Supports Apple Silicon MPS, CUDA, or CPU (with optional dynamic int8 quantization via `SERENE_QUANTIZE_CPU=1`).
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import torch

from app.ai.safety import sanitize_output
from conversational_ai.datasets_pipeline import QWEN3_SYSTEM_PROMPT, build_language_context_note
from multilingual_ml.hinglish_normalizer import detect_language_detailed

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE_MODEL = os.getenv("SERENE_QWEN3_BASE_MODEL", "Qwen/Qwen3-1.7B")
DEFAULT_ADAPTER_DIR = Path(os.getenv("SERENE_QWEN3_ADAPTER_DIR", str(ROOT / "models" / "serene_qwen3_lora")))

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.I)
_THINK_UNCLOSED_RE = re.compile(r"<think>[\s\S]*$", re.I)

_MODEL_LOCK = threading.Lock()
_CACHED_BUNDLE: dict[str, Any] | None = None
_CACHED_KEY: str | None = None


def select_device() -> tuple[torch.device, str]:
    """Choose CUDA, Apple Silicon MPS, or CPU gracefully without assuming CUDA."""
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps"), "mps"
    return torch.device("cpu"), "cpu"


def _resolve_local_hf_snapshot(model_id: str) -> tuple[str, bool]:
    """Return local cached HF snapshot path if present so offline loads skip hub checks."""
    p = Path(model_id)
    if p.exists():
        return str(p), True
    safe_name = "models--" + model_id.replace("/", "--")
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / safe_name / "snapshots"
    if hub_dir.exists():
        snaps = [d for d in sorted(hub_dir.iterdir()) if d.is_dir()]
        if snaps:
            return str(snaps[-1]), True
    return model_id, False


def is_qwen3_adapter_ready(adapter_dir: Path | None = None) -> tuple[bool, str]:
    """Verify a genuinely trained `Qwen/Qwen3-1.7B` LoRA adapter exists on disk."""
    target = adapter_dir or DEFAULT_ADAPTER_DIR
    cfg_path = target / "adapter_config.json"
    metrics_path = target / "training_metrics.json"
    weights_safe = target / "adapter_model.safetensors"
    weights_pt = target / "adapter_model.bin"
    custom_pt = target / "adapter_weights.pt"

    if not cfg_path.exists() and not (target / "lora_config.json").exists():
        return False, "No trained Qwen3 LoRA adapter directory found."
    if not (weights_safe.exists() or weights_pt.exists() or custom_pt.exists()):
        return False, "Adapter weights file is missing."
    if not metrics_path.exists():
        return False, "Missing training_metrics.json proof of training."

    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        base_name = str(metrics.get("model_name") or "")
        if "qwen3-1.7b" not in base_name.lower():
            return False, f"Adapter belongs to '{base_name}', not Qwen/Qwen3-1.7B."
        history = metrics.get("history") or []
        train_items = int(metrics.get("train_items") or 0)
        best_val = float(metrics.get("best_val_loss") or 0.0)
        if not history or train_items <= 0 or best_val <= 0.0:
            return False, "Adapter metrics show 0 trained items or invalid loss."
    except Exception as exc:
        return False, f"Unreadable training metrics: {exc}"

    if cfg_path.exists():
        try:
            acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if "qwen3-1.7b" not in str(acfg.get("base_model_name_or_path") or "").lower():
                return False, "adapter_config.json does not target Qwen/Qwen3-1.7B."
        except Exception as exc:
            return False, f"Unreadable adapter_config.json: {exc}"

    return True, "ready"


def unload_cached_model() -> None:
    """Release cached singleton weights (useful in evaluation comparisons or tests)."""
    global _CACHED_BUNDLE, _CACHED_KEY
    with _MODEL_LOCK:
        _CACHED_BUNDLE = None
        _CACHED_KEY = None


def _checkpoint_has_independent_lm_head(src: str) -> bool | None:
    """Return True if a local safetensors checkpoint stores both embed_tokens and lm_head independently."""
    src_dir = Path(src)
    if not src_dir.is_dir():
        return None
    idx_file = src_dir / "model.safetensors.index.json"
    if idx_file.exists():
        try:
            wmap = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map") or {}
            return "model.embed_tokens.weight" in wmap and "lm_head.weight" in wmap
        except Exception:
            return None
    single_file = src_dir / "model.safetensors"
    if single_file.exists():
        try:
            from safetensors import safe_open

            with safe_open(str(single_file), framework="pt") as sf:
                keys = set(sf.keys())
            return "model.embed_tokens.weight" in keys and "lm_head.weight" in keys
        except Exception:
            return None
    return None


def prepare_qwen3_config(config_source: str, checkpoint_src: str, *, local_only: bool = True) -> Any:
    """Load `AutoConfig` and set `tie_word_embeddings=False` when checkpoint stores both tensors."""
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(config_source, local_files_only=local_only, trust_remote_code=False)
    has_both = _checkpoint_has_independent_lm_head(checkpoint_src)
    is_qwen3 = "qwen3" in str(getattr(config, "model_type", "")).lower()
    if getattr(config, "tie_word_embeddings", True) and (has_both is True or (has_both is None and is_qwen3)):
        config.tie_word_embeddings = False
    return config


def load_qwen3_base_and_tokenizer(
    src: str,
    *,
    dtype: torch.dtype,
    local_only: bool = True,
    tok_source: str | None = None,
    config_source: str | None = None,
) -> tuple[Any, Any]:
    """Shared loader for inference & LoRA training: preserves both checkpoint weights without tie warning."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tok_source or src, local_files_only=local_only, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = prepare_qwen3_config(config_source or src, src, local_only=local_only)
    model = AutoModelForCausalLM.from_pretrained(
        src,
        config=config,
        dtype=dtype,
        low_cpu_mem_usage=True,
        local_files_only=local_only,
        trust_remote_code=False,
    )
    return model, tokenizer


def load_qwen3_singleton(
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    adapter_dir: Path | None = None,
    use_adapter: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    """Thread-safe lazy singleton loader for Qwen/Qwen3-1.7B (+ optional LoRA adapter)."""
    global _CACHED_BUNDLE, _CACHED_KEY
    target_dir = adapter_dir or DEFAULT_ADAPTER_DIR
    cache_key = f"{base_model}|{target_dir if use_adapter else 'base'}"

    with _MODEL_LOCK:
        if _CACHED_BUNDLE is not None and _CACHED_KEY == cache_key:
            return _CACHED_BUNDLE, None

        if use_adapter:
            ready, reason = is_qwen3_adapter_ready(target_dir)
            if not ready:
                return None, reason

        try:
            src, is_local = _resolve_local_hf_snapshot(base_model)
            offline_flag = os.getenv("HF_HUB_OFFLINE") == "1"
            local_only = is_local or offline_flag

            tok_source = str(target_dir) if (use_adapter and (target_dir / "tokenizer.json").exists()) else src
            cfg_source = str(target_dir) if (use_adapter and (target_dir / "config.json").exists()) else src

            device, dev_name = select_device()
            if dev_name == "mps":
                dtype = torch.bfloat16 if getattr(torch.backends.mps, "is_macos_or_newer", lambda *_: True)(14, 0) else torch.float16
            elif dev_name == "cuda":
                dtype = torch.bfloat16
            else:
                dtype = torch.float32

            model, tokenizer = load_qwen3_base_and_tokenizer(
                src,
                dtype=dtype,
                local_only=local_only,
                tok_source=tok_source,
                config_source=cfg_source,
            )

            if use_adapter:
                from peft import PeftModel

                model = PeftModel.from_pretrained(model, str(target_dir), is_trainable=False)

            if dev_name == "cpu" and os.getenv("SERENE_QUANTIZE_CPU", "0") == "1":
                model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)

            model.to(device)
            model.eval()

            _CACHED_BUNDLE = {
                "tokenizer": tokenizer,
                "model": model,
                "device": device,
                "device_name": dev_name,
                "base_model": base_model,
                "use_adapter": use_adapter,
            }
            _CACHED_KEY = cache_key
            return _CACHED_BUNDLE, None
        except Exception as exc:
            return None, f"{exc.__class__.__name__}: {exc}"


def clean_qwen3_output(text: str) -> str:
    """Strip any `<think>...</think>` reasoning blocks, stray replacement chars, and sanitize final reply."""
    cleaned = _THINK_BLOCK_RE.sub("", str(text or ""))
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned).replace("\ufffd", "").strip()
    return sanitize_output(cleaned)


def summarize_older_turns(history: list[dict[str, Any]] | None, keep_recent: int = 6) -> tuple[str, list[dict[str, str]]]:
    """Keep the most recent `keep_recent` turns verbatim and compact earlier turns into 2 sentences."""
    cleaned: list[dict[str, str]] = []
    for item in history or []:
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            cleaned.append({"role": str(role), "content": clean_qwen3_output(content) if role == "assistant" else content})

    if len(cleaned) <= keep_recent:
        return "", cleaned

    older = cleaned[:-keep_recent]
    recent = cleaned[-keep_recent:]
    older_user = [m["content"].replace("\n", " ").strip() for m in older if m["role"] == "user"]
    if not older_user:
        return "", recent

    snippets = [t[:110].rstrip(" .,;") for t in older_user[-3:]]
    summary = "Earlier in this conversation, the user mentioned: " + "; ".join(snippets) + "."
    return summary, recent


def format_qwen3_prompt(messages: list[dict[str, str]], tokenizer: Any) -> str:
    """Apply Qwen3 ChatML template with `enable_thinking=False` for direct empathetic output."""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def generate_mental_health_response(
    user_message: str,
    conversation_history: list[dict[str, Any]] | None = None,
    emotion_context: dict[str, Any] | None = None,
    *,
    system_prompt: str | None = None,
    rag_notes: list[str] | None = None,
    older_summary: str = "",
    adapter_dir: Path | None = None,
    use_adapter: bool = True,
    max_new_tokens: int = 200,
) -> tuple[str | None, str | None]:
    """
    Generate a conversational response using singleton-cached `Qwen/Qwen3-1.7B` (+ LoRA).

    Returns (reply_text, error_or_status_note). Returns `(None, reason)` if unavailable so
    `dialogue_manager` can fall back cleanly without failing requests.
    """
    bundle, err = load_qwen3_singleton(adapter_dir=adapter_dir, use_adapter=use_adapter)
    if bundle is None:
        return None, err

    tok = bundle["tokenizer"]
    mdl = bundle["model"]
    device = bundle["device"]

    sys_parts = [system_prompt or QWEN3_SYSTEM_PROMPT]
    target_chat_lang = "english"
    if emotion_context:
        target_chat_lang = str(emotion_context.get("chat_language") or "english")
        sys_parts.append(
            build_language_context_note(
                str(emotion_context.get("primary_emotion") or "Neutral"),
                secondary=", ".join(emotion_context.get("secondary_emotions") or []),
                intensity=str(emotion_context.get("intensity") or "Low"),
                chat_language=target_chat_lang,
                detected_language=str(emotion_context.get("language") or target_chat_lang),
                script=str(emotion_context.get("script") or ""),
                mix_style=str(emotion_context.get("mix_style") or ""),
                extra_context=str(emotion_context.get("emotional_context") or ""),
            )
        )

    _, recent = summarize_older_turns(conversation_history, keep_recent=6)
    # Prevent earlier Hinglish/Devanagari turns from pulling 1.7B out of English when user switches to English
    if target_chat_lang == "english" and any(detect_language_detailed(m["content"])["chat_language"] != "english" for m in recent):
        prior_notes = [m["content"][:110].strip() for m in recent if m["role"] == "user"]
        if prior_notes:
            older_summary = (older_summary + " " if older_summary else "") + "Earlier context shared by user (switched now to English): " + "; ".join(prior_notes[-2:])
        recent = []

    if older_summary:
        sys_parts.append(older_summary)
    if rag_notes:
        sys_parts.append("Relevant evidence-based coping notes (use gently only if helpful):\n" + "\n".join(rag_notes[:2]))

    messages = [{"role": "system", "content": "\n\n".join(sys_parts)}]
    messages.extend(recent)
    if not recent or recent[-1]["role"] != "user" or recent[-1]["content"] != user_message:
        messages.append({"role": "user", "content": user_message})

    try:
        prompt_text = format_qwen3_prompt(messages, tok)
        enc = tok(prompt_text, return_tensors="pt", truncation=True, max_length=1024).to(device)
        with torch.no_grad():
            out_ids = mdl.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.35,
                top_p=0.88,
                top_k=25,
                repetition_penalty=1.18,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        gen_tokens = out_ids[0][enc["input_ids"].shape[1] :]
        raw = tok.decode(gen_tokens, skip_special_tokens=True)
        cleaned = clean_qwen3_output(raw)
        if not cleaned or len(cleaned) < 4:
            return None, "Qwen3 generated empty output."
        return cleaned, None
    except Exception as exc:
        return None, f"{exc.__class__.__name__}: {exc}"
