"""Unified multilingual emotion inference API for Serene: `analyze_emotion(text, conversation_context=None)`.

Loads the best available model WITHOUT retraining on startup:
  1. Fine-tuned MuRIL checkpoint (`models/muril_emotion/`) if present
  2. Fine-tuned XLM-RoBERTa checkpoint (`models/xlmr_emotion/`) if present
  3. Local trained multilingual ensemble (`models/multilingual_emotion_model.joblib`)

Uses per-class calibrated thresholds from `multilingual_ml/emotion_thresholds.json` (never blindly 0.5).
Fixes `EmotionUnclear` false alarms on Hinglish, Roman Hindi, typos (`parashan`, `bhot`, `kr rha hu`),
short messages, and informal chat grammar.

Separate from the chatbot generator and strictly separate from the crisis safety guard.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from app.ai.safety import screen_input
from multilingual_ml.hinglish_normalizer import (
    detect_language_detailed,
    extract_user_name,
    normalize_hinglish_text,
)

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = Path(__file__).resolve().parent
THRESHOLDS_PATH = PKG_DIR / "emotion_thresholds.json"
MAPPING_PATH = PKG_DIR / "emotion_label_mapping.json"

_lock = threading.Lock()
_cached_thresholds: dict[str, Any] | None = None
_cached_mapping: dict[str, Any] | None = None
_cached_hf: dict[str, Any] | None = None

_USER_NEED_MAP = {
    "Academic Stress": "Breaking exams into calm, manageable steps and reassurance",
    "Stress": "Grounding pause and narrowing down the biggest pressure",
    "Anxiety": "Gentle reassurance, slow breathing, and identifying the core worry",
    "Fear": "Safety, clarity, and separating present reality from worst-case fears",
    "Sadness": "Warm validation and safe space to express what hurts",
    "Loneliness": "Feeling genuinely heard and exploring small steps toward connection",
    "Anger": "Space to pause, feel heard, and release frustration safely",
    "Guilt & Shame": "Self-compassion and non-judgmental reflection",
    "Hopelessness": "Compassionate presence and connecting with supportive people",
    "Jealousy & Envy": "Non-judgmental space to step back from comparison",
    "Emotional Exhaustion": "Permission to rest and reduce non-urgent load",
    "Overthinking": "Untangling repeating thoughts into what is controllable",
    "Confusion": "Slowing down and naming one clear next detail",
    "Emotional Numbness": "Low-pressure gentle presence without forcing big feelings",
    "Happiness": "Celebrating and savoring what feels good right now",
    "Excitement": "Channeling positive energy steadily",
    "Love & Connection": "Appreciating warmth and meaningful relationships",
    "Gratitude": "Reflecting on what brought quiet appreciation",
    "Hope & Optimism": "Holding onto encouragement with a realistic next step",
    "Calm & Relief": "Protecting this steadier, peaceful pace",
    "Neutral": "Open, low-pressure conversation",
}

_EXAM_RE = re.compile(
    r"\b(exam|exams|padhai|paper|papers|viva|test|syllabus|marks|result|semester|college|assignment|midterm|finals?)\b|परीक्षा|एग्जाम|पढ़ाई",
    re.I,
)
_DISTRESS_RE = re.compile(
    r"\b(pareshan|tension|stress|stressed|worried|worry|anxiety|anxious|darr|dar|ghabrahat|bechaini|overwhelmed|bojh|pressure)\b|परेशान|तनाव|चिंता|घबराहट|बेचैनी",
    re.I,
)
_LOW_INTENSITY_RE = re.compile(
    r"\b(thoda|thodi|halka|halki|a\s+little|a\s+bit|slightly|somewhat|mild|maybe)\b|थोड़ा|थोड़ी|हल्का",
    re.I,
)
_HIGH_INTENSITY_RE = re.compile(
    r"\b(bahut\s+zyada|bilkul\s+toot|toot\s+gay[aei]|cannot\s+handle|can'?t\s+stop|unbearable|completely\s+broken|panic|extreme(?:ly)?|suicid\w*|die|hurt\s+myself|zero\s+energy)\b|टूट\s*गया|टूट\s*गई|बर्दाश्त\s+नहीं",
    re.I,
)


def _load_thresholds() -> dict[str, Any]:
    global _cached_thresholds
    if _cached_thresholds is None:
        with open(THRESHOLDS_PATH, encoding="utf-8") as fh:
            _cached_thresholds = json.load(fh)
    return _cached_thresholds


def _load_mapping() -> dict[str, Any]:
    global _cached_mapping
    if _cached_mapping is None:
        with open(MAPPING_PATH, encoding="utf-8") as fh:
            _cached_mapping = json.load(fh)
    return _cached_mapping


def _try_load_transformer() -> dict[str, Any] | None:
    """Load the best-performing fine-tuned MuRIL or XLM-R checkpoint if validated.

    Selects models only when evaluated performance exceeds the quality gate (`test_macro_f1 >= 0.35`)
    compared to our local ensemble, unless `MULTILINGUAL_FORCE_TRANSFORMER=1` is explicitly set.
    """
    global _cached_hf
    if _cached_hf is not None:
        return _cached_hf if _cached_hf.get("ok") else None

    force = os.getenv("MULTILINGUAL_FORCE_TRANSFORMER", "0") == "1"
    with _lock:
        candidates: list[tuple[float, str]] = []
        for folder in ("muril_emotion", "xlmr_emotion"):
            ckpt = ROOT / "models" / folder
            cfg_file = ckpt / "label_config.json"
            if not cfg_file.exists():
                continue
            metrics_file = ckpt / "metrics.json"
            score = 0.0
            if metrics_file.exists():
                try:
                    score = float(json.loads(metrics_file.read_text(encoding="utf-8")).get("test_macro_f1") or 0.0)
                except Exception:
                    score = 0.0
            if force or score >= 0.35:
                candidates.append((score, folder))

        # Pick the highest-scoring validated transformer checkpoint
        for _score, folder in sorted(candidates, reverse=True):
            ckpt = ROOT / "models" / folder
            cfg_file = ckpt / "label_config.json"
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
                tok = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
                mdl = AutoModelForSequenceClassification.from_pretrained(str(ckpt), local_files_only=True)
                dev = torch.device(
                    "cuda" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
                )
                mdl.to(dev).eval()
                _cached_hf = {"ok": True, "cfg": cfg, "tokenizer": tok, "model": mdl, "device": dev, "folder": folder}
                return _cached_hf
            except Exception:
                continue
        _cached_hf = {"ok": False}
        return None


def _estimate_context_intensity(norm: str, primary: str, raw: str, model_intensity: str | None = None) -> str:
    """Estimate Low | Moderate | High using linguistic context—never length or single probability alone."""
    if _HIGH_INTENSITY_RE.search(norm) or _HIGH_INTENSITY_RE.search(raw):
        return "High"
    if _LOW_INTENSITY_RE.search(norm) and not _HIGH_INTENSITY_RE.search(norm):
        return "Low"
    if primary in ("Neutral", "Calm & Relief") and not _DISTRESS_RE.search(norm):
        return "Low"
    if primary == "Academic Stress":
        return "Moderate"
    if model_intensity in ("Low", "Moderate", "High"):
        return model_intensity
    if _DISTRESS_RE.search(norm):
        return "Moderate"
    return "Low"


def _detect_context_label(norm: str, primary_emotion: str) -> tuple[str, str]:
    """Identify clear emotional context and primary label refinement (e.g. Academic Stress)."""
    has_exam = bool(_EXAM_RE.search(norm))
    has_distress = bool(_DISTRESS_RE.search(norm))
    if has_exam and (has_distress or primary_emotion in ("Stress", "Anxiety", "Fear", "Overthinking")):
        return "Academic Stress", "Exams and academic pressure"
    if re.search(r"\b(work|office|boss|deadline|job|manager|promotion|client)\b|ऑफिस|नौकरी|काम\s+का\s+दबाव", norm):
        return primary_emotion, "Work and deadline pressure"
    if re.search(r"\b(breakup|partner|relationship|boyfriend|girlfriend|wife|husband|miss|love)\b|ब्रेकअप|रिश्ते|प्यार", norm):
        return primary_emotion, "Relationships and emotional connection"
    if re.search(r"\b(family|parents|ghar|mom|dad|mother|father|sister|brother)\b|परिवार|माता|पिता|घर", norm):
        return primary_emotion, "Family expectations and dynamics"
    if re.search(r"\b(akela|lonely|alone|friends?|dost|nobody|koi\s+samajhta\s+nahi)\b|अकेला|दोस्त", norm):
        return primary_emotion, "Social connection and belonging"
    if re.search(r"\b(sleep|neend|tired|thak|exhausted|burnout|dimag\s+thak)\b|नींद|थक|बर्नआउट", norm):
        return primary_emotion, "Mental energy and rest"
    return primary_emotion, "Everyday emotional check-in"


def analyze_emotion(
    text: str,
    conversation_context: list[dict[str, Any]] | None = None,
    *,
    safety: Any = None,
    hinglish_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze English, Hindi, Roman Hindi, or Hinglish text into structured emotional output.

    Preserves the caller's original text untouched. Uses calibrated per-class thresholds.
    """
    raw = str(text or "").strip()
    lang_info = detect_language_detailed(raw)
    norm = normalize_hinglish_text(raw)
    if safety is None:
        safety = screen_input(raw)
    user_name = extract_user_name(raw)

    # Separate crisis safety layer ALWAYS takes priority over emotion classification
    if safety.is_crisis:
        return {
            "primary_emotion": "Crisis Support Needed",
            "secondary_emotions": [],
            "emotion_probabilities": {},
            "intensity": "High",
            "language": lang_info["language"],
            "chat_language": lang_info["chat_language"],
            "script": lang_info["script"],
            "confidence": None,
            "is_uncertain": False,
            "emotional_context": "Potential self-harm, suicide, or immediate safety concern",
            "user_need": "Immediate compassionate human support and crisis resources",
            "safety_flag": "imminent" if safety.is_imminent else "crisis",
            "user_name": user_name,
            "normalized_text": norm,
            "model_version": "safety_guard_v2",
            "backend": "safety_support_guard",
        }

    thresholds_doc = _load_thresholds()
    per_cls_th: dict[str, float] = thresholds_doc.get("per_class_thresholds", {})
    default_th = float(thresholds_doc.get("default_threshold", 0.42))
    unc_th = float(thresholds_doc.get("uncertainty_threshold", 0.28))
    mapping = _load_mapping()
    display_names: dict[str, str] = mapping["display_names"]

    # Try fine-tuned MuRIL / XLM-R checkpoint first, else local trained ensemble
    hf = _try_load_transformer()
    probs: dict[str, float] = {}
    model_intensity: str | None = None
    backend = "local_fallback"
    model_version = "fallback-v1"

    if hf is not None:
        import torch

        cfg = hf["cfg"]
        classes = cfg["classes"]
        txt_in = norm if cfg.get("use_normalized") else raw
        enc = hf["tokenizer"](txt_in, truncation=True, max_length=int(cfg.get("max_length", 160)), return_tensors="pt")
        enc = {k: v.to(hf["device"]) for k, v in enc.items()}
        with torch.no_grad():
            logits = hf["model"](**enc).logits.cpu().numpy()[0]
        arr = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        probs = {cls: round(float(arr[i]), 4) for i, cls in enumerate(classes)}
        per_cls_th = cfg.get("per_class_thresholds", per_cls_th)
        backend = f"transformer:{hf['folder']}"
        model_version = cfg.get("model_version", hf["folder"])
    else:
        from app.ai.multilingual_model import predict_multilingual

        # Feed normalized Roman-Hindi text to model ONLY as a separate copy so typos like "parashan"/"bhot" hit accurately
        ml = predict_multilingual(norm if lang_info["script"] == "latin" and lang_info["language"] != "english" else raw)
        if ml is not None:
            probs = dict(ml["emotion_probabilities"])
            model_intensity = ml.get("intensity")
            backend = ml["backend"]
            model_version = ml["model_version"]

    # Also apply explicit contextual Hinglish disambiguation (fixes EmotionUnclear on typos/slang/mixed!)
    if hinglish_info is None:
        from app.ai.hinglish_nlp import analyze_hinglish_context

        hinglish_info = analyze_hinglish_context(raw)
    hl_ctx = hinglish_info
    if hl_ctx.get("matched") and not hl_ctx.get("is_casual"):
        p_label = hl_ctx.get("primary_emotion")
        s_label = hl_ctx.get("secondary_emotion")
        # Map display label back to canonical key to softly boost calibrated score if model missed typo/slang
        disp_to_key = {v.lower(): k for k, v in display_names.items()}
        if p_label:
            pk = disp_to_key.get(p_label.lower())
            if pk == "stress" or p_label == "Academic Stress":
                pk = "stress"
            if pk:
                probs[pk] = round(max(probs.get(pk, 0.0), 0.72), 4)
        if s_label:
            sk = disp_to_key.get(s_label.lower())
            if sk:
                probs[sk] = round(max(probs.get(sk, 0.0), 0.54), 4)

    # Multi-label threshold selection using per-class calibrated thresholds (never hardcoded 0.5!)
    if probs:
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_key, top_conf = ranked[0]
        passing = [
            k for k, p in ranked
            if p >= float(per_cls_th.get(k, default_th)) and (k != "neutral" or top_key == "neutral")
        ]
        if not passing:
            passing = [top_key]
        primary_key = passing[0]
        secondary_keys = [k for k in passing[1:4] if k != "neutral"]
    else:
        primary_key, top_conf, secondary_keys = "neutral", 0.35, []

    primary_disp = display_names.get(primary_key, primary_key.replace("_", " ").title())
    secondary_disp = [display_names.get(k, k.replace("_", " ").title()) for k in secondary_keys]

    # Contextual refinement: e.g., Stress/Anxiety + Exam -> Academic Stress + Anxiety
    primary_disp, emotional_context = _detect_context_label(norm, primary_disp)
    if primary_disp == "Academic Stress" and "Anxiety" not in secondary_disp and _DISTRESS_RE.search(norm):
        secondary_disp.insert(0, "Anxiety")
        secondary_disp = secondary_disp[:3]

    # Mixed exam tension + excitement ("exams ko lekar tension hai but main excited bhi hu")
    if _EXAM_RE.search(norm) and re.search(r"\b(excited|josh|khush|happy)\b|उत्साहित|खुश", norm):
        if "Stress" not in secondary_disp and primary_disp != "Academic Stress":
            secondary_disp.append("Stress")
        if "Excitement" not in secondary_disp and primary_disp != "Excitement":
            secondary_disp.append("Excitement")
        if "Anxiety" not in secondary_disp and primary_disp != "Anxiety":
            secondary_disp.append("Anxiety")
        if primary_disp in ("Excitement", "Happiness"):
            primary_disp = "Anxiety"
            secondary_disp = ["Stress", "Excitement"]
        secondary_disp = [s for s in secondary_disp if s != primary_disp][:3]

    # Never emit EmotionUnclear just because text is Hinglish, Roman Hindi, typo-ridden, or short!
    is_uncertain = bool(
        top_conf < unc_th
        and not hl_ctx.get("matched")
        and not _DISTRESS_RE.search(norm)
        and not _EXAM_RE.search(norm)
    )
    if is_uncertain and primary_key == "neutral":
        primary_disp = "Neutral"

    intensity = _estimate_context_intensity(norm, primary_disp, raw, model_intensity=model_intensity)
    # Honor explicit calm/moderate academic distress even when model intensity says Low
    if hl_ctx.get("matched") and hl_ctx.get("intensity") in ("Low", "Moderate", "High"):
        if not _HIGH_INTENSITY_RE.search(norm) and not _LOW_INTENSITY_RE.search(norm):
            intensity = hl_ctx["intensity"]

    return {
        "primary_emotion": primary_disp,
        "secondary_emotions": secondary_disp,
        "emotion_probabilities": dict(sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:8]),
        "intensity": intensity,
        "language": lang_info["language"],
        "chat_language": lang_info["chat_language"],
        "script": lang_info["script"],
        "mix_style": lang_info.get("mix_style", "pure_english"),
        "confidence": round(float(top_conf), 4),
        "is_uncertain": is_uncertain,
        "emotional_context": emotional_context,
        "user_need": _USER_NEED_MAP.get(primary_disp, "Compassionate listening and clarity"),
        "safety_flag": safety.level,
        "user_name": user_name,
        "normalized_text": norm,
        "model_version": model_version,
        "backend": backend,
    }
