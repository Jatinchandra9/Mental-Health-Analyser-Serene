"""Inference loader for Serene's trained Multilingual Emotion & Intensity Model.

Supports two backends (selected without retraining on server startup):
  1. Local trained multi-label ensemble (`models/multilingual_emotion_model.joblib`, default):
     Dual word + char_wb TF-IDF across Latin & Devanagari scripts + soft-voted Logistic Regression
     and Calibrated LinearSVC + calibrated Intensity classifier (Low | Moderate | High).
  2. Fine-tuned HuggingFace Transformer (`models/multilingual_transformer/`):
     Loaded when `MULTILINGUAL_MODEL_BACKEND=transformer` (requires PyTorch + Transformers weights
     exported by `scripts/train_multilingual_transformer.py`).

Separate from the chatbot generator: this module only classifies emotion, intensity, language mix,
and uncertainty—it never generates conversational replies or clinical diagnoses.
"""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.ai.hinglish_nlp import detect_language, normalize_hinglish

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_JOBLIB_PATH = ROOT / "models" / "multilingual_emotion_model.joblib"
DEFAULT_TRANSFORMER_DIR = ROOT / "models" / "multilingual_transformer"

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")

_CONTEXTUAL_MEANING_MAP = {
    "sadness": "Expressions of sadness, heartbreak, disappointment, or feeling low.",
    "loneliness": "Feeling alone, disconnected, left out, or misunderstood.",
    "anxiety": "Restlessness, nervousness, worry, or uneasy anticipation.",
    "fear": "Apprehension, insecurity, or fear about what might happen.",
    "stress": "Carrying pressure, deadlines, or feeling overwhelmed.",
    "anger": "Anger, frustration, irritation, or feeling wronged.",
    "guilt_shame": "Self-blame, regret, embarrassment, or feeling not good enough.",
    "hopelessness": "Feeling stuck, discouraged, or unsure how things can improve.",
    "jealousy_envy": "Painful comparison, jealousy, or wanting what others have.",
    "exhaustion": "Mental, emotional, or physical fatigue and needing rest.",
    "overthinking": "Thoughts looping repeatedly without easy mental rest.",
    "confusion": "Feeling foggy, uncertain, or torn between options.",
    "numbness": "Feeling emotionally flat, hollow, blank, or low on interest.",
    "happiness": "Joy, delight, cheerfulness, or feeling genuinely good.",
    "excitement": "Energy, motivation, inspiration, or looking forward to something.",
    "love_connection": "Warmth, affection, belonging, or feeling deeply supported.",
    "gratitude": "Thankfulness and appreciation for help or good moments.",
    "hope_optimism": "Hopefulness, confidence, pride, or belief in brighter days.",
    "calm_relief": "Peace, steadiness, relief, or comfortable quiet solitude.",
    "neutral": "Everyday conversational or factual wording without strong emotion.",
}

_lock = threading.Lock()
_cached_joblib: dict[str, Any] | None = None
_cached_joblib_path: Path | None = None
_cached_transformer: dict[str, Any] | None = None


def preprocess_for_model(text: str) -> str:
    """Negation-, sarcasm-, solitude- & script-preserving preprocessing matching training."""
    raw = str(text or "").strip().lower()
    if not raw:
        return ""
    raw = re.sub(r"http\S+|www\.\S+", " ", raw)
    norm = normalize_hinglish(raw)
    tokens = re.findall(r"[\w'\u0900-\u097F]+", norm)
    neg_triggers = {
        "not", "no", "never", "don't", "dont", "nothing", "nahi", "nahin", "nhi", "नहीं", "ना",
    }
    augmented = list(tokens)
    for idx, tok in enumerate(tokens):
        if tok in neg_triggers:
            if idx > 0:
                augmented.append(f"neg_prev_{tokens[idx - 1]}")
            if idx + 1 < len(tokens):
                augmented.append(f"neg_next_{tokens[idx + 1]}")
            if idx + 2 < len(tokens) and tokens[idx + 1] in {"at", "all", "really", "very", "feel", "feeling", "bilkul"}:
                augmented.append(f"neg_next_{tokens[idx + 2]}")
    if re.search(r"\b(wow|oh\s+great|just\s+great|just\s+love|thrilled|wah|mast)\b|वाह|शानदार|बढ़िया", norm) and re.search(
        r"\b(kharab|bigad|ruined|fell\s+apart|crash|broken|worst|bekaar|nothing\s+works)\b|खराब|बेकार|बिगड़",
        norm,
    ):
        augmented.append("__contrast_sarcasm__")
    if re.search(r"\b(alone|akela|akele|by\s+myself)\b|अकेला|अकेले", norm) and re.search(
        r"\b(peaceful|enjoying|achha\s+lag|sukoon|calm|shanti|comfort)\b|अच्छा\s+लग|सुकून|शांति",
        norm,
    ):
        augmented.append("__positive_solitude__")
    return " ".join(augmented)


def compute_language_mixture(text: str) -> dict[str, Any]:
    """Return detected primary language and approximate Latin / Devanagari script mixture."""
    raw = str(text or "")
    deva = len(_DEVANAGARI_RE.findall(raw))
    latin = len(_LATIN_RE.findall(raw))
    total = max(deva + latin, 1)
    lang = detect_language(raw)
    return {
        "language": lang,
        "latin_ratio": round(latin / total, 3),
        "devanagari_ratio": round(deva / total, 3),
        "is_code_switched": bool(lang == "hinglish" or (deva > 0 and latin > 0)),
    }


def _load_joblib_bundle(path: Path = DEFAULT_JOBLIB_PATH) -> dict[str, Any] | None:
    global _cached_joblib, _cached_joblib_path
    with _lock:
        if _cached_joblib is not None and _cached_joblib_path == path:
            return _cached_joblib
        if not path.exists():
            return None
        try:
            bundle = joblib.load(path)
            _cached_joblib = bundle
            _cached_joblib_path = path
            return bundle
        except Exception:
            return None


def _load_transformer_bundle(model_dir: Path = DEFAULT_TRANSFORMER_DIR) -> dict[str, Any] | None:
    global _cached_transformer
    if os.getenv("MULTILINGUAL_MODEL_BACKEND", "auto").lower() != "transformer":
        return None
    with _lock:
        if _cached_transformer is not None:
            return _cached_transformer
        cfg_path = model_dir / "label_config.json"
        if not cfg_path.exists():
            return None
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            with open(cfg_path, encoding="utf-8") as fh:
                cfg = json.load(fh)
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
            model = AutoModelForSequenceClassification.from_pretrained(str(model_dir), local_files_only=True)
            model.eval()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)
            _cached_transformer = {"cfg": cfg, "tokenizer": tokenizer, "model": model, "device": device}
            return _cached_transformer
        except Exception:
            return None


def get_multilingual_model_info() -> dict[str, Any]:
    """Return metadata describing the active multilingual emotion model backend."""
    tr = _load_transformer_bundle()
    if tr is not None:
        cfg = tr["cfg"]
        return {
            "available": True,
            "backend": "transformer",
            "model_version": cfg.get("model_version", "transformer-v1"),
            "base_model": cfg.get("base_model"),
            "num_classes": len(cfg.get("classes", [])),
        }
    jb = _load_joblib_bundle()
    if jb is not None:
        return {
            "available": True,
            "backend": jb.get("architecture", "multilingual_tfidf"),
            "model_version": jb.get("model_version", "ml-emotion-v1"),
            "dataset_version": jb.get("dataset_version"),
            "num_classes": len(jb.get("classes", [])),
        }
    return {"available": False, "backend": None, "model_version": None, "num_classes": 0}


def _aggregate_to_5(probs: np.ndarray, classes: list[str], canonical_to_5: dict[str, str]) -> dict[str, float]:
    """Aggregate 20 multi-label probabilities into 5 core emotion buckets without class-count bias.

    Uses bucket max (not naive sum) so a 6-subclass bucket like `joy` or `sadness` does not
    drown out the single-subclass `neutral` bucket through background noise accumulation.
    """
    out = {"sadness": 0.0, "fear": 0.0, "anger": 0.0, "joy": 0.0, "neutral": 0.0}
    for idx, cls in enumerate(classes):
        target = canonical_to_5.get(cls, "neutral")
        p = float(probs[idx])
        if p > out[target]:
            out[target] = p
    total = sum(out.values())
    if total > 0:
        out = {k: round(v / total, 4) for k, v in out.items()}
    return out


def predict_multilingual(text: str) -> dict[str, Any] | None:
    """Predict multi-label emotions, intensity, language mixture & uncertainty for EN/Hinglish/Hindi."""
    raw = str(text or "").strip()
    if not raw:
        return None

    lang_mix = compute_language_mixture(raw)
    secondary_floor = 0.28

    # Optional fine-tuned transformer backend when explicitly enabled & present
    tr = _load_transformer_bundle()
    if tr is not None:
        import torch

        cfg = tr["cfg"]
        classes: list[str] = cfg["classes"]
        display_names: dict[str, str] = cfg.get("display_names", {})
        c25: dict[str, str] = cfg.get("canonical_to_5", {})
        enc = tr["tokenizer"](
            raw,
            truncation=True,
            max_length=int(cfg.get("max_len", 160)),
            return_tensors="pt",
        )
        enc = {k: v.to(tr["device"]) for k, v in enc.items()}
        with torch.no_grad():
            logits = tr["model"](**enc).logits.cpu().numpy()[0]
        temp = float(cfg.get("temperature", 1.0))
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits / max(temp, 0.1), -30.0, 30.0)))
        threshold = float(cfg.get("threshold", 0.42))
        unc_th = float(cfg.get("uncertainty_threshold", 0.35))
        backend_name = f"transformer:{cfg.get('base_model', 'local')}"
        model_version = cfg.get("model_version", "transformer-v1")
        intensity = "Moderate"
        intensity_probs = {"Low": 0.2, "Moderate": 0.6, "High": 0.2}
    else:
        bundle = _load_joblib_bundle()
        if bundle is None:
            return None
        classes = bundle["classes"]
        display_names = bundle.get("display_names", {})
        c25 = bundle.get("canonical_to_5", {})
        prep = preprocess_for_model(raw)
        X = bundle["vectorizer"].transform([prep])
        clf = bundle["emotion_classifier"]
        if isinstance(clf, tuple):
            probs = 0.6 * np.asarray(clf[0].predict_proba(X)[0], dtype=float) + 0.4 * np.asarray(
                clf[1].predict_proba(X)[0], dtype=float
            )
        else:
            probs = np.asarray(clf.predict_proba(X)[0], dtype=float)
        threshold = float(bundle.get("threshold", 0.45))
        unc_th = float(bundle.get("uncertainty_threshold", 0.30))
        backend_name = str(bundle.get("architecture", "multilingual_tfidf"))
        model_version = str(bundle.get("model_version", "ml-emotion-v1"))

        # Dedicated calibrated intensity prediction
        X_int = bundle["intensity_vectorizer"].transform([prep])
        int_clf = bundle["intensity_classifier"]
        int_raw = int_clf.predict_proba(X_int)[0]
        int_classes = list(int_clf.classes_)
        intensity_probs = {str(c): round(float(p), 4) for c, p in zip(int_classes, int_raw)}
        intensity = str(int_classes[int(np.argmax(int_raw))])
        if intensity not in ("Low", "Moderate", "High"):
            intensity = "Moderate"

    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    primary_key = classes[top_idx]
    top_conf = float(probs[top_idx])

    sec_cutoff = max(secondary_floor, threshold * 0.72)
    secondary_keys = [
        classes[int(i)]
        for i in order[1:4]
        if float(probs[int(i)]) >= sec_cutoff and classes[int(i)] != "neutral"
    ]

    prob_map = {classes[int(i)]: round(float(probs[int(i)]), 4) for i in order}
    is_uncertain = bool(top_conf < unc_th)
    meaning = _CONTEXTUAL_MEANING_MAP.get(primary_key, "Emotional reflection inferred from your message wording.")

    return {
        "primary_key": primary_key,
        "primary_emotion": display_names.get(primary_key, primary_key.replace("_", " ").title()),
        "secondary_keys": secondary_keys,
        "secondary_emotions": [display_names.get(k, k.replace("_", " ").title()) for k in secondary_keys],
        "emotion_probabilities": prob_map,
        "intensity": intensity,
        "intensity_probs": intensity_probs,
        "language": lang_mix["language"],
        "language_mixture": lang_mix,
        "confidence": round(top_conf, 4),
        "is_uncertain": is_uncertain,
        "contextual_meaning": meaning,
        "emotion_5": _aggregate_to_5(probs, classes, c25),
        "model_version": model_version,
        "backend": backend_name,
    }
