"""Dual-branch Emotion & Distress Analyzer matching the Serene architecture.

Branch A (Emotion detection):
  - Uses `j-hartmann/emotion-english-distilroberta-base` when cached locally
    (or when ENABLE_HF_DOWNLOAD=1).
  - Otherwise falls back smoothly to a calibrated hybrid lexicon + ML scorer
    producing normalized percentages across sadness, fear, anger, joy, and neutral.

Branch B (Distress indicator):
  - Uses the trained TF-IDF + Random Forest / Logistic Regression DepSeverity model.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.ai.inference import clean_text, predict_chat_stage
from app.ai.model_loader import ModelRegistry
from app.ai.multilingual_model import predict_multilingual
from app.ai.safety import sanitize_output, screen_input

EMOTION_ORDER = ["sadness", "fear", "anger", "joy", "neutral"]
# Strictly monochromatic Sage Green shades for charts & visualization
EMOTION_COLORS = {
    "sadness": "#253D32",
    "fear": "#496B57",
    "anger": "#5E806A",
    "joy": "#789A83",
    "neutral": "#B5CCBA",
}

HF_MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"

# Weighted lexical cues for fast offline emotion probability estimation
EMOTION_LEXICON: dict[str, dict[str, float]] = {
    "sadness": {
        "sad": 2.2, "depressed": 2.8, "hopeless": 3.0, "empty": 2.0, "lonely": 2.4,
        "alone": 1.4, "cry": 2.2, "crying": 2.4, "tears": 2.0, "grief": 2.6,
        "heartbroken": 2.8, "worthless": 3.0, "numb": 2.2, "tired": 1.1,
        "exhausted": 1.6, "unhappy": 2.2, "down": 1.2, "hurt": 1.8, "pain": 1.6,
        "miss": 1.1, "regret": 1.7, "failure": 2.0, "guilty": 1.9, "lost": 1.4,
        "miserable": 2.6, "heavy": 1.4, "broken": 2.3, "give up": 2.6,
        # Hindi & Hinglish cues
        "उदास": 2.6, "दुखी": 2.6, "अकेला": 2.4, "अकेली": 2.4, "निराश": 2.5, "रो": 1.6,
        "udaas": 2.4, "dukhi": 2.4, "akela": 2.2, "akeli": 2.2, "thaka": 1.5,
    },
    "fear": {
        "anxious": 2.6, "anxiety": 2.6, "panic": 3.0, "afraid": 2.5, "scared": 2.5,
        "worried": 2.2, "worry": 2.0, "nervous": 2.0, "terrified": 3.0,
        "overthinking": 2.3, "uncertain": 1.5, "heart racing": 2.8, "dread": 2.5,
        "stressed": 2.0, "stress": 1.8, "overwhelmed": 2.3, "pressure": 1.8,
        "deadline": 1.4, "exam": 1.3, "exams": 1.3, "shaking": 2.2, "fear": 2.6,
        "uneasy": 1.8, "tense": 1.7, "unsafe": 2.4, "can't sleep": 1.6, "sleepless": 1.9,
        # Hindi & Hinglish cues
        "डर": 2.6, "चिंता": 2.5, "तनाव": 2.4, "तनावग्रस्त": 2.6, "घबराहट": 2.6,
        "darr": 2.5, "dar": 2.0, "tension": 2.2, "chinta": 2.3, "ghabrahat": 2.5, "pareshan": 2.1,
    },
    "anger": {
        "angry": 2.7, "mad": 2.2, "furious": 3.0, "frustrated": 2.4, "frustrating": 2.3,
        "annoyed": 2.0, "irritated": 2.1, "hate": 2.6, "resent": 2.4, "unfair": 1.9,
        "fed up": 2.5, "exhausted with": 1.9, "sick of": 2.3, "rage": 3.0,
        "bitter": 2.1, "argument": 1.8, "fight": 1.6, "blaming": 1.8, "scream": 2.3,
        "fuming": 2.7, "aggravated": 2.2, "jealous": 1.8,
        # Hindi & Hinglish cues
        "गुस्सा": 2.7, "क्रोध": 2.7, "नाराज": 2.2, "gussa": 2.6, "naraz": 2.1,
    },
    "joy": {
        "happy": 2.7, "grateful": 2.6, "thankful": 2.5, "glad": 2.1, "calm": 1.9,
        "peaceful": 2.2, "excited": 2.5, "hopeful": 2.4, "hope": 2.0, "proud": 2.5,
        "relieved": 2.3, "better": 1.4, "good": 1.2, "great": 1.8, "love": 2.2,
        "joy": 2.8, "motivated": 2.4, "inspired": 2.3, "progress": 1.8, "smiling": 2.4,
        "confident": 2.1, "productive": 1.9, "content": 2.0, "bright": 1.5,
        # Hindi & Hinglish cues
        "खुश": 2.7, "शांत": 2.1, "आभारी": 2.5, "khush": 2.6, "shant": 2.0,
    },
}

NEGATION_WORDS = {
    "not", "no", "never", "dont", "don't", "doesnt", "doesn't", "didnt", "didn't",
    "cant", "can't", "wont", "won't", "nothing", "none", "hardly", "barely",
    "नहीं", "nahi", "nahin",
}

SARCASM_OPENER_RE = re.compile(r"\b(oh\s+great|just\s+great|just\s+love|love\s+how|so\s+fun|yay\s+another)\b", re.I)
SARCASM_NEGATIVE_RE = re.compile(
    r"\b(sleepless|ceiling|failing|failed|awful|worst|miserable|nightmare|stuck|exhausted|broken|alone|again|ruined)\b",
    re.I,
)

STRESS_INDICATOR_RULES: list[tuple[str, list[str]]] = [
    ("Academic or work pressure", [r"\b(exam|exams|study|studies|deadline|work|assignment|college|job|burnout|pressure)\b"]),
    ("Feeling overwhelmed", [r"\b(overwhelm\w*|too much|can'?t cope|drowning|piling up|stretched thin)\b"]),
    ("Sleep or energy strain", [r"\b(insomnia|can'?t sleep|sleepless|exhausted|fatigue|tired|drained|no energy)\b"]),
    ("Racing thoughts or worry", [r"\b(overthinking|racing thoughts|heart racing|panic|worried|worry|anxious|anxiety)\b"]),
    ("Isolation or disconnection", [r"\b(lonely|alone|isolated|nobody cares|no one listens|disconnected)\b"]),
    ("Frustration or irritability", [r"\b(frustrat\w*|fed up|annoyed|irritated|angry|unfair|sick of)\b"]),
]

POSITIVE_INDICATOR_RULES: list[tuple[str, list[str]]] = [
    ("Hope", [r"\b(hope|hopeful|things will get better|looking forward|optimistic)\b"]),
    ("Gratitude", [r"\b(grateful|thankful|appreciate|blessed|glad)\b"]),
    ("Interest & curiosity", [r"\b(interested|curious|learning|explore|trying|reflect)\b"]),
    ("Motivation & progress", [r"\b(motivated|productive|progress|proud|determined|working on|step forward)\b"]),
    ("Calm & grounding", [r"\b(calm|peaceful|relaxed|breathing|walk|grounded|relieved)\b"]),
    ("Connection & support", [r"\b(friend|family|talking to|support|helped me|reached out)\b"]),
]


@lru_cache(maxsize=1)
def _load_hf_emotion_pipeline():
    """Load DistilRoBERTa emotion pipeline ONLY if cached locally or download explicitly enabled."""
    allow_download = os.getenv("ENABLE_HF_DOWNLOAD", "0") == "1"
    if not allow_download:
        # Guard against transformers attempting network HEAD checks for adapter_config.json when uncached
        safe_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{HF_MODEL_NAME.replace('/', '--')}" / "snapshots"
        if not safe_dir.exists() or not any(p.is_dir() for p in safe_dir.iterdir()):
            return None
    try:
        from transformers import pipeline

        return pipeline(
            "text-classification",
            model=HF_MODEL_NAME,
            top_k=None,
            local_files_only=not allow_download,
        )
    except Exception:
        return None


def _normalize_percentages(scores: dict[str, float]) -> dict[str, int]:
    """Normalize positive emotion weights into integer percentages summing strictly to 100."""
    total = sum(max(0.0, float(v)) for v in scores.values())
    if total <= 0:
        return {"sadness": 0, "fear": 0, "anger": 0, "joy": 0, "neutral": 100}

    raw = {k: (max(0.0, float(scores.get(k, 0.0))) / total) * 100.0 for k in EMOTION_ORDER}
    floored = {k: int(v) for k, v in raw.items()}
    remainder = 100 - sum(floored.values())
    by_frac = sorted(EMOTION_ORDER, key=lambda k: raw[k] - floored[k], reverse=True)
    for k in by_frac[: max(0, remainder)]:
        floored[k] += 1
    return floored


def _detect_emotions_hf(text: str) -> dict[str, float] | None:
    pipe = _load_hf_emotion_pipeline()
    if pipe is None:
        return None
    try:
        raw_out = pipe(text[:1000])[0]
        # Map 7 DistilRoBERTa labels (sadness, joy, anger, fear, neutral, surprise, disgust) -> 5 core labels
        mapped = {k: 0.0 for k in EMOTION_ORDER}
        for item in raw_out:
            label = str(item.get("label", "")).lower()
            score = float(item.get("score", 0.0))
            if label in mapped:
                mapped[label] += score
            elif label == "disgust":
                mapped["anger"] += score * 0.8
            elif label == "surprise":
                mapped["neutral"] += score * 0.5
                mapped["fear"] += score * 0.3
                mapped["joy"] += score * 0.2
        return mapped
    except Exception:
        return None


def _detect_emotions_hybrid(text: str, distress_stage: str, distress_probs: dict[str, float]) -> dict[str, float]:
    """Calibrated offline emotion scorer with negation, sarcasm, Hindi/Hinglish & ML blending."""
    low = text.lower()
    raw = {k: 0.0 for k in EMOTION_ORDER}

    sarcastic = bool(SARCASM_OPENER_RE.search(low) and SARCASM_NEGATIVE_RE.search(low))

    # Pre-tokenize preserving Devanagari words for negation-window checks
    tokens = re.findall(r"[\w'\u0900-\u097F]+", low)

    for emotion, weights in EMOTION_LEXICON.items():
        for phrase, weight in weights.items():
            is_ascii_word = all(ch.isascii() for ch in phrase)
            if " " in phrase:
                pattern = re.escape(phrase)
            elif is_ascii_word:
                pattern = r"\b" + re.escape(phrase) + r"\b"
            else:
                pattern = re.escape(phrase)

            for match in re.finditer(pattern, low):
                # Check 3-token negation window directly preceding this match
                prefix_tokens = re.findall(r"[\w'\u0900-\u097F]+", low[: match.start()])[-3:]
                negated = any(t in NEGATION_WORDS for t in prefix_tokens)

                if emotion == "joy" and (negated or sarcastic):
                    # Flip negated/sarcastic joy into sadness/anger instead of false positive joy!
                    target = "anger" if sarcastic else "sadness"
                    raw[target] += weight * 1.15
                elif emotion in ("sadness", "fear", "anger") and negated:
                    raw["neutral"] += weight * 0.45
                else:
                    raw[emotion] += weight

    if sarcastic:
        raw["anger"] += 1.6
        raw["sadness"] += 1.2
        raw["joy"] = 0.0

    # Blend subtle prior from the trained DepSeverity ML classifier
    sev_signal = (
        distress_probs.get("severe", 0.0) * 1.6
        + distress_probs.get("moderate", 0.0) * 0.9
        + distress_probs.get("mild", 0.0) * 0.35
    )
    min_signal = distress_probs.get("minimum", 0.0)

    # Keep neutral proportional when text has few strong emotional cues
    lex_total = sum(raw[e] for e in ("sadness", "fear", "anger", "joy"))
    if lex_total == 0:
        if distress_stage == "severe" and distress_probs.get("severe", 0.0) >= 0.65:
            raw["sadness"] += 1.4
            raw["fear"] += 0.8
            raw["neutral"] += 1.4
        else:
            raw["neutral"] += 3.2 + min_signal
            raw["sadness"] += 0.55 + sev_signal * 0.25
            raw["fear"] += 0.35 + sev_signal * 0.15
            raw["joy"] += 0.35
    else:
        if raw["joy"] < lex_total * 0.55:
            raw["sadness"] += sev_signal * 0.55
            raw["fear"] += sev_signal * 0.25
        raw["neutral"] += max(0.35, 1.35 * min_signal)

    return raw


def _extract_matches(text: str, rules: list[tuple[str, list[str]]]) -> list[str]:
    low = text.lower()
    found = []
    for label, patterns in rules:
        if any(re.search(pat, low) for pat in patterns):
            found.append(label)
    return found


def _compute_intensity(
    emotions_pct: dict[str, int],
    distress_stage: str,
    safety_level: str,
    text: str,
) -> dict[str, Any]:
    """Compute Low / Moderate / High emotional intensity score (0–100)."""
    neg_pct = emotions_pct["sadness"] + emotions_pct["fear"] + emotions_pct["anger"]
    strong_pct = max(emotions_pct["sadness"], emotions_pct["fear"], emotions_pct["anger"], emotions_pct["joy"])
    exclam = min(text.count("!"), 4) * 3
    stage_bonus = {"minimum": 0, "mild": 10, "moderate": 22, "severe": 35}.get(distress_stage, 0)

    score = min(100, int(round(0.45 * neg_pct + 0.35 * strong_pct + stage_bonus + exclam)))
    if safety_level == "crisis":
        # NEVER generate a simplistic numerical suicide/danger prediction from text
        return {"level": "Urgent", "score": None}
    dominant_bucket = max(EMOTION_ORDER, key=lambda k: emotions_pct[k])
    if (emotions_pct["neutral"] >= 60 or dominant_bucket == "neutral") and safety_level == "safe":
        capped = min(score, 40)
        return {"level": "Moderate" if capped >= 32 else "Low", "score": capped}
    if safety_level == "elevated" or score >= 62 or distress_stage == "severe":
        return {"level": "High", "score": max(score, 62)}
    if score >= 32 or distress_stage == "moderate":
        return {"level": "Moderate", "score": score}
    return {"level": "Low", "score": score}


def _build_mood_summary(
    dominant: str,
    emotions_pct: dict[str, int],
    stress_indicators: list[str],
    positive_indicators: list[str],
) -> str:
    sorted_em = sorted(emotions_pct.items(), key=lambda kv: kv[1], reverse=True)
    second_label, second_pct = sorted_em[1]

    if dominant == "joy" and positive_indicators:
        return f"Your text reflects uplifting signals—especially {', '.join(p.lower() for p in positive_indicators[:2])}."
    if dominant == "neutral":
        return "Your text reads mostly balanced and conversational, with mild emotional signals."

    label_phrase = {
        "sadness": "sadness or low mood",
        "fear": "worry, tension, or uncertainty",
        "anger": "frustration or irritation",
        "joy": "warmth or optimism",
    }.get(dominant, dominant)

    summary = f"Your text contains several expressions of {label_phrase}"
    if second_label != "neutral" and second_pct >= 18:
        summary += f", alongside some {second_label}-related language"
    summary += "."
    if stress_indicators:
        summary += f" Key pressure themes include {stress_indicators[0].lower()}."
    return summary


def _build_suggestions(
    dominant: str,
    intensity_level: str,
    stress_indicators: list[str],
    safety_level: str,
) -> list[dict[str, str]]:
    suggestions: list[dict[str, str]] = []

    if safety_level in ("crisis", "elevated"):
        suggestions.append({
            "title": "Reach out to real support",
            "detail": "If things feel heavy or unsafe, talk with a trusted person or call Tele-MANAS 14416 (India) / 988 (US/Canada).",
        })

    if dominant in ("fear",) or any("overwhelm" in s.lower() or "racing" in s.lower() for s in stress_indicators):
        suggestions.append({
            "title": "4-4-6 breathing exercise",
            "detail": "Inhale slowly for 4 seconds, hold for 4, and exhale gently for 6 seconds. Repeat 4 times.",
        })

    if dominant in ("sadness", "anger"):
        suggestions.append({
            "title": "Unfiltered journaling",
            "detail": "Write down what's sitting on your mind for 5 minutes without editing or judging yourself.",
        })

    if any("pressure" in s.lower() for s in stress_indicators):
        suggestions.append({
            "title": "Take a short reset break",
            "detail": "Step away from screens for 5–10 minutes, stretch, hydrate, and narrow focus to one small task.",
        })

    if any("sleep" in s.lower() for s in stress_indicators):
        suggestions.append({
            "title": "Gentle wind-down routine",
            "detail": "Dim lights and park tomorrow's to-dos on paper 30 minutes before sleeping.",
        })

    if dominant == "joy":
        suggestions.append({
            "title": "Save this steady moment",
            "detail": "Log what helped today in your daily mood log so you can revisit it on tougher days.",
        })

    if not suggestions or (intensity_level == "Low" and len(suggestions) < 2):
        suggestions.append({
            "title": "Mindful check-in",
            "detail": "Pause for one minute, notice how your body feels, and consider discussing this entry in Chat.",
        })

    return suggestions[:4]


def _build_ai_explanation(
    dominant: str,
    emotions_pct: dict[str, int],
    intensity_level: str,
    distress_stage: str,
    positive_indicators: list[str],
    stress_indicators: list[str],
) -> str:
    dom_pct = emotions_pct[dominant]
    if dominant == "neutral":
        text = (
            f"The text reads predominantly neutral ({dom_pct}%), without strong distress wording. "
            "This reflects the phrasing of this specific message rather than your overall wellbeing."
        )
    else:
        tone_map = {
            "minimum": "low",
            "mild": "mild",
            "moderate": "moderate",
            "severe": "high",
        }
        dom_label = "stress and worry" if dominant == "fear" else dominant
        text = (
            f"Your writing contains more {dom_label}-related signals than other emotions "
            f"(overall intensity: {intensity_level.lower()}; everyday stress cues: {tone_map.get(distress_stage, distress_stage)}). "
            "This may reflect how you are expressing yourself in this message, rather than your overall mental state."
        )
    if stress_indicators:
        text += f" Possible stress themes detected: {', '.join(stress_indicators[:2]).lower()}."
    if positive_indicators:
        text += f" Positive signals were also present: {', '.join(positive_indicators[:2]).lower()}."
    return sanitize_output(text)


def analyze_text(
    text: str,
    registry: ModelRegistry,
    *,
    model_key: str = "rf",
    safety: Any = None,
    distress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the full dual-branch Emotion + Distress analysis pipeline."""
    cleaned = clean_text(text)
    if safety is None:
        safety = screen_input(text)

    # Branch B: Existing TF-IDF + Random Forest / Logistic Regression distress model
    if distress is None:
        distress = predict_chat_stage(text, model_key, registry)
    if safety.is_crisis:
        # Suppress numerical probabilities/confidence when crisis or immediate-danger cues appear
        distress = {
            "stage": "crisis_support",
            "confidence": None,
            "probabilities": None,
            "model_used": "Safety Support Guard",
            "crisis_detected": True,
            "suppress_numeric_score": True,
        }
        return {
            "input_preview": "[sensitive text not retained]",
            "cleaned_length": len(cleaned),
            "dominant_emotion": "support_needed",
            "emotions": {},
            "emotion_breakdown": [],
            "emotion_backend": "safety_support_guard",
            "intensity": {"level": "Urgent", "score": None},
            "distress": distress,
            "safety": safety.to_dict(),
            "stress_indicators": ["Immediate support recommended"],
            "positive_indicators": [],
            "mood_summary": (
                "Your message may suggest serious distress or immediate danger. Numerical emotion or "
                "risk scores are intentionally disabled here—please connect with real support right away."
            ),
            "suggestions": [
                {
                    "title": "Emergency services (India: 112)",
                    "detail": "If you are in immediate danger, call 112 (India), 911 (US/Canada), or 999 (UK).",
                },
                {
                    "title": "Tele-MANAS (India: 14416)",
                    "detail": "Call 14416 or 1-800-891-4416 (24×7, free) or 988 (US/Canada) / 111 & 116 123 (UK).",
                },
                {
                    "title": "Contact someone you trust",
                    "detail": "Reach out to a trusted friend, family member, or qualified mental health professional.",
                },
            ],
            "ai_explanation": (
                "Serene never computes a numerical suicide or immediate-danger score from text. "
                "AI responses may be incorrect and cannot replace human or emergency care."
            ),
            "disclaimer": (
                "Verify that crisis and emergency helpline numbers remain operational before live deployment. "
                "Serene is an educational tool and not a substitute for professional care."
            ),
        }

    # Branch A: Trained Multilingual Emotion Model (EN / Hinglish / Roman Hindi / Devanagari)
    # Preserves DistilRoBERTa (if cached/enabled) & offline hybrid strictly as fallbacks—never blindly blended!
    ml_out = predict_multilingual(text)
    if ml_out is not None and (
        ml_out.get("language") in ("hinglish", "hindi")
        or not ml_out.get("is_uncertain")
    ):
        raw_emotions = ml_out["emotion_5"]
        emotion_backend = f"{ml_out['backend']} ({ml_out['model_version']})"
    else:
        hf_scores = _detect_emotions_hf(text)
        if hf_scores is not None:
            raw_emotions = hf_scores
            emotion_backend = HF_MODEL_NAME
        else:
            raw_emotions = _detect_emotions_hybrid(text, distress["stage"], distress["probabilities"])
            emotion_backend = "hybrid_lexicon_tfidf"

    emotions_pct = _normalize_percentages(raw_emotions)
    dominant = max(EMOTION_ORDER, key=lambda k: emotions_pct[k])
    sorted_breakdown = [
        {"emotion": k, "label": k.title(), "percent": emotions_pct[k], "color": EMOTION_COLORS[k]}
        for k in sorted(EMOTION_ORDER, key=lambda e: emotions_pct[e], reverse=True)
    ]

    intensity = _compute_intensity(emotions_pct, distress["stage"], safety.level, text)
    stress_indicators = _extract_matches(text, STRESS_INDICATOR_RULES)
    positive_indicators = _extract_matches(text, POSITIVE_INDICATOR_RULES)
    mood_summary = _build_mood_summary(dominant, emotions_pct, stress_indicators, positive_indicators)
    suggestions = _build_suggestions(dominant, intensity["level"], stress_indicators, safety.level)
    ai_explanation = _build_ai_explanation(
        dominant,
        emotions_pct,
        intensity["level"],
        distress["stage"],
        positive_indicators,
        stress_indicators,
    )

    return {
        "input_preview": text.strip()[:280],
        "cleaned_length": len(cleaned),
        "dominant_emotion": dominant,
        "emotions": emotions_pct,
        "emotion_breakdown": sorted_breakdown,
        "emotion_backend": emotion_backend,
        "multilingual": ml_out,
        "intensity": intensity,
        "distress": distress,
        "safety": safety.to_dict(),
        "stress_indicators": stress_indicators,
        "positive_indicators": positive_indicators,
        "mood_summary": mood_summary,
        "suggestions": suggestions,
        "ai_explanation": ai_explanation,
        "disclaimer": (
            "A text-based model cannot determine a person's clinical condition or accurately measure "
            "mental health risk. Use this strictly for reflection and educational purposes."
        ),
    }
