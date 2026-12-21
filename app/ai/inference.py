"""Preprocessing and ML inference helpers (reuses unified safety.is_crisis)."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from app.ai.model_loader import ModelRegistry
from app.ai.safety import is_crisis  # unified single source of truth

DASS_OPTIONS = [
    {"value": 0, "label": "Did not apply to me at all"},
    {"value": 1, "label": "Applied to me sometimes"},
    {"value": 2, "label": "Applied to me a good part of the time"},
    {"value": 3, "label": "Applied to me most of the time"},
]


def clean_text(text: str) -> str:
    """Normalize free-text input before TF-IDF vectorization."""
    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"r/\w+", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9'\s.,!?]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def score_to_stage(score: float, scale: str, registry: ModelRegistry) -> str:
    """Convert a DASS-42 subscale score into its official severity stage."""
    for upper, label in registry.cutoffs[scale]:
        if score <= upper:
            return label
    return "Extremely Severe"


def get_dass_questions_payload(registry: ModelRegistry) -> dict[str, Any]:
    """Build the JSON payload describing the 21 DASS-21 check-in questions."""
    questions = []
    subscales = registry.subscale_items_21
    for num in registry.dass21_items:
        scale = (
            "depression"
            if num in subscales["depression"]
            else "anxiety"
            if num in subscales["anxiety"]
            else "stress"
        )
        questions.append({
            "id": num,
            "key": f"Q{num}A",
            "scale": scale,
            "text": registry.item_texts[num],
        })
    return {"questions": questions, "options": DASS_OPTIONS}


def predict_chat_stage(
    message: str,
    model_key: str,
    registry: ModelRegistry,
) -> dict[str, Any]:
    """Predict mental health severity stage for a single chat message."""
    cleaned = clean_text(message)
    is_rf = model_key == "rf"
    pipe = (
        registry.text_bundle["rf_pipeline"]
        if is_rf
        else registry.text_bundle["logistic_pipeline"]
    )
    model_label = "Random Forest Classifier" if is_rf else "Logistic Regression"

    probs_raw = pipe.predict_proba([cleaned])[0]
    classes = list(pipe.classes_)
    prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs_raw)}
    ordered_probs = {stage: prob_map.get(stage, 0.0) for stage in registry.text_stages}

    predicted_stage = max(ordered_probs, key=ordered_probs.get)
    confidence = ordered_probs[predicted_stage]
    crisis = is_crisis(message)
    if crisis:
        return {
            "stage": "crisis_support",
            "confidence": None,
            "probabilities": None,
            "model_used": "Safety Support Guard",
            "crisis_detected": True,
            "suppress_numeric_score": True,
        }

    return {
        "stage": predicted_stage,
        "confidence": round(float(confidence), 4),
        "probabilities": ordered_probs,
        "model_used": model_label,
        "crisis_detected": False,
        "suppress_numeric_score": False,
    }


def tips_for_results(results: dict[str, Any]) -> list[str]:
    """Return tailored coping suggestions from DASS-21 prediction results."""
    tips = []
    dep_stage = results["depression"]["rf_stage"]
    anx_stage = results["anxiety"]["rf_stage"]
    str_stage = results["stress"]["rf_stage"]

    if dep_stage in ("Severe", "Extremely Severe"):
        tips.append(
            "Depression score is elevated — consider scheduling a conversation with a licensed mental health professional or campus counselor for a real clinical evaluation."
        )
    elif dep_stage == "Moderate":
        tips.append(
            "For moderate low mood, behavioral activation helps: pick one small enjoyable or purposeful activity every morning and share your week with someone you trust."
        )
    else:
        tips.append(
            "Depression markers are in the lower range — keep protecting sleep, sunlight, and social routines."
        )

    if anx_stage in ("Severe", "Extremely Severe"):
        tips.append(
            "High anxiety signals detected: practice slow exhales (4-4-6 breathing), limit caffeine temporarily, and consider professional support if panic or physical symptoms persist."
        )
    elif anx_stage in ("Mild", "Moderate"):
        tips.append(
            "For mild-to-moderate anxiety, try 5-4-3-2-1 grounding and setting a dedicated 15-minute 'worry window' on paper."
        )

    if str_stage in ("Severe", "Extremely Severe"):
        tips.append(
            "Stress load is very high: delegate or defer non-urgent commitments this week and schedule real recovery blocks without screens."
        )
    elif str_stage in ("Mild", "Moderate"):
        tips.append(
            "Break larger tasks into 20-minute focus sprints followed by brief physical breaks to reduce nervous tension."
        )

    return tips


def predict_dass(answers: Any, registry: ModelRegistry) -> dict[str, Any]:
    """Validate DASS-21 answers dict and run regression & classification models."""
    if not isinstance(answers, dict):
        raise ValueError("Answers must be a JSON object mapping question keys to integers 0–3.")

    feature_vec: list[int] = []
    for num in registry.dass21_items:
        key = f"Q{num}A"
        val = answers.get(key, answers.get(str(num)))
        if val is None or isinstance(val, bool):
            raise ValueError(f"Missing or invalid answer for question {num}.")
        try:
            iv = int(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid value for question {num}.") from exc
        if not 0 <= iv <= 3:
            raise ValueError(f"Question {num} answer must be between 0 and 3.")
        feature_vec.append(iv)

    x_input = np.array([feature_vec], dtype=float)
    results: dict[str, Any] = {}
    stage_order = registry.stage_order

    for scale in ["depression", "anxiety", "stress"]:
        indices = [registry.dass21_items.index(q) for q in registry.subscale_items_21[scale]]
        official_score = int(sum(feature_vec[i] for i in indices) * 2)
        official_stage = score_to_stage(official_score, scale, registry)

        rf_reg_score = float(np.clip(registry.dass_bundle["regressors"][scale].predict(x_input)[0], 0, 42))
        ridge_reg_score = float(
            np.clip(registry.dass_bundle["linear_regressors"][scale].predict(x_input)[0], 0, 42)
        )

        rf_clf = registry.dass_bundle["classifiers"][scale]
        rf_probs_raw = rf_clf.predict_proba(x_input)[0]
        rf_prob_map = {c: round(float(p), 4) for c, p in zip(rf_clf.classes_, rf_probs_raw)}
        rf_ordered = {s: rf_prob_map.get(s, 0.0) for s in stage_order}
        rf_stage = max(rf_ordered, key=rf_ordered.get)

        lr_clf = registry.dass_bundle["logistic_classifiers"][scale]
        lr_stage = str(lr_clf.predict(x_input)[0])

        results[scale] = {
            "official_dass21_x2": official_score,
            "official_stage": official_stage,
            "rf_reg_score": round(rf_reg_score, 1),
            "ridge_reg_score": round(ridge_reg_score, 1),
            "rf_stage": rf_stage,
            "lr_stage": lr_stage,
            "stage_probabilities": rf_ordered,
        }

    safety_flag = answers.get("Q21A", answers.get("21", 0))
    try:
        show_helpline = int(safety_flag) >= 2 or results["depression"]["official_stage"] in (
            "Severe",
            "Extremely Severe",
        )
    except (TypeError, ValueError):
        show_helpline = False

    return {
        "results": results,
        "tips": tips_for_results(results),
        "show_helpline": show_helpline,
        "note": (
            "Experimental wellness indicator only (not a clinical diagnosis). Random Forest & Ridge "
            "Regression predict the unseen second half of DASS-42 (items 22–42, scaled ×2). "
            "Official DASS-21 score sums your 7 subscale answers ×2."
        ),
    }
