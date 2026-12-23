"""Serene Multilingual Emotion Classification & MuRIL Fine-Tuning Package."""

from multilingual_ml.hinglish_normalizer import (
    detect_language_detailed,
    detect_script,
    extract_user_name,
    normalize_hinglish_text,
)
from multilingual_ml.predict_emotion import analyze_emotion

__all__ = [
    "analyze_emotion",
    "detect_language_detailed",
    "detect_script",
    "extract_user_name",
    "normalize_hinglish_text",
]
