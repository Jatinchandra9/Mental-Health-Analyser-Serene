"""AI and machine learning logic package for Serene."""

from app.ai.adaptive_learning import (
    apply_feedback_learning,
    apply_user_message_learning,
    build_adaptive_guidance_text,
    classify_reply_style,
    detect_weak_reply_signal,
    extract_stated_preferences,
    redact_pii,
    resolve_effective_style,
    run_nightly_aggregate_job,
)
from app.ai.analyzer import EMOTION_COLORS, EMOTION_ORDER, analyze_text
from app.ai.checkin import build_friendly_checkin
from app.ai.conversation_insights import (
    CONVERSATION_LIMITATIONS,
    analyze_full_conversation,
    extract_conversation_context_digest,
)
from app.ai.emotional_understanding import (
    match_education_topic,
    match_life_topic,
    understand_emotions,
)
from app.ai.hinglish_nlp import (
    analyze_hinglish_context,
    detect_language,
    generate_hinglish_reply,
    normalize_hinglish,
)
from app.ai.inference import (
    clean_text,
    get_dass_questions_payload,
    is_crisis,
    predict_chat_stage,
    predict_dass,
    score_to_stage,
    tips_for_results,
)
from app.ai.insights import build_personal_dashboard_insights
from app.ai.llm_client import (
    call_local_llm,
    check_local_llm,
    generate_empathetic_reply,
    generate_stream,
    stream_local_llm,
)
from app.ai.memory_engine import (
    build_memory_recall_question,
    retrieve_relevant_memories,
    summarize_conversation,
)
from app.ai.model_loader import ModelRegistry, load_models
from app.ai.multilingual_model import get_multilingual_model_info, predict_multilingual
from app.ai.prompts import BASE_SYSTEM_PROMPT, PERSONALITY_MODES, build_system_prompt
from app.ai.safety import HELPLINE_TEXT, SafetyResult, get_safety_response, sanitize_output, screen_input

__all__ = [
    "build_personal_dashboard_insights",
    "apply_feedback_learning",
    "apply_user_message_learning",
    "build_adaptive_guidance_text",
    "classify_reply_style",
    "detect_weak_reply_signal",
    "extract_stated_preferences",
    "redact_pii",
    "resolve_effective_style",
    "run_nightly_aggregate_job",
    "build_friendly_checkin",
    "analyze_full_conversation",
    "extract_conversation_context_digest",
    "CONVERSATION_LIMITATIONS",
    "understand_emotions",
    "match_education_topic",
    "match_life_topic",
    "detect_language",
    "normalize_hinglish",
    "analyze_hinglish_context",
    "generate_hinglish_reply",
    "get_safety_response",
    "EMOTION_COLORS",
    "EMOTION_ORDER",
    "analyze_text",
    "ModelRegistry",
    "load_models",
    "get_multilingual_model_info",
    "predict_multilingual",
    "clean_text",
    "is_crisis",
    "score_to_stage",
    "tips_for_results",
    "get_dass_questions_payload",
    "predict_chat_stage",
    "predict_dass",
    "call_local_llm",
    "check_local_llm",
    "stream_local_llm",
    "generate_stream",
    "generate_empathetic_reply",
    "summarize_conversation",
    "retrieve_relevant_memories",
    "build_memory_recall_question",
    "BASE_SYSTEM_PROMPT",
    "PERSONALITY_MODES",
    "build_system_prompt",
    "SafetyResult",
    "HELPLINE_TEXT",
    "screen_input",
    "sanitize_output",
]
