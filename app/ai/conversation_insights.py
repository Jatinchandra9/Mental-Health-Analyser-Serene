"""Whole-conversation emotional analysis, context ledger, and private insights reports.

Analyzes a full conversation timeline rather than a single isolated message:
  - Main & secondary emotions across turns
  - Emotional shifts & trajectory across the chat
  - Common stressors, repeated concerns, and coping difficulties
  - Suggestions already offered & whether the user reported they helped
  - Inferred user needs
  - Clearly separates observed patterns from uncertain non-clinical interpretations
  - Computes optional text-based distress/risk assessment ONLY when explicitly requested
    (never falsely reassuring based on a low score, never overriding crisis safety).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from app.ai.hinglish_nlp import analyze_hinglish_context, normalize_hinglish
from app.ai.inference import predict_chat_stage
from app.ai.safety import screen_input
from multilingual_ml.hinglish_normalizer import detect_language_detailed
from multilingual_ml.predict_emotion import analyze_emotion

_STRESSOR_PATTERNS: list[tuple[str, str]] = [
    ("Academic / exam pressure", r"\b(exam|exams|syllabus|padhai|paper|viva|marks|grades|college|ada|dsa|assignment|study|studies)\b|परीक्षा|पढ़ाई"),
    ("Work / deadline strain", r"\b(work|job|office|boss|meeting|deadline|deadlines|career|promotion|burnout)\b|काम|ऑफिस|नौकरी"),
    ("Sleep / exhaustion", r"\b(sleep|neend|insomnia|sleepless|tired|exhausted|thak|drained|fatigue)\b|नींद|थकान|थका"),
    ("Overthinking / worry loop", r"\b(overthink\w*|worry|worried|anxious|anxiety|racing\s+thoughts|uljhan|ghabrahat)\b|चिंता|घबराहट|ओवरथिंक"),
    ("Loneliness / disconnection", r"\b(lonely|alone|akela|akeli|isolated|nobody\s+understands|disconnected)\b|अकेला|अकेलापन"),
    ("Relationship / friend conflict", r"\b(friend|friends|dost|partner|relationship|breakup|ladai|argument|hurt\s+by)\b|दोस्त|रिश्ते"),
    ("Family expectations / home conflict", r"\b(family|parents|ghar|mom|dad|mother|father)\b|परिवार|घर"),
    ("Grief or loss", r"\b(grief|grieving|passed\s+away|lost\s+someone|mourning|miss\s+them)\b|शोक|खो\s+दिया"),
    ("Low motivation / feeling stuck", r"\b(motivation|procrastinat\w*|mann\s+nahi|kuch\s+samajh\s+nahi|stuck|confused|confused)\b|मन\s+नहीं"),
    ("Anger / irritability", r"\b(angry|anger|frustrat\w*|irritat\w*|gussa|dimag\s+kharab)\b|गुस्सा|चिड़चिड़ा"),
]

_COPING_DIFFICULTY_PATTERNS: list[tuple[str, str]] = [
    ("Racing thoughts making it hard to switch off", r"\b(overthink\w*|band\s+nahi|can'?t\s+stop|sleep|neend)\b"),
    ("Difficulty starting or prioritizing tasks when overwhelmed", r"\b(can'?t\s+focus|concentrat\w*|start\s+nahi|kuch\s+samajh\s+nahi|haven'?t\s+completed|pending)\b"),
    ("Holding stress inside rather than opening up", r"\b(bol\s+nahi\s+paata|chhupa|pretend|appear\s+strong|nobody\s+understands|kisi\s+se\s+baat)\b"),
    ("Emotional fatigue and low daily energy", r"\b(exhausted|drained|burnout|thak\s+gay|tired\s+of\s+everything|no\s+energy)\b"),
]

_SUGGESTION_SIGNATURES: list[tuple[str, str]] = [
    ("Slow breathing / 4-4-6 or 5-4-3-2-1 grounding", r"(breath|saans|सांस|साँस|grounding|5-4-3-2-1|pause\s+for)"),
    ("Small focused study / task block (20-minute breakdown)", r"(20-minute|20\s+min|small\s+(?:study\s+)?step|one\s+(?:unit|task)|manageable\s+(?:unit|step)|chhota\s+(?:step|target)|टुकड़ों)"),
    ("Journaling / writing repeating thoughts on paper", r"(write\s+it\s+down|journal|paper\s+par\s+likh|one\s+sentence|कागज़|लिख)"),
    ("Talking with a trusted person or counselor", r"(trusted\s+(?:friend|person|family)|counselor|bharosemand|dost\s+se\s+baat|काउंसलर|भरोसेमंद)"),
    ("Guilt-free rest & sleep hygiene", r"(guilt-free\s+rest|proper\s+rest|hydration|paani|screens?\s+(?:off|door|side)|नींद|आराम)"),
]

_HELPED_RE = re.compile(r"\b(helped|helps|better\s+now|thoda\s+theek|worked|feeling\s+calmer|makes\s+sense|good\s+idea|haan\s+try)\b|मदद\s+मिली|बेहतर", re.I)
_DIDNT_HELP_RE = re.compile(r"\b(didn'?t\s+help|not\s+helping|doesn'?t\s+work|still\s+(?:confused|stuck|stressed|overwhelmed|sad)|nahi\s+ho\s+raha|kuch\s+farak\s+nahi|repeat|useless)\b|मदद\s+नहीं|फ़र्क\s+नहीं", re.I)

_DISTRESS_VALENCE_NEG = {
    "Sadness", "Stress", "Academic Stress", "Anxiety", "Fear", "Anger", "Frustration",
    "Loneliness", "Overthinking", "Emotional Exhaustion", "Emotional Numbness",
    "Confusion", "Guilt & Shame", "Disappointment", "Insecurity", "Crisis Support Needed",
}
_POSITIVE_VALENCE = {"Happiness", "Joy", "Excitement", "Gratitude", "Hope", "Calm & Relief", "Pride", "Confidence", "Love"}

CONVERSATION_LIMITATIONS = (
    "This summary is an AI-generated pattern reflection based only on text typed in this conversation. "
    "It cannot diagnose any mental health condition, measure clinical severity accurately, or replace "
    "an evaluation by a qualified healthcare or mental health professional."
)


def extract_conversation_context_digest(history: list[dict[str, Any]] | None, current_msg: str = "") -> dict[str, Any]:
    """Summarize prior turns in THIS conversation: topics, questions asked, suggestions given & feedback."""
    msgs = history or []
    user_msgs = [str(m.get("content", "")).strip() for m in msgs if m.get("role") == "user" and m.get("content")]
    asst_msgs = [str(m.get("content", "")).strip() for m in msgs if m.get("role") == "assistant" and m.get("content")]

    combined_user = " ".join(user_msgs)
    stressors: list[str] = []
    for label, pat in _STRESSOR_PATTERNS:
        if re.search(pat, normalize_hinglish(combined_user), re.I):
            stressors.append(label)

    combined_asst = "\n".join(asst_msgs)
    suggestions_already_given: list[str] = []
    for label, pat in _SUGGESTION_SIGNATURES:
        if re.search(pat, combined_asst, re.I):
            suggestions_already_given.append(label)

    # Track assistant questions so Serene never re-asks already-answered prompts verbatim
    asked_topics: list[str] = []
    low_asst = combined_asst.lower()
    if any(k in low_asst for k in ("which subject", "kaun sa subject", "kaunse topics")):
        asked_topics.append("subject")
    if any(k in low_asst for k in ("how long", "kab se", "since when")):
        asked_topics.append("duration")
    if any(k in low_asst for k in ("sleep", "neend")):
        asked_topics.append("sleep")

    suggestion_feedback = "none"
    if _DIDNT_HELP_RE.search(current_msg):
        suggestion_feedback = "not_helpful"
    elif _HELPED_RE.search(current_msg):
        suggestion_feedback = "helpful"

    return {
        "turn_count": len(user_msgs),
        "prior_stressors": stressors,
        "suggestions_already_given": suggestions_already_given,
        "questions_already_asked": asked_topics,
        "suggestion_feedback": suggestion_feedback,
        "recent_assistant_openers": [m.splitlines()[0][:80].lower() for m in asst_msgs[-3:] if m.strip()],
    }


def analyze_full_conversation(
    conversation: dict[str, Any],
    messages: list[dict[str, Any]],
    *,
    include_risk_assessment: bool = False,
    registry: Any = None,
    retain_sensitive: bool = True,
) -> dict[str, Any]:
    """Analyze a complete conversation timeline and return a structured, non-clinical insight report."""
    ordered = [m for m in (messages or []) if m.get("content")]
    user_turns = [m for m in ordered if m.get("role") == "user"]
    asst_turns = [m for m in ordered if m.get("role") == "assistant"]

    if not user_turns:
        return {
            "conversation_id": conversation.get("id"),
            "conversation_title": conversation.get("title") or "New conversation",
            "conversation_date": str(conversation.get("updated_at") or conversation.get("created_at") or "")[:19],
            "summary": "This conversation has no user messages to summarize yet.",
            "emotions": {"main": [], "secondary": [], "trajectory": "No messages yet", "positive_shifts": [], "negative_shifts": []},
            "estimated_intensity": "Low",
            "concerns": {"stressors": [], "repeated_concerns": [], "coping_difficulties": [], "inferred_user_need": "General check-in"},
            "patterns": {"observed": ["Conversation is currently empty."], "uncertain": [CONVERSATION_LIMITATIONS]},
            "suggestions": {"provided": [], "helpfulness": "No suggestions offered yet."},
            "risk_assessment": {},
            "limitations": CONVERSATION_LIMITATIONS,
            "is_crisis": False,
        }

    emotion_counts: Counter[str] = Counter()
    secondary_counts: Counter[str] = Counter()
    intensities: list[str] = []
    turn_emotions: list[dict[str, Any]] = []
    crisis_detected_any = False
    stressor_counts: Counter[str] = Counter()

    for idx, msg in enumerate(user_turns):
        txt = str(msg["content"]).strip()
        safety = screen_input(txt)
        if safety.is_crisis or msg.get("crisis_detected"):
            crisis_detected_any = True
        hl_info = analyze_hinglish_context(txt)
        emo = analyze_emotion(txt, safety=safety, hinglish_info=hl_info)
        prim = str(emo.get("primary_emotion") or "Neutral")
        secs = [str(s) for s in (emo.get("secondary_emotions") or [])]
        intensity = str(emo.get("intensity") or "Low")

        emotion_counts[prim] += 1
        for s in secs:
            secondary_counts[s] += 1
        intensities.append(intensity)
        turn_emotions.append({"turn": idx + 1, "primary": prim, "intensity": intensity, "lang": emo.get("chat_language", "english")})

        norm = normalize_hinglish(txt)
        for label, pat in _STRESSOR_PATTERNS:
            if re.search(pat, norm, re.I):
                stressor_counts[label] += 1

    non_neutral = [(k, v) for k, v in emotion_counts.most_common() if k not in ("Neutral", "Unclear")]
    main_emotions = [k for k, _v in (non_neutral[:3] or emotion_counts.most_common(2))]
    sec_candidates = [k for k, _v in secondary_counts.most_common(4) if k not in main_emotions]
    secondary_emotions = sec_candidates[:3]

    # Emotional trajectory & shifts (early vs recent turns)
    positive_shifts: list[str] = []
    negative_shifts: list[str] = []
    for i in range(1, len(turn_emotions)):
        prev_e = turn_emotions[i - 1]["primary"]
        curr_e = turn_emotions[i]["primary"]
        if prev_e in _DISTRESS_VALENCE_NEG and curr_e in _POSITIVE_VALENCE:
            positive_shifts.append(f"Shifted from {prev_e.lower()} toward {curr_e.lower()} around turn {i + 1}.")
        elif prev_e in _POSITIVE_VALENCE and curr_e in _DISTRESS_VALENCE_NEG:
            negative_shifts.append(f"Shifted from {prev_e.lower()} toward {curr_e.lower()} around turn {i + 1}.")
        elif turn_emotions[i - 1]["intensity"] == "Low" and turn_emotions[i]["intensity"] == "High":
            negative_shifts.append(f"Emotional expression intensified around turn {i + 1} ({curr_e.lower()}).")
        elif turn_emotions[i - 1]["intensity"] == "High" and turn_emotions[i]["intensity"] == "Low":
            positive_shifts.append(f"Emotional intensity eased somewhat around turn {i + 1}.")

    if positive_shifts and not negative_shifts:
        trajectory = "Steadier or lighter emotional tone toward the end of the chat."
    elif negative_shifts and not positive_shifts:
        trajectory = "More distress or heavier tension expressed in later turns."
    elif positive_shifts and negative_shifts:
        trajectory = "Mixed emotional shifts across the conversation."
    elif len(main_emotions) >= 2:
        trajectory = f"Held multiple emotions together ({', '.join(e.lower() for e in main_emotions[:2])})."
    else:
        trajectory = f"Consistent focus around {main_emotions[0].lower()}." if main_emotions else "Steady check-in."

    # Overall conservative intensity
    if "High" in intensities or crisis_detected_any:
        est_intensity = "High" if (intensities.count("High") >= 1 and len(intensities) <= 3 or intensities.count("High") >= 2 or crisis_detected_any) else "Moderate"
    elif "Moderate" in intensities:
        est_intensity = "Moderate"
    else:
        est_intensity = "Low"

    common_stressors = [k for k, _v in stressor_counts.most_common(4)]
    repeated_concerns = [k for k, count in stressor_counts.most_common() if count >= 2]
    all_user_norm = normalize_hinglish(" ".join(str(m["content"]) for m in user_turns))
    coping_difficulties = [label for label, pat in _COPING_DIFFICULTY_PATTERNS if re.search(pat, all_user_norm, re.I)]

    # Assistant suggestions + user feedback check
    suggestions_provided: list[str] = []
    helped_hits = 0
    not_helped_hits = 0
    for m in ordered:
        txt = str(m["content"])
        if m["role"] == "assistant":
            for label, pat in _SUGGESTION_SIGNATURES:
                if re.search(pat, txt, re.I) and label not in suggestions_provided:
                    suggestions_provided.append(label)
        elif m["role"] == "user" and suggestions_provided:
            if _HELPED_RE.search(txt):
                helped_hits += 1
            if _DIDNT_HELP_RE.search(txt):
                not_helped_hits += 1

    if not suggestions_provided:
        helpfulness = "Focused mainly on listening and exploration rather than formal coping steps."
    elif not_helped_hits > 0 and helped_hits == 0:
        helpfulness = "User indicated earlier suggestions were hard to apply or didn't help yet."
    elif helped_hits > 0 and not_helped_hits == 0:
        helpfulness = "User responded positively or reported some relief after suggestions."
    elif helped_hits > 0 and not_helped_hits > 0:
        helpfulness = "Mixed response: some ideas felt helpful while parts remained difficult."
    else:
        helpfulness = "No explicit user follow-up on whether suggestions helped yet."

    # Infer primary user need across the conversation
    if crisis_detected_any:
        inferred_need = "Immediate compassionate support and crisis safety resources"
    elif re.search(r"\b(just\s+listen|don'?t\s+give\s+advice|sirf\s+suno)\b", all_user_norm, re.I):
        inferred_need = "Judgment-free listening without unsolicited advice"
    elif re.search(r"\b(what\s+should\s+i\s+do|help\s+me|kya\s+karu|plan|solution|suggest)\b", all_user_norm, re.I):
        inferred_need = "Practical, manageable steps alongside emotional support"
    elif "Confusion" in main_emotions:
        inferred_need = "Clarity and step-by-step untangling of what feels overwhelming"
    elif "Loneliness" in main_emotions:
        inferred_need = "Warm human-style presence and gentle encouragement toward safe connection"
    else:
        inferred_need = "Empathetic validation and space to talk things through"

    # Observed vs uncertain distinction (Requirement 7)
    observed: list[str] = [
        f"Analyzed {len(user_turns)} user message{'s' if len(user_turns) != 1 else ''} across {len(ordered)} total turns.",
        f"Most frequent emotional expressions detected: {', '.join(main_emotions) if main_emotions else 'General reflection'}.",
    ]
    if common_stressors:
        observed.append(f"Topics or stressors mentioned: {', '.join(common_stressors)}.")
    if positive_shifts:
        observed.append(positive_shifts[0])
    if negative_shifts:
        observed.append(negative_shifts[0])

    uncertain = [
        "Language expressions in brief chat messages do not capture your full day, physical health, or clinical history.",
        CONVERSATION_LIMITATIONS,
    ]

    if retain_sensitive and common_stressors:
        summary = (
            f"Across {len(user_turns)} message{'s' if len(user_turns) != 1 else ''}, this conversation centered on "
            f"{', '.join(s.lower() for s in common_stressors[:2])}, with {(', '.join(e.lower() for e in main_emotions[:2]))} "
            f"coming through most strongly. {trajectory}"
        )
    else:
        summary = (
            f"Private reflection summary across {len(user_turns)} message{'s' if len(user_turns) != 1 else ''}: "
            f"primary themes involved {', '.join(e.lower() for e in main_emotions[:2]) or 'everyday reflection'} "
            f"({est_intensity.lower()} expressed intensity). {trajectory}"
        )

    risk_assessment: dict[str, Any] = {}
    if include_risk_assessment:
        combined_text = " ".join(str(m["content"]) for m in user_turns)
        if crisis_detected_any:
            risk_assessment = {
                "requested": True,
                "estimate_label": "Crisis safety signal detected",
                "estimated_stage": "crisis",
                "confidence": None,
                "evidence_notes": [
                    "One or more messages included language suggesting possible self-harm, severe pain, or immediate distress.",
                ],
                "limitations": (
                    "This is an immediate safety priority notice, not a medical diagnosis. "
                    "Please reach out to Tele-MANAS (14416), Emergency (112), or a trusted person."
                ),
                "helplines": [{"name": "Tele-MANAS", "number": "14416"}, {"name": "Emergency", "number": "112"}],
            }
        else:
            ml_stage = "minimum"
            ml_conf = 0.4
            if registry is not None:
                try:
                    pred = predict_chat_stage(combined_text, "rf", registry)
                    ml_stage = str(pred.get("stage") or "minimum")
                    ml_conf = float(pred.get("confidence") or 0.4)
                except Exception:
                    pass

            # Combine ML stage with actual multi-turn intensity/stressors conservatively (never falsely reassure!)
            if est_intensity == "High" or ml_stage in ("moderate", "severe"):
                est_lbl = "Elevated distress signals across recent chat messages"
                if len(common_stressors) >= 2:
                    ev_note = f"Multiple ongoing stressors ({', '.join(common_stressors[:2]).lower()}) with {est_intensity.lower()} emotional intensity."
                else:
                    ev_note = f"Repeated distress expressions with {est_intensity.lower()} intensity across {len(user_turns)} messages."
            elif est_intensity == "Moderate" or ml_stage == "mild":
                est_lbl = "Moderate everyday stress or emotional strain signals"
                ev_note = f"Conversation reflected {(', '.join(e.lower() for e in main_emotions[:2]))} around {', '.join(common_stressors[:2]).lower() or 'current challenges'}."
            else:
                est_lbl = "Lower observable distress wording in these messages"
                ev_note = "Messages contained fewer acute distress markers, though text patterns alone cannot measure inner wellbeing."

            risk_assessment = {
                "requested": True,
                "estimate_label": est_lbl,
                "estimated_stage": ml_stage,
                "confidence": round(ml_conf, 3),
                "evidence_notes": [
                    ev_note,
                    "A low or mild text estimate never guarantees emotional safety if you feel overwhelmed—always trust how you actually feel.",
                ],
                "limitations": CONVERSATION_LIMITATIONS,
                "helplines": [{"name": "Tele-MANAS (India)", "number": "14416"}, {"name": "Emergency", "number": "112"}],
            }

    return {
        "conversation_id": conversation.get("id"),
        "conversation_title": conversation.get("title") or "Conversation",
        "conversation_date": str(conversation.get("updated_at") or conversation.get("created_at") or "")[:19],
        "summary": summary,
        "emotions": {
            "main": main_emotions,
            "secondary": secondary_emotions,
            "trajectory": trajectory,
            "positive_shifts": positive_shifts,
            "negative_shifts": negative_shifts,
        },
        "estimated_intensity": est_intensity,
        "concerns": {
            "stressors": common_stressors,
            "repeated_concerns": repeated_concerns,
            "coping_difficulties": coping_difficulties,
            "inferred_user_need": inferred_need,
        },
        "patterns": {
            "observed": observed,
            "uncertain": uncertain,
        },
        "suggestions": {
            "provided": suggestions_provided,
            "helpfulness": helpfulness,
        },
        "risk_assessment": risk_assessment,
        "limitations": CONVERSATION_LIMITATIONS,
        "is_crisis": crisis_detected_any,
        "language": detect_language_detailed(user_turns[-1]["content"]).get("chat_language", "english"),
    }
