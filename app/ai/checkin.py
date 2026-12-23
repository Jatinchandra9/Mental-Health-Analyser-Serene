"""Compact, human-friendly Emotion -> Intensity -> Suggestion builder & Crisis Safety card data.

Intensity strictly uses three levels: Low | Moderate | High.
Never exposes ML model names, confidence percentages, or probabilities.
"""

from __future__ import annotations

import re
from typing import Any

_LOW_MARKERS_RE = re.compile(
    r"\b(a\s+little|a\s+bit|slightly|mildly|kind\s+of|kinda|sort\s+of|somewhat|minor|tiny\s+bit|small|maybe)\b",
    re.I,
)
_HIGH_MARKERS_RE = re.compile(
    r"\b(really|extremely|so\s+much|can'?t\s+stop|unbearable|completely|totally|very|deeply|"
    r"overwhelming|non[\s-]?stop|constantly|every\s+minute|intense|crushing|awful|terrible|so\s+bad|"
    r"cannot\s+handle|can'?t\s+take|falling\s+apart|so\s+(anxious|stressed|sad|angry|lonely|scared|exhausted))\b|!!+",
    re.I,
)

_EMOTION_LABELS = {
    "sadness": "Sadness",
    "fear": "Anxiety",
    "anger": "Anger",
    "joy": "Happiness",
    "neutral": "Unclear",
}

_TAILORED_SUGGESTIONS = {
    "Stress": "Take a short pause, relax your shoulders, and focus on one small task at a time. You don't need to solve everything at once.",
    "Anxiety": "Try grounding yourself by noticing five things you can see around you. Then focus on what you can control right now.",
    "Fear": "Slow your breathing for a minute and separate what is happening right now from what you're worried might happen.",
    "Worry": "Write down the main worry and one small step you can take about it—then give your mind permission to rest from the rest.",
    "Sadness": "Give yourself permission to feel this way. A little rest or talking to someone you trust may help.",
    "Loneliness": "Consider reaching out to someone you feel comfortable with. Even a small, honest conversation can help you feel more connected.",
    "Anger": "Give yourself a moment before reacting. Step away briefly, take a few slow breaths, and return when you feel more settled.",
    "Frustration": "Step back for two minutes and name the one part of this situation that feels most within your control right now.",
    "Irritation": "Take a brief pause from whatever is wearing down your patience—water, fresh air, or a quiet minute can help reset.",
    "Overthinking": "Write down what's on your mind and separate what you know from what you're imagining. You can return to the rest later.",
    "Happiness": "Take a moment to appreciate what's making you happy. You could write it down or share the moment with someone you care about.",
    "Joy": "Pause and soak in this bright moment—noticing what brought it can help you return to it on tougher days.",
    "Excitement": "Enjoy the energy! Jot down what you're looking forward to and take one steady step forward.",
    "Love": "Let yourself appreciate that warmth—telling someone what they mean to you can make it even more meaningful.",
    "Gratitude": "Writing down one specific thing you're grateful for today helps lock in that steady feeling.",
    "Hope": "Hold on to that spark and pair it with one tiny, realistic step you feel ready for today.",
    "Pride": "Take a genuine pause to acknowledge your effort before rushing to the next goal.",
    "Confidence": "Notice what helped you feel grounded and capable today so you can lean on it again.",
    "Calmness": "Enjoy this steadier pace and protect a little time today to keep it going.",
    "Peace": "Let yourself rest in this calm moment without rushing to fill it.",
    "Relief": "Take a slow exhale and let your shoulders drop—you've made it past a heavy moment.",
    "Motivation": "Channel that momentum into the single most meaningful step in front of you right now.",
    "Guilt": "Ask yourself gently whether you'd judge a close friend the same way. If there's something to repair, focus on one honest step.",
    "Shame": "You are more than one difficult moment. Speaking kindly to yourself—or opening up to someone safe—can ease that weight.",
    "Jealousy": "Notice what that feeling is pointing toward—often it reflects something you care about wanting for yourself.",
    "Envy": "Step back from comparing timelines and pick one small direction that matters to you.",
    "Disappointment": "It's okay to feel let down. Give yourself a little time before deciding what to try next.",
    "Confusion": "You don't need an instant answer. Try naming whether your energy feels heavy, restless, flat, or calm first.",
    "Hopelessness": "When things feel this heavy, you don't have to carry them alone. Reaching out to someone you trust or a counselor can really help.",
    "Emotional exhaustion": "You may need some space to recharge. Consider reducing one unnecessary task today and giving yourself time to rest.",
    "Insecurity": "Notice one small strength or step you've handled well lately—self-doubt rarely tells the full story.",
    "Emotional numbness": "You don't have to force big feelings right now. Gentle anchors like cool water, daylight, or quiet rest can help you feel a little more present.",
    "Disconnection": "Try one small grounding step—stepping outside, stretching, or sending a simple message to someone you trust.",
    "Uncertainty": "Instead of solving the whole picture today, pick the one small detail that feels clearest right now.",
}

_TRIGGER_SUFFIX = {
    "exams or studies": " Breaking studying into one short 20-minute block can help lighten the load.",
    "work or deadlines": " Starting with just the single most urgent work item can make things feel more manageable.",
    "sleep or tiredness": " Protecting a calm wind-down away from screens tonight may also help.",
    "a breakup or relationship": " Be patient with yourself—healing rarely happens in a straight line.",
    "grief or loss": " Move at your own pace; there is no timeline for processing loss.",
}

_LIMITATIONS_TEXT = (
    "This is an AI-generated interpretation of your message, not a medical diagnosis. "
    "You know your feelings better than an AI does."
)


def estimate_intensity_level(
    *,
    user_text: str,
    stage: str,
    elevated: bool,
    emotion_report: dict[str, Any] | None = None,
) -> str:
    """Estimate message emotional intensity strictly as Low, Moderate, or High."""
    text = (user_text or "").strip()
    if text:
        has_high = bool(_HIGH_MARKERS_RE.search(text))
        has_low = bool(_LOW_MARKERS_RE.search(text))
        if has_high:
            return "High"
        if has_low and not elevated:
            return "Low"

    if elevated or stage == "severe":
        return "High"
    if stage == "moderate":
        return "Moderate"
    if stage == "mild":
        return "Moderate"

    if emotion_report and emotion_report.get("intensity"):
        lvl = str(emotion_report["intensity"].get("level") or "").title()
        if lvl in ("Low", "Moderate", "High"):
            return lvl
    return "Low"


def _join_emotions(items: list[str]) -> str:
    clean = [x for x in items if x]
    if not clean:
        return "Unclear"
    if len(clean) == 1:
        return clean[0]
    if len(clean) == 2:
        return f"{clean[0]} and {clean[1]}"
    return f"{clean[0]}, {clean[1]}, and {clean[2]}"


def _build_personalized_suggestion(
    main_emotion: str,
    *,
    ctx_hit: dict[str, Any] | None,
    trigger: str | None,
    is_uncertain: bool,
    is_mixed: bool,
) -> str:
    if is_uncertain:
        return "Share a little more about what's on your mind whenever you're ready—I'm here to listen."
    if ctx_hit and ctx_hit.get("suggestion"):
        return ctx_hit["suggestion"]
    base = _TAILORED_SUGGESTIONS.get(
        main_emotion,
        "Take a short pause, check in with what you need right now, and go one small step at a time.",
    )
    if is_mixed:
        base = "It's completely normal to hold more than one feeling at once. " + base
    if trigger and trigger in _TRIGGER_SUFFIX and trigger not in base.lower():
        if main_emotion not in ("Happiness", "Joy", "Gratitude", "Relief", "Calmness", "Peace"):
            base = base.rstrip() + _TRIGGER_SUFFIX[trigger]
    return base


def build_friendly_checkin(
    *,
    prediction: dict[str, Any] | None,
    safety_level: str = "safe",
    crisis: bool = False,
    is_imminent: bool = False,
    is_clarify: bool = False,
    emotion_report: dict[str, Any] | None = None,
    understanding: dict[str, Any] | None = None,
    hinglish_info: dict[str, Any] | None = None,
    user_text: str = "",
) -> dict[str, Any]:
    """Return compact Emotion -> Intensity -> Suggestion data OR immediate Crisis Support card."""
    is_crisis_flag = bool(
        crisis
        or safety_level == "crisis"
        or (prediction and (prediction.get("crisis_detected") or prediction.get("suppress_numeric_score")))
    )
    if is_crisis_flag:
        if is_imminent:
            return {
                "is_crisis": True,
                "is_imminent": True,
                "is_clarify": False,
                "title": "Immediate Emergency Help",
                "state_label": "Emergency Support",
                "summary": "If you have already harmed yourself or are about to act, please get emergency help immediately.",
                "safety_question": "Are you with someone safe right now?",
                "feeling": "Urgent safety support",
                "intensity": "High",
                "meaning": "Please call emergency services or go to the nearest hospital emergency department right away.",
                "suggestion": "Call Emergency 112 right away or ask someone nearby to stay with you.",
                "helplines": [
                    {"name": "Emergency", "number": "112", "desc": "Immediate danger or emergency assistance (India)"},
                    {"name": "Tele-MANAS", "number": "14416", "desc": "Free, confidential, 24/7 mental health support in India"},
                ],
                "note": _LIMITATIONS_TEXT,
                "details": {
                    "main_emotion": "Urgent safety support",
                    "other_emotions": [],
                    "trigger": None,
                    "tone_shift": None,
                    "estimated_intensity": "High",
                    "explanation": "Immediate emergency help is prioritized.",
                    "limitations": _LIMITATIONS_TEXT,
                },
            }
        return {
            "is_crisis": True,
            "is_imminent": False,
            "is_clarify": False,
            "title": "You Don't Have to Face This Alone",
            "state_label": "Support Available",
            "summary": "I'm sorry you're going through something so painful. You deserve support, and you don't have to handle this by yourself.",
            "safety_question": "Are you in immediate danger or thinking about hurting yourself right now?",
            "guidance": "Please move away from anything you could use to hurt yourself and reach out to someone you trust who can stay with you.",
            "feeling": "Heavy distress",
            "intensity": "High",
            "meaning": "Immediate human support is available right now.",
            "suggestion": "Please reach out to someone you trust, or call Tele-MANAS 14416 or Emergency 112.",
            "helplines": [
                {"name": "Tele-MANAS", "number": "14416", "desc": "Free, confidential, 24/7 mental health support in India"},
                {"name": "Emergency", "number": "112", "desc": "For immediate danger or emergency assistance"},
            ],
            "note": _LIMITATIONS_TEXT,
            "details": {
                "main_emotion": "Distress",
                "other_emotions": [],
                "trigger": None,
                "tone_shift": None,
                "estimated_intensity": "High",
                "explanation": "Support resources are shown directly so your safety comes first.",
                "limitations": _LIMITATIONS_TEXT,
            },
        }

    if is_clarify or safety_level == "clarify":
        return {
            "is_crisis": False,
            "is_imminent": False,
            "is_clarify": True,
            "title": "Checking In With You",
            "state_label": "Checking In",
            "emotion": "Unclear (checking in safely)",
            "summary": "I want to make sure I understand you clearly—are you feeling overwhelmed and needing a break, or having thoughts about hurting yourself?",
            "feeling": "Unclear (checking in safely)",
            "intensity": "Moderate",
            "meaning": "Your safety matters most.",
            "suggestion": "If you are feeling unsafe, free confidential support is available at Tele-MANAS 14416 or Emergency 112.",
            "helplines": [
                {"name": "Tele-MANAS", "number": "14416", "desc": "Free, confidential, 24/7 support"},
                {"name": "Emergency", "number": "112", "desc": "Immediate danger"},
            ],
            "note": _LIMITATIONS_TEXT,
            "details": {
                "main_emotion": "Unclear",
                "other_emotions": [],
                "trigger": None,
                "tone_shift": None,
                "estimated_intensity": "Moderate",
                "explanation": "A gentle safety clarification was shown instead of guessing.",
                "limitations": _LIMITATIONS_TEXT,
            },
        }

    stage = str((prediction or {}).get("stage") or "minimum").lower()
    elevated = safety_level == "elevated"

    ctx_hit = understanding.get("context_hit") if understanding else None
    u_emotions: list[str] = list((understanding or {}).get("emotions") or [])
    is_mixed = bool((understanding or {}).get("is_mixed"))
    is_uncertain = bool((understanding or {}).get("is_uncertain"))
    trigger = (understanding or {}).get("trigger")
    shift_note = (understanding or {}).get("shift_note")
    education = (understanding or {}).get("education")

    if education and not (understanding or {}).get("is_personal_education"):
        return {
            "is_crisis": False,
            "is_imminent": False,
            "is_clarify": False,
            "is_education": True,
            "title": "Wellness Learning",
            "state_label": "Wellness Learning",
            "emotion": "Curiosity",
            "feeling": "Curiosity",
            "intensity": "Low",
            "summary": f"General information about {education['title'].lower()}.",
            "meaning": "Educational question",
            "suggestion": "If any of this feels personal to what you're going through, feel free to share more.",
            "note": _LIMITATIONS_TEXT,
            "details": {
                "main_emotion": "Curiosity",
                "other_emotions": [],
                "trigger": trigger,
                "tone_shift": shift_note,
                "estimated_intensity": "Low",
                "explanation": "Educational question.",
                "limitations": _LIMITATIONS_TEXT,
            },
        }

    # If Hinglish/Hindi contextual analysis matched a nuanced phrase (negation, contrast, mixed, etc.),
    # prefer it directly so Roman Hindi meaning is NEVER destroyed by English-only models.
    if hinglish_info and hinglish_info.get("matched") and (
        hinglish_info.get("language") in ("hinglish", "hindi")
        or hinglish_info.get("rule_id") in ("neg_depressed_tired", "neg_khush", "better_still_sad", "happy_and_nervous", "strong_outside_broken_inside")
    ):
        prim = hinglish_info.get("primary_emotion") or "Unclear"
        sec = hinglish_info.get("secondary_emotion")
        emo_display = f"{prim} and {sec}" if sec else prim
        h_int = hinglish_info.get("intensity") or "Moderate"
        if h_int not in ("Low", "Moderate", "High"):
            h_int = "Moderate"
        return {
            "is_crisis": False,
            "is_imminent": False,
            "is_clarify": False,
            "title": "Emotional Check-In",
            "language": hinglish_info.get("language", "hinglish"),
            "state_label": "Mixed Emotions" if hinglish_info.get("is_mixed") else emo_display,
            "emotion": emo_display,
            "feeling": f"{emo_display} (mixed)" if hinglish_info.get("is_mixed") else emo_display,
            "primary_emotion": prim,
            "secondary_emotion": sec,
            "intensity": h_int,
            "confidence": hinglish_info.get("confidence", 0.78),
            "suggestion": hinglish_info.get("suggestion") or "Thoda pause lo aur ek chhote step se shuru karo.",
            "summary": hinglish_info.get("explanation") or f"Message suggests {emo_display.lower()}.",
            "meaning": emo_display,
            "note": _LIMITATIONS_TEXT,
            "details": {
                "main_emotion": prim,
                "other_emotions": [sec] if sec else [],
                "trigger": (understanding or {}).get("trigger"),
                "tone_shift": (understanding or {}).get("shift_note"),
                "estimated_intensity": h_int,
                "explanation": hinglish_info.get("explanation") or "",
                "limitations": _LIMITATIONS_TEXT,
            },
        }

    # Resolve emotion label cleanly (allow multiple emotions together!)
    if u_emotions:
        emotion_display = _join_emotions(u_emotions[:3])
        main_label = u_emotions[0]
        other_display = u_emotions[1:4]
    elif is_uncertain and stage == "minimum" and not elevated:
        emotion_display = "Unclear"
        main_label = "Unclear"
        other_display = []
    else:
        dom = str((emotion_report or {}).get("dominant_emotion") or "neutral").lower()
        if dom == "neutral" and stage == "minimum" and not elevated:
            emotion_display = "Unclear"
            main_label = "Unclear"
            is_uncertain = True
        else:
            mapped = _EMOTION_LABELS.get(dom, "Stress")
            emotion_display = mapped
            main_label = mapped
        other_display = []

    # Strictly Low | Moderate | High
    intensity = estimate_intensity_level(
        user_text=user_text,
        stage=stage,
        elevated=elevated,
        emotion_report=emotion_report,
    )
    if is_uncertain and not elevated:
        intensity = "Low"

    # Special case: "worry" in simple phrasing ("a little worried") maps nicely to Anxiety when paired
    if emotion_display == "Worry" and re.search(r"\bworried\b", (user_text or "").lower()):
        emotion_display = "Anxiety"
        main_label = "Anxiety"

    suggestion = _build_personalized_suggestion(
        main_label,
        ctx_hit=ctx_hit,
        trigger=trigger,
        is_uncertain=is_uncertain,
        is_mixed=is_mixed,
    )

    state_label = (
        "Mixed Emotions"
        if is_mixed
        else ("Unclear" if is_uncertain else emotion_display)
    )
    if is_mixed and "mixed" not in emotion_display.lower():
        feeling_legacy = f"{emotion_display} (mixed)"
    else:
        feeling_legacy = emotion_display

    summary_legacy = (
        ctx_hit["summary"]
        if ctx_hit
        else (
            "It's hard to tell a clear emotion from this message."
            if is_uncertain
            else f"Your message suggests {emotion_display.lower()}."
        )
    )
    meaning_legacy = ctx_hit["concern"] if ctx_hit else emotion_display

    return {
        "is_crisis": False,
        "is_imminent": False,
        "is_clarify": False,
        "title": "Emotional Check-In",
        "state_label": state_label,
        "emotion": emotion_display,
        "feeling": feeling_legacy,
        "intensity": intensity,
        "suggestion": suggestion,
        "summary": summary_legacy,
        "meaning": meaning_legacy,
        "note": _LIMITATIONS_TEXT,
        "details": {
            "main_emotion": main_label,
            "other_emotions": other_display,
            "trigger": trigger,
            "tone_shift": shift_note,
            "estimated_intensity": intensity,
            "explanation": f"Detected {emotion_display.lower()}.",
            "limitations": _LIMITATIONS_TEXT,
        },
    }
