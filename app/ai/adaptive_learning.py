"""Safe, privacy-preserving live adaptive learning module for Serene.

HOW IT CONNECTS TO THE CHAT REQUEST HANDLER (app/routes/api.py)
---------------------------------------------------------------
1. `_prepare_chat_pipeline()`:
   - Loads the signed-in user's `learned_preferences` (only when `learning_enabled` is True)
     plus de-identified `global_response_guidance` from the nightly aggregate job.
   - Detects stated communication preferences in the incoming user message
     (e.g., "shorter answers", "step by step", "validate first", "no bullet lists")
     and implicit weak-reply signals against the previous exchange
     ("that didn't help", immediate repeat, rephrased follow-up).
   - SAFETY GATE: If `safety.is_crisis` or `safety.is_clarify` is True, NO content is
     logged to `chat_learning_logs` and NO preference is updated. Crisis responses and
     the non-clinical disclaimer are NEVER overridden by learned preferences.
2. `api_chat()` / `api_chat_stream()`:
   - Passes `adaptive_guidance` and `reply_style` into `generate_stream()` /
     `generate_empathetic_reply()` / `build_system_prompt()` so both a local LLM and
     the built-in engine adjust response shape smoothly.
   - After saving the assistant message, calls `log_chat_learning_exchange()` (only for
     signed-in users with `learning_enabled=True` and non-crisis turns).
3. `POST /api/chat/feedback`:
   - Records thumbs `up` / `down` on a logged exchange and updates the user's live
     `learned_preferences` style counters immediately.
4. Periodic job (`flask run-learning-job` -> `run_nightly_aggregate_job()`):
   - Reviews aggregated, PII-stripped feedback across users to refine
     `global_response_guidance`. NEVER retrains or modifies base ML/LLM weights
     from individual live messages.
"""

from __future__ import annotations

import re
from typing import Any

# ---------------------------------------------------------------------
# 1. Privacy / PII de-identification
# ---------------------------------------------------------------------

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\s\-()]{6,}\d)")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.I)
_HANDLE_RE = re.compile(r"(?<!\w)@[A-Za-z0-9_]{2,}")
_INTRO_NAME_RE = re.compile(
    r"(?i:\b(?:my\s+name\s+is|call\s+me|i\s+am|i'?m)\s+)([A-Z][a-z]{1,24}(?:\s+[A-Z][a-z]{1,24})?)\b"
)
_LONG_DIGITS_RE = re.compile(r"\b\d{5,}\b")

# Common words that follow "I am ..." and are NOT personal names
_NON_NAME_WORDS = {
    "stressed", "anxious", "sad", "happy", "angry", "lonely", "tired", "worried",
    "scared", "afraid", "calm", "fine", "okay", "good", "great", "here", "feeling",
    "sorry", "glad", "proud", "lost", "confused", "overwhelmed", "upset", "frustrated",
    "grateful", "hopeful", "relieved", "exhausted", "burned", "burnt", "sick", "stuck",
    "sure", "unsure", "trying", "going", "thinking", "looking", "writing", "reading",
    "ready", "not", "just", "really", "very", "so", "still", "always", "never", "okay",
    "serene", "studying", "working", "living",
}


def redact_pii(text: str) -> str:
    """Strip emails, phone numbers, URLs, handles, IDs, and likely names before aggregation."""
    out = str(text or "")
    out = _EMAIL_RE.sub("[email]", out)
    out = _URL_RE.sub("[url]", out)
    out = _HANDLE_RE.sub("[handle]", out)
    out = _PHONE_RE.sub("[phone]", out)

    def _replace_name(match: re.Match) -> str:
        candidate = match.group(1)
        first_word = candidate.split()[0].lower()
        if first_word in _NON_NAME_WORDS:
            return match.group(0)
        return match.group(0).replace(candidate, "[name]")

    out = _INTRO_NAME_RE.sub(_replace_name, out)
    out = _LONG_DIGITS_RE.sub("[number]", out)
    return out


# ---------------------------------------------------------------------
# 2. Stated preference extraction (carries across sessions)
# ---------------------------------------------------------------------

PREFERENCE_PATTERNS: list[tuple[str, str, list[str]]] = [
    (
        "prefers_concise",
        "Prefers shorter, concise replies.",
        [
            r"\b(shorter\s+(answers?|replies|responses)|keep\s+it\s+(short|brief|concise)|be\s+more\s+concise|too\s+long|less\s+text|brief\s+answers?)\b",
        ],
    ),
    (
        "prefers_step_by_step",
        "Prefers clear step-by-step guidance.",
        [
            r"\b(step[\s-]+by[\s-]+step|bullet\s+points?|numbered\s+list|give\s+me\s+(practical\s+)?steps|checklist|actionable\s+steps|break\s+it\s+down\s+into\s+steps)\b",
        ],
    ),
    (
        "prefers_validation_first",
        "Prefers empathy and validation before advice.",
        [
            r"\b(just\s+listen|don'?t\s+give\s+advice|no\s+advice\s+yet|validate\s+(me|first|my\s+feelings)|more\s+validation|listen\s+before\s+(giving\s+)?advice|less\s+advice|stop\s+giving\s+tips)\b",
        ],
    ),
    (
        "prefers_gentle_questions",
        "Prefers gentle reflective questions over bullet lists.",
        [
            r"\b(ask\s+me\s+(gentle\s+)?questions?|prefer\s+questions?|don'?t\s+use\s+lists?|no\s+lists?|no\s+bullet\s+points?|talk\s+with\s+questions?)\b",
        ],
    ),
    (
        "prefers_warm_tone",
        "Prefers a calmer, softer, warmer tone.",
        [
            r"\b(more\s+gentle|softer\s+tone|warmer\s+tone|be\s+gentler|kinder\s+tone)\b",
        ],
    ),
]

STYLE_GUIDANCE_TEXT: dict[str, str] = {
    "prefers_concise": "Keep replies brief, calm, and concise (2–4 short sentences).",
    "prefers_step_by_step": "Offer clear, bite-sized step-by-step guidance when suggesting next actions.",
    "prefers_validation_first": "Lead with empathy and emotional validation before offering any advice—only give tips if invited.",
    "prefers_gentle_questions": "Respond with warm, conversational prose and one gentle reflective question rather than bullet lists.",
    "prefers_warm_tone": "Use an extra calm, warm, reassuring tone without sounding rushed.",
}


def extract_stated_preferences(text: str) -> list[str]:
    """Return preference keys explicitly stated by the user."""
    low = (text or "").lower()
    found: list[str] = []
    for key, _label, patterns in PREFERENCE_PATTERNS:
        if any(re.search(pat, low) for pat in patterns):
            found.append(key)
    return found


# ---------------------------------------------------------------------
# 3. Implicit weak-reply signal detection
# ---------------------------------------------------------------------

_EXPLICIT_UNHELPFUL_RE = re.compile(
    r"\b(that\s+didn'?t\s+help|not\s+helpful|wasn'?t\s+helpful|doesn'?t\s+help|"
    r"didn'?t\s+answer|not\s+what\s+i\s+meant|you'?re\s+repeating|stop\s+repeating|"
    r"too\s+generic|try\s+again\s+differently|that\s+advice\s+didn'?t\s+work)\b",
    re.I,
)

_STOPWORDS = {
    "i", "me", "my", "you", "your", "the", "a", "an", "is", "am", "are", "was", "to",
    "of", "in", "on", "for", "and", "or", "it", "this", "that", "with", "be", "just",
    "have", "has", "do", "does", "can", "could", "would", "should", "about", "like",
}


def _content_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zA-Z\u0900-\u097F']+", (text or "").lower())
    return {w for w in words if len(w) > 2 and w not in _STOPWORDS}


def detect_weak_reply_signal(
    user_message: str,
    prev_user_message: str | None = None,
) -> str | None:
    """
    Detect implicit signals that the previous assistant reply missed the mark:
    - "explicit_unhelpful": e.g. "that didn't help", "not what I meant"
    - "immediate_repeat": user repeats the same question/message
    - "rephrased": user rephrases essentially the same concern immediately
    """
    msg = (user_message or "").strip()
    if not msg:
        return None
    if _EXPLICIT_UNHELPFUL_RE.search(msg):
        return "explicit_unhelpful"
    if not prev_user_message:
        return None

    norm_cur = re.sub(r"\W+", " ", msg.lower()).strip()
    norm_prev = re.sub(r"\W+", " ", prev_user_message.lower()).strip()
    if norm_cur and norm_cur == norm_prev:
        return "immediate_repeat"

    cur_tokens = _content_tokens(msg)
    prev_tokens = _content_tokens(prev_user_message)
    if len(cur_tokens) >= 2 and len(prev_tokens) >= 2:
        overlap = len(cur_tokens & prev_tokens) / max(1, len(cur_tokens | prev_tokens))
        if overlap >= 0.75:
            return "immediate_repeat"
        if overlap >= 0.45:
            return "rephrased"
    return None


# ---------------------------------------------------------------------
# 4. Reply style classification & live preference aggregation
# ---------------------------------------------------------------------

def classify_reply_style(reply_text: str) -> str:
    """Label a reply's presentation style for privacy-safe aggregate feedback."""
    text = str(reply_text or "")
    has_list = bool(re.search(r"^\s*[-*•\d]+[.)]?\s+", text, re.M))
    if has_list:
        return "step_list"
    if len(text) < 260 and "?" in text:
        return "concise_question"
    if "?" in text:
        return "gentle_question"
    if len(text) < 260:
        return "concise_prose"
    return "empathetic_prose"


def default_learned_state() -> dict[str, Any]:
    return {
        "stated_preferences": {},  # {key: count}
        "style_scores": {},        # {style: {"up": n, "down": n, "weak": n}}
        "active_rules": [],        # human-readable guidance rules active for this user
        "total_feedback": 0,
        "weak_signals_seen": 0,
    }


def _recompute_active_rules(state: dict[str, Any]) -> list[str]:
    """Promote repeated patterns (stated >=1x, feedback pattern >=2x) into prompt guidance."""
    rules: list[str] = []
    stated = state.get("stated_preferences") or {}
    for key, text in STYLE_GUIDANCE_TEXT.items():
        if stated.get(key, 0) >= 1 and text not in rules:
            rules.append(text)

    scores = state.get("style_scores") or {}
    list_stats = scores.get("step_list") or {}
    q_stats = scores.get("gentle_question") or {}
    cq_stats = scores.get("concise_question") or {}

    list_neg = list_stats.get("down", 0) + list_stats.get("weak", 0)
    q_pos = q_stats.get("up", 0) + cq_stats.get("up", 0)

    if q_pos >= 2 and list_neg >= 1:
        rule = STYLE_GUIDANCE_TEXT["prefers_gentle_questions"]
        if rule not in rules:
            rules.append(rule)
    elif list_stats.get("up", 0) >= 2:
        rule = STYLE_GUIDANCE_TEXT["prefers_step_by_step"]
        if rule not in rules:
            rules.append(rule)
    elif list_neg >= 2 and list_stats.get("up", 0) == 0:
        rule = STYLE_GUIDANCE_TEXT["prefers_gentle_questions"]
        if rule not in rules:
            rules.append(rule)

    if cq_stats.get("up", 0) >= 2:
        rule = STYLE_GUIDANCE_TEXT["prefers_concise"]
        if rule not in rules:
            rules.append(rule)

    return rules


def apply_user_message_learning(state: dict[str, Any], user_message: str, weak_signal: str | None = None, prev_style: str | None = None) -> dict[str, Any]:
    """Update an in-memory learned state dict from stated preferences or weak signals."""
    next_state = {
        "stated_preferences": dict(state.get("stated_preferences") or {}),
        "style_scores": {k: dict(v) for k, v in (state.get("style_scores") or {}).items()},
        "active_rules": list(state.get("active_rules") or []),
        "total_feedback": int(state.get("total_feedback") or 0),
        "weak_signals_seen": int(state.get("weak_signals_seen") or 0),
    }

    for key in extract_stated_preferences(user_message):
        next_state["stated_preferences"][key] = next_state["stated_preferences"].get(key, 0) + 1

    if weak_signal:
        next_state["weak_signals_seen"] += 1
        bucket_name = prev_style or "unknown"
        bucket = next_state["style_scores"].setdefault(bucket_name, {"up": 0, "down": 0, "weak": 0})
        bucket["weak"] = bucket.get("weak", 0) + 1

    next_state["active_rules"] = _recompute_active_rules(next_state)
    return next_state


def apply_feedback_learning(state: dict[str, Any], reply_style: str, rating: str) -> dict[str, Any]:
    """Update an in-memory learned state dict from an explicit thumbs up/down signal."""
    next_state = {
        "stated_preferences": dict(state.get("stated_preferences") or {}),
        "style_scores": {k: dict(v) for k, v in (state.get("style_scores") or {}).items()},
        "active_rules": list(state.get("active_rules") or []),
        "total_feedback": int(state.get("total_feedback") or 0),
        "weak_signals_seen": int(state.get("weak_signals_seen") or 0),
    }
    if rating in ("up", "down"):
        bucket = next_state["style_scores"].setdefault(reply_style or "unknown", {"up": 0, "down": 0, "weak": 0})
        bucket[rating] = bucket.get(rating, 0) + 1
        next_state["total_feedback"] += 1
    next_state["active_rules"] = _recompute_active_rules(next_state)
    return next_state


def resolve_effective_style(ai_personality: str, learned_state: dict[str, Any] | None) -> dict[str, Any]:
    """Translate active learned preferences into safe style hints for reply generation."""
    rules = list((learned_state or {}).get("active_rules") or [])
    stated = (learned_state or {}).get("stated_preferences") or {}
    effective_personality = ai_personality
    if STYLE_GUIDANCE_TEXT["prefers_concise"] in rules:
        effective_personality = "concise"
    elif STYLE_GUIDANCE_TEXT["prefers_step_by_step"] in rules:
        effective_personality = "structured"
    elif STYLE_GUIDANCE_TEXT["prefers_gentle_questions"] in rules and effective_personality == "structured":
        effective_personality = "empathetic"

    return {
        "effective_personality": effective_personality,
        "validation_first": (
            STYLE_GUIDANCE_TEXT["prefers_validation_first"] in rules
            or stated.get("prefers_validation_first", 0) >= 1
        ),
        "avoid_lists": (
            STYLE_GUIDANCE_TEXT["prefers_gentle_questions"] in rules
            or stated.get("prefers_gentle_questions", 0) >= 1
        ),
        "concise": (
            STYLE_GUIDANCE_TEXT["prefers_concise"] in rules
            or stated.get("prefers_concise", 0) >= 1
        ),
        "warm_tone": (
            STYLE_GUIDANCE_TEXT["prefers_warm_tone"] in rules
            or stated.get("prefers_warm_tone", 0) >= 1
        ),
        "rules": rules,
    }


def build_adaptive_guidance_text(
    learned_state: dict[str, Any] | None,
    global_guidance: list[dict[str, Any]] | None = None,
) -> str:
    """Format safe learned guidance for injection into the LLM system prompt.

    Always reminds the model that safety and professional-care disclaimers take priority.
    """
    lines: list[str] = []
    for rule in (learned_state or {}).get("active_rules") or []:
        lines.append(f"- User preference: {rule}")
    for g_item in (global_guidance or [])[:3]:
        txt = str(g_item.get("guidance_text") or "").strip()
        if txt:
            lines.append(f"- General helpful pattern: {txt}")
    if not lines:
        return ""
    return (
        "\nLearned communication guidance (never overrides crisis safety, honesty, "
        "or the notice that Serene is not a substitute for professional care):\n"
        + "\n".join(lines)
    )


def summarize_learned_preferences(learned_state: dict[str, Any] | None) -> str:
    rules = list((learned_state or {}).get("active_rules") or [])
    if not rules:
        return "No communication patterns learned yet."
    return " ".join(rules)


# ---------------------------------------------------------------------
# 5. Periodic de-identified aggregate refinement job (nightly / CLI)
# ---------------------------------------------------------------------

_GLOBAL_STYLE_TEXT = {
    "gentle_question": "Conversational empathy paired with one gentle follow-up question tends to be rated more helpful.",
    "concise_question": "Short, gentle replies ending in one clear question tend to feel easier to take in.",
    "step_list": "Clear, bite-sized step-by-step guidance works well when users ask for practical help.",
    "empathetic_prose": "Warm reflective paragraphs without clinical jargon tend to resonate well.",
    "concise_prose": "Brief, reassuring responses work well for simple check-ins.",
}


def run_nightly_aggregate_job(db_conn) -> dict[str, Any]:
    """Aggregate de-identified feedback across non-crisis logs to refine global guidance.

    - Explicitly excludes crisis/self-harm rows (`is_crisis_excluded = 0`).
    - Strips PII from every sampled exchange before any counting/analysis.
    - NEVER retrains or modifies base ML/LLM model weights.
    """
    rows = db_conn.execute(
        """
        SELECT user_message, assistant_reply, reply_style, feedback, weak_signal
        FROM chat_learning_logs
        WHERE is_crisis_excluded = 0
          AND (feedback IN ('up', 'down') OR weak_signal IS NOT NULL)
        """
    ).fetchall()

    style_counts: dict[str, dict[str, int]] = {}
    reviewed = 0
    for row in rows:
        # Always de-identify text before any aggregate analysis step
        _clean_user = redact_pii(row["user_message"])
        _clean_reply = redact_pii(row["assistant_reply"])
        _ = (_clean_user, _clean_reply)

        style = str(row["reply_style"] or "unknown")
        if style not in _GLOBAL_STYLE_TEXT:
            continue
        bucket = style_counts.setdefault(style, {"up": 0, "down": 0, "weak": 0})
        if row["feedback"] == "up":
            bucket["up"] += 1
        elif row["feedback"] == "down":
            bucket["down"] += 1
        if row["weak_signal"]:
            bucket["weak"] += 1
        reviewed += 1

    patterns_updated = 0
    for style, counts in style_counts.items():
        pos = counts["up"]
        neg = counts["down"] + counts["weak"]
        total = pos + neg
        if total < 2:
            continue
        rate = round(pos / total, 3)
        if rate >= 0.65:
            text = _GLOBAL_STYLE_TEXT[style]
            db_conn.execute(
                """
                INSERT INTO global_response_guidance (guidance_key, guidance_text, support_count, positive_rate, updated_at)
                VALUES (?, ?, ?, ?, datetime('now'))
                ON CONFLICT(guidance_key) DO UPDATE SET
                    guidance_text = excluded.guidance_text,
                    support_count = excluded.support_count,
                    positive_rate = excluded.positive_rate,
                    updated_at = datetime('now')
                """,
                (style, text, total, rate),
            )
            patterns_updated += 1
        elif rate <= 0.35:
            # Remove guidance that users consistently rated weak
            db_conn.execute(
                "DELETE FROM global_response_guidance WHERE guidance_key = ?",
                (style,),
            )

    note = (
        f"Reviewed {reviewed} de-identified non-crisis feedback exchanges; "
        f"updated {patterns_updated} aggregate guidance pattern(s). Base model untouched."
    )
    db_conn.execute(
        "INSERT INTO learning_job_runs (exchanges_reviewed, patterns_updated, notes) VALUES (?, ?, ?)",
        (reviewed, patterns_updated, note),
    )
    db_conn.commit()
    return {
        "exchanges_reviewed": reviewed,
        "patterns_updated": patterns_updated,
        "notes": note,
        "base_model_modified": False,
    }
