"""Personalized AI memory summarizer and relevance retriever (review-gated)."""

from __future__ import annotations

import re
from typing import Any

TOPIC_RULES: list[tuple[str, str, list[str], str]] = [
    (
        "studies",
        "study-related stress",
        ["exam", "exams", "study", "studies", "college", "school", "assignment", "grades", "finals", "university"],
        "Is it related to your studies again, or is something else weighing on you today?",
    ),
    (
        "work",
        "work and deadline pressure",
        ["work", "job", "deadline", "deadlines", "boss", "project", "burnout", "office", "career"],
        "Is this tied to the work or deadline pressure you mentioned before, or something different today?",
    ),
    (
        "sleep",
        "sleep disruption and fatigue",
        ["sleep", "insomnia", "exhausted", "tired", "fatigue", "sleepless", "night", "rest"],
        "Has sleep been tough again lately, or is something else draining your energy today?",
    ),
    (
        "anxiety",
        "anxiety and overthinking",
        ["anxious", "anxiety", "panic", "overthinking", "worried", "worry", "racing thoughts", "nervous"],
        "Does this feel similar to the anxious or overthinking moments you shared earlier, or does it feel different this time?",
    ),
    (
        "loneliness",
        "feeling isolated or disconnected",
        ["lonely", "alone", "isolated", "disconnected", "no friends", "nobody"],
        "Are you feeling that same sense of disconnection you mentioned before, or did something new happen?",
    ),
]

STYLE_PHRASES = {
    "empathetic": "supportive, empathetic responses",
    "calm_coach": "calm, practical step-by-step suggestions",
    "structured": "clear, structured checklists and takeaways",
    "concise": "short, gentle, concise check-ins",
}

STRESS_WORDS = {"stress", "stressed", "stressful", "overwhelmed", "pressure", "again", "heavy", "tough", "hard", "rough"}


def _tokenize(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", text.lower()) if w not in {"the", "and", "for", "with", "that", "this", "have", "from", "been", "just", "very", "feel", "feeling"}}


def summarize_conversation(
    messages: list[dict[str, Any]],
    *,
    ai_personality: str = "empathetic",
) -> tuple[str, list[str]]:
    """
    Create a concise, neutral AI-suggested summary for user review.
    Never labels the user with a clinical diagnosis.
    """
    user_texts = [str(m.get("content", "")).strip() for m in messages if m.get("role") == "user" and m.get("content")]
    if not user_texts:
        return "User opened a brief check-in conversation.", ["general"]

    combined = " ".join(user_texts).lower()
    matched_topics: list[str] = []
    matched_phrases: list[str] = []

    for key, phrase, keywords, _question in TOPIC_RULES:
        if any(re.search(rf"\b{re.escape(kw)}\b", combined) for kw in keywords):
            matched_topics.append(key)
            matched_phrases.append(phrase)

    if any(w in combined for w in ("stress", "stressed", "overwhelm", "pressure")):
        if "stress" not in matched_topics:
            matched_topics.append("stress")

    style_desc = STYLE_PHRASES.get(ai_personality, STYLE_PHRASES["empathetic"])

    if matched_phrases:
        topics_text = (
            matched_phrases[0]
            if len(matched_phrases) == 1
            else ", ".join(matched_phrases[:-1]) + f" and {matched_phrases[-1]}"
        )
        summary = (
            f"User has mentioned {topics_text} and prefers {style_desc} "
            "with practical, manageable suggestions."
        )
    else:
        snippet = user_texts[0][:90].rstrip(".!?")
        summary = (
            f"User reflected on: \"{snippet}\" and prefers {style_desc} "
            "with gentle, non-judgmental follow-ups."
        )
        matched_topics.append("reflection")

    return summary, sorted(set(matched_topics))


def retrieve_relevant_memories(
    message: str,
    approved_memories: list[dict[str, Any]],
    user_memory_summary: str = "",
    *,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """
    Retrieve the most relevant **user-approved** memories for the current message.
    Unapproved `pending_review` memories must NEVER be passed to this function.
    """
    msg_tokens = _tokenize(message)
    msg_low = message.lower()
    has_stress_cue = any(w in msg_low for w in STRESS_WORDS)

    scored: list[tuple[float, dict[str, Any]]] = []

    for mem in approved_memories:
        # Defensive check: refuse unapproved entries even if caller passed them by mistake
        if mem.get("status") != "approved":
            continue
        summary = str(mem.get("summary", ""))
        tags = [str(t).lower() for t in (mem.get("topic_tags") or [])]
        mem_tokens = _tokenize(summary) | set(tags)

        overlap = len(msg_tokens & mem_tokens)
        score = float(overlap)

        # Boost topic memories when user says "I'm stressed again" / similar recurring cues
        if has_stress_cue and (
            "stress" in mem_tokens
            or any(t in ("studies", "work", "sleep", "anxiety") for t in tags)
        ):
            score += 2.0
        if "again" in msg_low:
            score += 1.0

        # Small baseline so recent approved context is gently considered
        if score > 0:
            scored.append((score, mem))

    scored.sort(key=lambda item: item[0], reverse=True)
    results = [m for _s, m in scored[:top_k]]

    if user_memory_summary and user_memory_summary.strip() and len(results) < top_k:
        results.append({
            "id": None,
            "summary": user_memory_summary.strip(),
            "topic_tags": ["preference"],
            "status": "approved",
            "source": "user",
        })

    return results


def build_memory_recall_question(
    message: str,
    relevant_memories: list[dict[str, Any]],
) -> str | None:
    """Return a gentle tentative recall question when user echoes a previously approved theme."""
    if not relevant_memories:
        return None
    low = message.lower()
    recurring_cue = any(w in low for w in ("again", "still", "back", "same thing", "stressed", "overwhelmed", "exhausted", "anxious"))
    if not recurring_cue:
        return None

    combined_tags: set[str] = set()
    combined_text = " ".join(str(m.get("summary", "")).lower() for m in relevant_memories)
    for m in relevant_memories:
        combined_tags.update(str(t).lower() for t in (m.get("topic_tags") or []))

    for key, _phrase, keywords, recall_q in TOPIC_RULES:
        # Don't repeat if user already explicitly named the topic in the current message
        if any(re.search(rf"\b{re.escape(kw)}\b", low) for kw in keywords):
            continue
        if key in combined_tags or any(kw in combined_text for kw in keywords[:4]):
            return recall_q
    return None
