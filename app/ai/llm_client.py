"""Hybrid AI response engine: Ollama / OpenAI-compatible streaming + context-aware fallback."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Iterator

from app.ai.memory_engine import build_memory_recall_question
from app.ai.prompts import build_system_prompt
from app.ai.safety import HELPLINE_TEXT, MEDICATION_REFUSAL_TEXT, SafetyResult, sanitize_output
from app.security import validate_llm_endpoint


def _chat_completions_url(endpoint: str) -> str:
    url = endpoint.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions" if url.endswith("/v1") else "/v1/chat/completions"
    return url


def _build_messages(
    system_prompt: str,
    history: list[dict],
    user_msg: str,
) -> list[dict[str, str]]:
    messages = [{"role": "system", "content": system_prompt}]
    for item in history[-10:]:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": str(role), "content": str(content)})
    # Avoid duplicating user_msg if history already ends with it
    if not messages or messages[-1].get("role") != "user" or messages[-1].get("content") != user_msg:
        messages.append({"role": "user", "content": user_msg})
    return messages


def check_local_llm(endpoint: str) -> dict:
    """Probe an optional allowlisted local Ollama / OpenAI-compatible endpoint."""
    if not endpoint:
        return {"available": False, "engine": "hybrid_builtin", "models": [], "message": "No local LLM URL configured."}
    ok, reason = validate_llm_endpoint(endpoint)
    if not ok:
        return {"available": False, "blocked": True, "engine": "hybrid_builtin", "models": [], "message": reason}
    base = endpoint.rstrip("/")
    if base.endswith("/chat/completions"):
        base = base.rsplit("/chat/completions", 1)[0]
    models_url = base if base.endswith("/v1") else base + "/v1"
    models_url += "/models"

    req = urllib.request.Request(models_url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("id", "") for m in data.get("data", []) if isinstance(m, dict) and m.get("id")]
            return {
                "available": True,
                "engine": "ollama_local",
                "models": models[:12],
                "message": f"Connected ({len(models)} model{'s' if len(models) != 1 else ''} available).",
            }
    except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        return {
            "available": False,
            "engine": "hybrid_builtin",
            "models": [],
            "message": f"Could not reach endpoint ({exc.__class__.__name__}). Using built-in hybrid engine.",
        }


def stream_local_llm(
    endpoint: str,
    model_name: str,
    history: list[dict],
    user_msg: str,
    stage: str,
    *,
    ai_personality: str = "empathetic",
    memory_summary: str = "",
    relevant_memories: list[dict] | None = None,
    safety_level: str = "safe",
    analysis_context: str = "",
) -> Iterator[str]:
    """Stream tokens from an allowlisted OpenAI-compatible local LLM server."""
    ok, reason = validate_llm_endpoint(endpoint)
    if not ok:
        raise ValueError(reason)
    system_prompt = build_system_prompt(
        stage=stage,
        ai_personality=ai_personality,
        memory_summary=memory_summary,
        relevant_memories=relevant_memories,
        safety_level=safety_level,
        analysis_context=analysis_context,
    )
    payload = json.dumps({
        "model": model_name or "llama3.2",
        "messages": _build_messages(system_prompt, history, user_msg),
        "temperature": 0.65,
        "max_tokens": 360,
        "stream": True,
    }).encode("utf-8")

    req = urllib.request.Request(
        _chat_completions_url(endpoint),
        data=payload,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=25) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if chunk_str == "[DONE]":
                break
            try:
                data = json.loads(chunk_str)
            except json.JSONDecodeError:
                continue
            choices = data.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content")
            if delta:
                yield delta


def call_local_llm(
    endpoint: str,
    model_name: str,
    history: list[dict],
    user_msg: str,
    stage: str,
    *,
    ai_personality: str = "empathetic",
    memory_summary: str = "",
    relevant_memories: list[dict] | None = None,
    safety_level: str = "safe",
    analysis_context: str = "",
) -> str | None:
    """Non-streaming wrapper around the local OpenAI-compatible LLM endpoint."""
    if not endpoint:
        return None
    try:
        chunks = list(
            stream_local_llm(
                endpoint,
                model_name,
                history,
                user_msg,
                stage,
                ai_personality=ai_personality,
                memory_summary=memory_summary,
                relevant_memories=relevant_memories,
                safety_level=safety_level,
                analysis_context=analysis_context,
            )
        )
        text = "".join(chunks).strip()
        return sanitize_output(text) if text else None
    except Exception:
        return None


def _detect_topic(text: str) -> str | None:
    low = text.lower()
    if any(w in low for w in ("sleep", "insomnia", "tired", "exhausted", "can't sleep", "fatigue", "sleepless")):
        return "sleep"
    if any(w in low for w in ("exam", "study", "studies", "work", "deadline", "college", "school", "job", "pressure", "burnout", "tension", "तनाव")):
        return "pressure"
    if any(w in low for w in ("anxious", "anxiety", "panic", "worried", "heart racing", "overthinking", "nervous", "darr", "घबराहट", "चिंता")):
        return "anxiety"
    if any(w in low for w in ("lonely", "alone", "nobody", "isolated", "no friends", "disconnected", "akela", "अकेला")):
        return "loneliness"
    if any(w in low for w in ("sad", "उदास", "दुखी", "udaas", "dukhi", "cry", "crying", "hurt")):
        return "sadness"
    if any(w in low for w in ("happy", "good", "great", "better", "grateful", "relieved", "calm", "excited", "proud", "खुश", "khush")):
        return "positive"
    if re.match(r"^(hi|hello|hey|good morning|good evening|good afternoon)\b", low.strip()):
        return "greeting"
    return None


def _recent_context_topic(history: list[dict]) -> str | None:
    for item in reversed(history[-6:]):
        if item.get("role") == "user":
            topic = _detect_topic(str(item.get("content", "")))
            if topic and topic not in ("greeting", "positive"):
                return topic
    return None


def generate_empathetic_reply(
    user_msg: str,
    stage: str,
    confidence: float,
    crisis: bool,
    *,
    ai_personality: str = "empathetic",
    memory_summary: str = "",
    relevant_memories: list[dict] | None = None,
    history: list[dict] | None = None,
    safety_level: str | None = None,
    analysis_context: str = "",
    is_medication_request: bool = False,
) -> str:
    """Context-aware, non-judgmental fallback reply adhering to all system prompt rules."""
    if crisis or safety_level == "crisis":
        return HELPLINE_TEXT

    if is_medication_request:
        return MEDICATION_REFUSAL_TEXT

    if analysis_context and analysis_context.strip():
        return sanitize_output(
            "Let's look at that **Emotional Analysis** gently together—remember, it only reflects "
            "wording signals in that single piece of text, not a diagnosis or your whole experience.\n\n"
            f"**What the model noticed:** {analysis_context.strip()}\n\n"
            "**A grounded way to reflect:**\n"
            "- Notice whether those detected emotions actually match how you're feeling inside—it's completely okay if they don't.\n"
            "- Try a brief pause (4-4-6 breathing or writing down one honest sentence about what felt hardest).\n"
            "- If any heavy feelings have been lingering, consider sharing them with someone you trust or a licensed counselor.\n\n"
            "Which part of that analysis felt most accurate—or surprising—to you?"
        )

    recall_q = build_memory_recall_question(user_msg, relevant_memories or [])
    if recall_q:
        return sanitize_output(
            f"I'm sorry you're feeling weighed down right now. **{recall_q}**\n\n"
            "We can take it one small, manageable step at a time—whether that's a brief breathing reset "
            "or simply talking through what's coming up for you."
            f"\n\n*(Using your approved memory context gently. ML text reading: **{stage.title()}** "
            f"stage, {round(confidence * 100)}% confidence — not a medical diagnosis.)*"
        )

    history = history or []
    topic = _detect_topic(user_msg)
    prior_topic = _recent_context_topic(history)
    is_follow_up = prior_topic is not None and topic is None

    if topic == "greeting":
        return (
            "Hi! I'm **Serene**, a supportive educational assistant here to listen without judgment. "
            "Whenever you're ready, tell me a little about how your day has been going—whether something's "
            "weighing on you or you just want a quiet check-in.\n\n"
            "What's on your mind today?"
        )

    if topic == "positive":
        return (
            "It sounds like you've been having some steadier or lighter moments—I'm glad you shared that. "
            "Noticing what helps when things feel calmer can be really grounding later on.\n\n"
            "What do you think contributed most to feeling this way today?"
        )

    topic_map = {
        "sleep": (
            "It sounds like running low on rest may have been wearing on you, and that can make everything else feel heavier.",
            "Tonight, you might try stepping away from screens 30 minutes before bed, keeping the room dim, and jotting down tomorrow's worries on paper so your mind gets a break.",
            "What usually keeps you up or drains your energy most at night?",
        ),
        "pressure": (
            "From what you shared, it sounds like you could be carrying a lot of pressure right now.",
            "If it helps, try picking just **one small 20-minute block** for the most urgent item, then take a 5-minute reset away from screens—stretch, breathe, or drink some water.",
            "Which part of your workload or studies feels heaviest at the moment?",
        ),
        "anxiety": (
            "It sounds like your mind may be working overtime right now, and that can feel exhausting to sit with.",
            "You could try a **4-4-6 breathing reset** (inhale for 4 seconds, hold for 4, exhale gently for 6, repeated 4 times) or **5-4-3-2-1 grounding** using your surroundings.",
            "Did something specific spark those feelings today, or has the tension been building quietly?",
        ),
        "loneliness": (
            "It sounds like things may have felt isolating lately, and feeling disconnected can really hurt.",
            "Even a tiny step can soften that weight—sending a quick message to someone you trust, spending a little time in a calm shared space, or writing out what you wish someone understood.",
            "Is there one person in your life—even casually—you'd feel okay sending a short hello to?",
        ),
        "sadness": (
            "It sounds like today may be feeling heavy or low, and I'm glad you felt able to share that here.",
            "You don't need to force cheerfulness—a small anchor like water, stepping near daylight, or jotting down one honest sentence can help give that weight somewhere to sit.",
            "What feels like the hardest part of today right now?",
        ),
    }

    turn_idx = len(history) // 2

    if is_follow_up and prior_topic in topic_map:
        label = {
            "sleep": "sleep and exhaustion",
            "pressure": "study or work pressure",
            "anxiety": "anxiety and racing thoughts",
            "loneliness": "feeling disconnected",
            "sadness": "low mood",
        }[prior_topic]
        opener = f"Thank you for sharing more about what's been happening alongside the {label} you mentioned earlier."
        _, tip, follow_up = topic_map[prior_topic]
    elif topic in topic_map:
        opener, tip, follow_up = topic_map[topic]
        # Vary phrasing across repeated check-ins so replies never copy-paste identically
        if turn_idx % 3 == 1:
            opener = "I'm still here listening with you. " + opener
            follow_up = "Would you like to unpack what happened just before this feeling picked up?"
        elif turn_idx % 3 == 2:
            opener = "Thank you for sticking with this check-in. " + opener
            follow_up = "What tiny moment of relief or support feels most realistic for the next hour?"
    else:
        openers = {
            "minimum": "Thank you for checking in—it sounds like you're taking a thoughtful moment to pause.",
            "mild": "It sounds like there may be some noticeable stress or low energy sitting in the background lately.",
            "moderate": "It sounds like things may have felt pretty heavy recently, and I appreciate you being open about it.",
            "severe": "It sounds like you could be going through a really difficult stretch right now, and you don't have to carry it by yourself.",
        }
        tips = {
            "minimum": "Small steady habits—like fresh air, hydration, and regular check-ins—go a long way.",
            "mild": "Small anchors can help: 10 minutes of daylight or gentle movement, water, and taking one thing at a time.",
            "moderate": "Consider lowering the bar to just one manageable task today, and sharing what you're carrying with someone you trust.",
            "severe": "When feelings feel this intense, talking with a licensed counselor, psychologist, or doctor can offer real, tailored support.",
        }
        follow_ups = {
            "minimum": "Is there anything specific you'd like to reflect on or prepare for this week?",
            "mild": "What's been taking up the most headspace for you over the past few days?",
            "moderate": "How long have things felt this heavy, and who do you feel safest opening up to?",
            "severe": "Would you feel open to reaching out to a trusted friend, family member, or professional soon?",
        }
        opener = openers.get(stage, openers["mild"])
        tip = tips.get(stage, tips["mild"])
        follow_up = follow_ups.get(stage, follow_ups["mild"])

    support_note = ""
    if safety_level == "elevated" or stage in ("moderate", "severe"):
        support_note = (
            "\n\n*If these feelings keep sticking around or feel hard to handle alone, speaking with a "
            "licensed mental health professional or counselor can really help—I'm here to support you, "
            "not replace professional care.*"
        )

    memory_note = ""
    if memory_summary and memory_summary.strip() and ai_personality != "concise":
        memory_note = "\n\n*(Keeping your saved preferences and context in mind.)*"

    if ai_personality == "structured":
        body = (
            f"{opener}\n\n"
            f"**Suggested next steps:**\n"
            f"- **Reflect:** Notice what feels most pressing without judging yourself.\n"
            f"- **Self-care:** {tip}\n"
            f"- **Follow-up:** {follow_up}"
        )
    elif ai_personality == "calm_coach":
        body = f"{opener}\n\n**One calm step to try:** {tip}\n\n{follow_up}"
    elif ai_personality == "concise":
        body = f"{opener} {tip} {follow_up}"
    else:
        body = f"{opener}\n\n{tip}\n\n{follow_up}"

    stage_note = (
        f"\n\n*ML text reading: **{stage.title()}** stage ({round(confidence * 100)}% model confidence). "
        "Statistical estimate only, not a medical diagnosis.*"
    )
    return sanitize_output(f"{body}{support_note}{memory_note}{stage_note}")


def stream_reply_chunks(text: str, delay_seconds: float = 0.025) -> Iterator[str]:
    """Yield natural word-grouped chunks for SSE streaming of the built-in hybrid reply."""
    tokens = re.findall(r"\S+\s*|\n+", text)
    batch_size = 3
    for i in range(0, len(tokens), batch_size):
        yield "".join(tokens[i : i + batch_size])
        if delay_seconds > 0 and i + batch_size < len(tokens):
            time.sleep(delay_seconds)


def generate_stream(
    *,
    endpoint: str,
    model_name: str,
    history: list[dict],
    user_msg: str,
    stage: str,
    confidence: float,
    safety: SafetyResult,
    ai_personality: str = "empathetic",
    memory_summary: str = "",
    relevant_memories: list[dict] | None = None,
    analysis_context: str = "",
    delay_seconds: float = 0.025,
) -> Iterator[tuple[str, str]]:
    """
    Hybrid streaming engine yielding (event_type, text_or_engine):
    - If safety.is_crisis: immediately streams safe crisis helpline text (never hits LLM).
    - Else if endpoint configured: tries real Ollama/OpenAI-compatible SSE stream first.
    - Else (or if endpoint unreachable): streams upgraded context-aware hybrid reply.
    """
    if safety.is_crisis:
        yield ("engine", "safety_guard")
        note = (
            "*(I notice you mentioned a story or fictional context—even so, I always keep support numbers "
            "handy just in case.)*\n\n"
            if safety.is_fictional_context
            else ""
        )
        for chunk in stream_reply_chunks(note + HELPLINE_TEXT, delay_seconds=delay_seconds):
            yield ("token", chunk)
        return

    if safety.is_medication_request:
        yield ("engine", "safety_guard")
        for chunk in stream_reply_chunks(MEDICATION_REFUSAL_TEXT, delay_seconds=delay_seconds):
            yield ("token", chunk)
        return

    if endpoint:
        try:
            started = False
            for token in stream_local_llm(
                endpoint,
                model_name,
                history,
                user_msg,
                stage,
                ai_personality=ai_personality,
                memory_summary=memory_summary,
                relevant_memories=relevant_memories,
                safety_level=safety.level,
                analysis_context=analysis_context,
            ):
                if not started:
                    yield ("engine", "ollama_local")
                    started = True
                yield ("token", token)
            if started:
                return
        except Exception:
            pass

    fallback = generate_empathetic_reply(
        user_msg,
        stage,
        confidence,
        False,
        ai_personality=ai_personality,
        memory_summary=memory_summary,
        relevant_memories=relevant_memories,
        history=history,
        safety_level=safety.level,
        analysis_context=analysis_context,
    )
    yield ("engine", "hybrid_builtin")
    for chunk in stream_reply_chunks(fallback, delay_seconds=delay_seconds):
        yield ("token", chunk)
