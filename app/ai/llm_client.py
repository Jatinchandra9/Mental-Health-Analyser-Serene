"""Hybrid AI response engine: Ollama / OpenAI-compatible streaming + context-aware fallback."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Iterator

from app.ai.emotional_understanding import understand_emotions
from app.ai.hinglish_nlp import analyze_hinglish_context, detect_language, generate_hinglish_reply
from app.ai.memory_engine import build_memory_recall_question
from app.ai.prompts import build_system_prompt
from app.ai.safety import (
    HELPLINE_TEXT,
    MEDICATION_REFUSAL_TEXT,
    SafetyResult,
    get_safety_response,
    sanitize_output,
)
from app.security import validate_llm_endpoint
from multilingual_ml.hinglish_normalizer import detect_language_detailed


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
    adaptive_guidance: str = "",
) -> Iterator[str]:
    """Stream tokens from an allowlisted OpenAI-compatible local LLM server."""
    ok, reason = validate_llm_endpoint(endpoint)
    if not ok:
        raise ValueError(reason)
    lang_meta = detect_language_detailed(user_msg)
    system_prompt = build_system_prompt(
        stage=stage,
        ai_personality=ai_personality,
        memory_summary=memory_summary,
        relevant_memories=relevant_memories,
        safety_level=safety_level,
        analysis_context=analysis_context,
        adaptive_guidance=adaptive_guidance,
        user_language=lang_meta.get("language", "english"),
        mix_style=lang_meta.get("mix_style", ""),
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
    adaptive_guidance: str = "",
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
                adaptive_guidance=adaptive_guidance,
            )
        )
        text = "".join(chunks).strip()
        return sanitize_output(text) if text else None
    except Exception:
        return None


def _detect_topic(text: str) -> str | None:
    u = understand_emotions(text)
    if u.get("life_topic"):
        return u["life_topic"]["topic"]
    low = text.lower()
    if u.get("positive_emotions") and not u.get("negative_emotions"):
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
    style_hints: dict | None = None,
    context_digest: dict | None = None,
    user_need: str = "empathy_and_support",
) -> str:
    """Context-aware, non-judgmental fallback reply adhering to all system prompt rules."""
    if crisis or safety_level == "crisis":
        return HELPLINE_TEXT

    if is_medication_request:
        return MEDICATION_REFUSAL_TEXT

    history = history or []
    lang_info = detect_language_detailed(user_msg)
    lang = lang_info.get("chat_language", "english")
    if analysis_context and analysis_context.strip():
        if lang == "hinglish":
            return sanitize_output(
                "Chalo is **Emotional Analysis** ko ek saath calmly dekhte hain — yaad rakhna, yeh sirf likhe hue text par ek AI reflection hai, medical diagnosis nahi.\n\n"
                f"**Jo signals mile:** {analysis_context.strip()}\n\n"
                "Tumhe ismein se kaunsa part apni real feeling ke sabse close laga — ya kuch alag feel ho raha hai?"
            )
        if lang == "hindi":
            return sanitize_output(
                "आइए इस **भावनात्मक विश्लेषण** को शांति से समझते हैं — यह केवल आपके संदेश पर आधारित एक AI अनुमान है, कोई मेडिकल जांच नहीं।\n\n"
                f"**मुख्य संकेत:** {analysis_context.strip()}\n\n"
                "इसमें से कौन-सी बात आपको अपनी असली भावना के सबसे करीब लगी?"
            )
        return sanitize_output(
            "Let's look at that **Emotional Analysis** gently together—remember, it only reflects "
            "wording signals in that single piece of text, not a diagnosis or your whole experience.\n\n"
            f"**What stood out:** {analysis_context.strip()}\n\n"
            "**A grounded way to reflect:**\n"
            "- Notice whether those detected emotions actually match how you're feeling inside—it's completely okay if they don't.\n"
            "- Try a brief pause (4-4-6 breathing or writing down one honest sentence about what felt hardest).\n"
            "- If any heavy feelings have been lingering, consider sharing them with someone you trust or a licensed counselor.\n\n"
            "Which part of that analysis felt most accurate—or surprising—to you?"
        )

    recall_q = build_memory_recall_question(user_msg, relevant_memories or [])
    if recall_q:
        if lang == "hinglish":
            return sanitize_output(
                "Lag raha hai abhi mann par kaafi load hai. Agar pehle wali situation abhi bhi bother kar rahi hai ya koi nayi baat hai, toh aaram se share kar sakte ho.\n\n"
                "Abhi sabse zyada kis cheez ka tension lag raha hai?"
            )
        if lang == "hindi":
            return sanitize_output(
                "लग रहा है अभी मन पर काफी दबाव है। अगर पुरानी बात अभी भी परेशान कर रही है या कुछ नया हुआ है, तो आराम से बता सकते हैं।\n\n"
                "अभी सबसे ज़्यादा किस बात की चिंता सता रही है?"
            )
        return sanitize_output(
            f"I'm sorry you're feeling weighed down right now. **{recall_q}**\n\n"
            "We can take it one small, manageable step at a time—whether that's a brief breathing reset "
            "or simply talking through what's coming up for you."
        )

    hl_info = analyze_hinglish_context(user_msg)
    if lang in ("hinglish", "hindi"):
        hl_reply = generate_hinglish_reply(
            user_msg,
            language=lang,
            mix_style=lang_info.get("mix_style", ""),
            history=history,
            analysis=hl_info,
            ai_personality=ai_personality,
            safety_level=safety_level or "safe",
            memory_summary=memory_summary,
            style_hints=style_hints,
            context_digest=context_digest,
            user_need=user_need,
        )
        if hl_reply:
            return sanitize_output(hl_reply)

    if user_need == "ending_conversation":
        return sanitize_output("Take care of yourself—I'm right here whenever you want to check back in.")

    understanding = understand_emotions(user_msg, history=history)
    low_clean = user_msg.lower().strip()

    # 1. General mental well-being education (non-diagnostic)
    if understanding.get("education"):
        edu = understanding["education"]
        return sanitize_output(
            f"**{edu['title']}**\n\n{edu['body']}\n\n{edu['follow_up']}"
        )

    # 2. Contextual meaning (comparison, numbness, lonely around people, anger unclear cause, mixed feelings, etc.)
    ctx_hit = understanding.get("context_hit")
    if ctx_hit:
        opener = ctx_hit["reply_opener"]
        tip = ctx_hit["reply_tip"]
        follow_up = ctx_hit["reply_question"]
        if ai_personality == "structured":
            body = (
                f"{opener}\n\n**Suggested next steps:**\n"
                f"- **Pause & notice:** {tip}\n"
                f"- **Reflect:** {follow_up}"
            )
        elif ai_personality == "concise":
            body = f"{opener} {follow_up}"
        else:
            body = f"{opener}\n\n{tip}\n\n{follow_up}"
        shift_line = f"\n\n*{understanding['shift_note']}*" if understanding.get("shift_note") else ""
        return sanitize_output(body + shift_line)

    # 3. Greeting
    if re.match(r"^(hi|hello|hey|good morning|good evening|good afternoon)\b", low_clean) and not understanding.get("emotions"):
        return (
            "Hi! I'm **Serene**, a supportive educational assistant here to listen without judgment. "
            "Whenever you're ready, tell me a little about how your day has been going—whether something's "
            "weighing on you or you just want a quiet check-in.\n\n"
            "What's on your mind today?"
        )

    # 4. Pure positive emotions (recognize achievements, gratitude, motivation)
    if understanding.get("valence") == "positive":
        pos_names = ", ".join(e.lower() for e in understanding["positive_emotions"][:3])
        return sanitize_output(
            f"It sounds like you're experiencing some lighter feelings ({pos_names})—I'm really glad you shared that. "
            "Taking a moment to notice achievements or what brought that calm can help you stay connected to it later on.\n\n"
            "What do you think contributed most to feeling this way today?"
        )

    # 5. Broad life situations (breakups, grief, family conflict, friendship, body image, procrastination, anger, self-esteem, etc.)
    lt = understanding.get("life_topic")
    topic = _detect_topic(user_msg)
    prior_topic = _recent_context_topic(history)
    is_follow_up = prior_topic is not None and topic is None

    if lt:
        opener = lt["opener"]
        tip = lt["tip"]
        follow_up = lt["question"]
        turn_idx = len(history) // 2
        if turn_idx % 3 == 1:
            opener = "I'm still here listening with you. " + opener
            follow_up = "Would you like to unpack what happened just before this feeling picked up?"
        elif turn_idx % 3 == 2:
            opener = "Thank you for sticking with this check-in. " + opener
            follow_up = "What tiny moment of relief or support feels most realistic for the next hour?"
    elif is_follow_up:
        label = prior_topic.replace("_", " ")
        opener = f"Thank you for sharing more about what's been happening alongside the {label} you mentioned earlier."
        tip = "Take one gentle step at a time—you don't need to figure out everything in a single moment."
        follow_up = "What feels most helpful to focus on right now?"
    elif understanding.get("is_uncertain") and stage == "minimum":
        opener = "Thank you for reaching out. It's a little hard to tell exactly how you're feeling from a short message, and I don't want to guess."
        tip = "Take your time—you can share as much or as little as feels comfortable."
        follow_up = "What's been on your mind most today?"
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

    hints = style_hints or {}
    effective_personality = hints.get("effective_personality", ai_personality)
    validation_first = bool(hints.get("validation_first"))
    avoid_lists = bool(hints.get("avoid_lists"))

    if effective_personality == "structured" and not avoid_lists:
        body = (
            f"{opener}\n\n"
            f"**Suggested next steps:**\n"
            f"- **Reflect:** Notice what feels most pressing without judging yourself.\n"
            f"- **Self-care:** {tip}\n"
            f"- **Follow-up:** {follow_up}"
        )
    elif validation_first:
        body = f"{opener}\n\nI'm here to listen with you—no need to rush into fixing anything yet.\n\n{follow_up}"
    elif effective_personality == "calm_coach":
        body = f"{opener}\n\n**One calm step to try:** {tip}\n\n{follow_up}"
    elif effective_personality == "concise" or hints.get("concise"):
        body = f"{opener} {follow_up}"
    elif avoid_lists:
        body = f"{opener}\n\n{follow_up}"
    else:
        body = f"{opener}\n\n{tip}\n\n{follow_up}"

    return sanitize_output(f"{body}{support_note}{memory_note}")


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
    adaptive_guidance: str = "",
    style_hints: dict | None = None,
    delay_seconds: float = 0.025,
) -> Iterator[tuple[str, str]]:
    """
    Hybrid streaming engine yielding (event_type, text_or_engine):
    - If safety.is_crisis: immediately streams safe crisis helpline text (never hits LLM).
    - Else if endpoint configured: tries real Ollama/OpenAI-compatible SSE stream first.
    - Else (or if endpoint unreachable): streams upgraded context-aware hybrid reply.
    """
    user_lang = detect_language(user_msg)
    if safety.is_crisis or safety.is_clarify:
        yield ("engine", "safety_guard")
        msg = get_safety_response(safety, user_lang)
        for chunk in stream_reply_chunks(msg, delay_seconds=delay_seconds):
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
                adaptive_guidance=adaptive_guidance,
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
        style_hints=style_hints,
    )
    yield ("engine", "hybrid_builtin")
    for chunk in stream_reply_chunks(fallback, delay_seconds=delay_seconds):
        yield ("token", chunk)
