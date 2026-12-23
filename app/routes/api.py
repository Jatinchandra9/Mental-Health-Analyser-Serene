"""JSON & SSE API routes implementing the hybrid AI chat pipeline."""

from __future__ import annotations

import json
import secrets

from flask import Blueprint, Response, current_app, g, jsonify, request, session, stream_with_context

from app.ai import (
    EMOTION_ORDER,
    analyze_full_conversation,
    analyze_hinglish_context,
    analyze_text,
    apply_feedback_learning,
    apply_user_message_learning,
    build_adaptive_guidance_text,
    build_friendly_checkin,
    build_personal_dashboard_insights,
    build_system_prompt,
    check_local_llm,
    classify_reply_style,
    detect_language,
    detect_weak_reply_signal,
    generate_stream,
    get_dass_questions_payload,
    predict_chat_stage,
    predict_dass,
    resolve_effective_style,
    retrieve_relevant_memories,
    sanitize_output,
    screen_input,
    summarize_conversation,
    understand_emotions,
)
from app.ai.llm_client import stream_reply_chunks
from conversational_ai.dialogue_manager import run_conversational_turn
from multilingual_ml.predict_emotion import analyze_emotion
from app.database import (
    count_user_learning_logs,
    create_conversation,
    create_conversation_memory,
    create_journal_entry,
    create_mood_log,
    delete_all_analyses,
    delete_all_conversations,
    delete_analysis,
    delete_conversation,
    delete_conversation_memory,
    delete_conversation_report,
    delete_journal_entry,
    delete_last_assistant_message,
    delete_mood_log,
    delete_self_care_log,
    get_approved_memories,
    get_conversation,
    get_conversation_messages,
    get_conversation_report,
    get_last_learning_log,
    get_latest_learning_job_run,
    get_learned_preferences,
    get_recent_assessments,
    get_recent_messages,
    get_user_analyses,
    get_user_memory,
    get_user_preferences,
    list_conversation_memories,
    list_conversation_reports,
    list_conversations,
    list_global_response_guidance,
    list_journal_entries,
    list_mood_logs,
    list_self_care_logs,
    log_chat_learning_exchange,
    log_self_care_activity,
    record_learning_feedback,
    rename_conversation,
    reset_user_learning,
    save_analysis,
    save_assessment,
    save_chat_message,
    save_conversation_report,
    save_learned_preferences,
    save_user_memory,
    save_user_preferences,
    set_learning_enabled,
    update_conversation_memory,
    update_conversation_report,
    update_journal_entry,
    upsert_pending_conversation_summary,
)

from app.security import rate_limiter, validate_llm_endpoint

api_bp = Blueprint("api", __name__, url_prefix="/api")

MAX_MESSAGE_LENGTH = 4000


def _json_dict() -> dict:
    """Safely parse request JSON body, returning {} for null, arrays, strings, or numbers."""
    raw = request.get_json(silent=True)
    return raw if isinstance(raw, dict) else {}


def _registry():
    return current_app.extensions.get("model_registry")


def _require_registry():
    reg = _registry()
    if reg is None:
        return None, (
            jsonify({"error": current_app.extensions.get("model_error") or "ML models are not available."}),
            503,
        )
    return reg, None


def _check_api_rate_limit(bucket: str, limit: int = 60, window_s: int = 60):
    if not current_app.config.get("RATE_LIMIT_ENABLED", True):
        return None
    allowed, retry = rate_limiter.check(f"api:{bucket}:{request.remote_addr}", limit, window_s)
    if not allowed:
        return jsonify({"error": "Rate limit exceeded. Please slow down."}), 429, {"Retry-After": str(retry)}
    return None


def _owner_identity() -> tuple[int | None, str | None]:
    """Return (user_id, guest_key) so users and guests stay strictly isolated."""
    if g.user is not None:
        return g.user["id"], None
    guest_key = session.get("guest_key")
    if not guest_key:
        guest_key = secrets.token_urlsafe(16)
        session["guest_key"] = guest_key
    return None, guest_key


def _make_title(message: str) -> str:
    compact = " ".join(message.strip().split())
    if len(compact) <= 44:
        return compact or "New conversation"
    return compact[:41].rstrip() + "..."


def _sse_event(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload)}\n\n"


def _prepare_chat_pipeline(data: dict) -> tuple[dict | None, tuple[Response, int] | None]:
    """
    Execute steps 1–6 of the chat pipeline:
    validate input -> safety screening -> load conversation & recent context ->
    load user memory/prefs -> local ML prediction -> save user message & analysis.
    """
    raw_message = data.get("message")
    if (err := _session_auth_error()) is not None:
        return None, err
    if not isinstance(raw_message, str):
        return None, (jsonify({"error": "Message must be a text string."}), 400)
    message = raw_message.strip()
    if not message:
        return None, (jsonify({"error": "Message cannot be empty."}), 400)
    if len(message) > MAX_MESSAGE_LENGTH:
        return None, (jsonify({"error": f"Message is too long (max {MAX_MESSAGE_LENGTH} characters)."}), 400)

    model_key = str(data.get("model", "rf"))
    if model_key not in ("rf", "lr"):
        model_key = "rf"

    llm_endpoint = str(data.get("llm_endpoint", "")).strip()
    llm_model = str(data.get("llm_model", "")).strip()
    if llm_endpoint:
        ok_url, url_err = validate_llm_endpoint(llm_endpoint)
        if not ok_url:
            return None, (jsonify({"error": url_err}), 400)

    reg, reg_err = _require_registry()
    if reg_err is not None:
        return None, reg_err
    conversation_id = data.get("conversation_id")
    regenerate = bool(data.get("regenerate", False))
    analysis_context = str(data.get("analysis_context", "")).strip()[:1200]

    user_id, guest_key = _owner_identity()

    # Load user preferences & ONLY user-approved memories
    ai_personality = "empathetic"
    memory_summary = ""
    relevant_memories: list[dict] = []
    store_sensitive = True
    if user_id is not None:
        prefs = getattr(g, "user_preferences", None) or get_user_preferences(user_id)
        ai_personality = prefs["ai_personality"]
        store_sensitive = bool(prefs["settings"].get("store_sensitive_chat_details", True))
        if not llm_endpoint:
            llm_endpoint = prefs["settings"].get("llm_endpoint", "")
        if not llm_model:
            llm_model = prefs["settings"].get("llm_model", "")
        memory_summary = get_user_memory(user_id)["memory_summary"]
        approved_mems = get_approved_memories(user_id)
        relevant_memories = retrieve_relevant_memories(message, approved_mems, memory_summary)

    # Validate or create conversation owned strictly by caller
    if conversation_id is not None:
        try:
            conv_id_int = int(conversation_id)
        except (TypeError, ValueError):
            return None, (jsonify({"error": "Invalid conversation_id."}), 400)
        conv = get_conversation(conv_id_int, user_id=user_id, guest_key=guest_key)
        if conv is None:
            return None, (jsonify({"error": "Conversation not found."}), 404)
    else:
        conv = create_conversation(
            user_id=user_id,
            guest_key=guest_key,
            title=_make_title(message),
        )

    # Safety screening BEFORE calling any AI model
    safety = screen_input(message)

    # Local ML stage classification (suppressed for crisis/immediate-danger messages!)
    emotion_report = None
    if safety.is_crisis:
        prediction = {
            "stage": "crisis_support",
            "confidence": None,
            "probabilities": None,
            "model_used": "Safety Support Guard",
            "crisis_detected": True,
            "suppress_numeric_score": True,
        }
    else:
        prediction = predict_chat_stage(message, model_key, reg)
        try:
            emotion_report = analyze_text(
                message, reg, model_key=model_key, safety=safety, distress=prediction
            )
        except Exception:
            emotion_report = None

    # Load full conversation history from SQLite BEFORE persisting current turn
    existing_msgs = get_conversation_messages(conv["id"])
    if regenerate and existing_msgs and existing_msgs[-1]["role"] == "assistant":
        delete_last_assistant_message(conv["id"])
        existing_msgs = existing_msgs[:-1]
    full_history = [
        {"role": m["role"], "content": m["content"]}
        for m in existing_msgs
    ]
    recent_history = full_history[-20:]

    # Language & Hinglish context analysis (preserves original message untouched!)
    user_language = detect_language(message)
    hinglish_info = None if safety.is_crisis else analyze_hinglish_context(message)
    understanding = None if safety.is_crisis else understand_emotions(message, history=recent_history)
    emotion_analysis = analyze_emotion(
        message,
        conversation_context=recent_history,
        safety=safety,
        hinglish_info=hinglish_info,
    )
    checkin = build_friendly_checkin(
        prediction=prediction,
        safety_level=safety.level,
        crisis=safety.is_crisis,
        is_imminent=safety.is_imminent,
        is_clarify=safety.is_clarify,
        emotion_report=emotion_report,
        understanding=understanding,
        hinglish_info=hinglish_info,
        user_text=message,
    )
    # Never surface "Unclear" when our dedicated multilingual analyzer clearly identifies emotion!
    if (
        not safety.is_crisis
        and not safety.is_clarify
        and not emotion_analysis.get("is_uncertain")
        and str(checkin.get("emotion", "")).lower().startswith("unclear")
        and emotion_analysis.get("primary_emotion") not in (None, "Neutral", "Unclear")
    ):
        prim_e = emotion_analysis["primary_emotion"]
        sec_e = emotion_analysis.get("secondary_emotions") or []
        combo = f"{prim_e} and {sec_e[0]}" if sec_e else prim_e
        checkin["emotion"] = combo
        checkin["feeling"] = combo
        checkin["state_label"] = prim_e
        checkin["intensity"] = emotion_analysis["intensity"]
        checkin["summary"] = emotion_analysis["emotional_context"]
        checkin["meaning"] = prim_e
        checkin["details"]["main_emotion"] = prim_e
        checkin["details"]["other_emotions"] = sec_e
        checkin["details"]["estimated_intensity"] = emotion_analysis["intensity"]

    user_msg_record = None
    if not regenerate:
        user_msg_record = save_chat_message(
            conversation_id=conv["id"],
            user_id=user_id,
            role="user",
            content=message,
        )
        # Avoid storing raw crisis text or unwanted sensitive details in analyses
        if safety.is_crisis:
            analysis_text = "[sensitive text not retained]"
        elif not store_sensitive:
            analysis_text = "[sensitive chat wording omitted per privacy setting]"
        else:
            analysis_text = message
        analysis_report = (
            "Immediate support resources shown (numeric scoring suppressed)."
            if safety.is_crisis
            else f"Emotional reflection: {checkin['state_label']} — {checkin['meaning']}"
        )
        save_analysis(
            user_id=user_id,
            source_type="chat",
            text=analysis_text,
            emotions={"stage": prediction["stage"], "safety_level": safety.level},
            scores={} if (safety.is_crisis or not store_sensitive) else (prediction["probabilities"] or {}),
            report=analysis_report,
            show_helpline=safety.is_crisis or safety.level == "elevated",
        )

    # Adaptive live learning (NEVER learns from crisis/clarify messages; respects user opt-out)
    chat_session_id = session.setdefault("chat_session_id", secrets.token_urlsafe(12))
    learning_enabled = False
    learned_state = None
    weak_signal = None
    adaptive_guidance = ""
    global_guidance = list_global_response_guidance(limit=3)
    if user_id is not None:
        learned_rec = get_learned_preferences(user_id)
        learning_enabled = bool(learned_rec["learning_enabled"])
        if learning_enabled and not (safety.is_crisis or safety.is_clarify):
            learned_state = learned_rec["state"]
            last_log = get_last_learning_log(user_id, conv["id"])
            weak_signal = detect_weak_reply_signal(
                message,
                prev_user_message=(last_log["user_message"] if last_log else None),
            )
            updated_state = apply_user_message_learning(
                learned_state,
                message,
                weak_signal=weak_signal,
                prev_style=(last_log["reply_style"] if last_log else None),
            )
            if updated_state != learned_state:
                save_learned_preferences(user_id, updated_state)
                learned_state = updated_state
    style_hints = (
        resolve_effective_style(ai_personality, learned_state)
        if not (safety.is_crisis or safety.is_clarify)
        else {}
    )
    if not (safety.is_crisis or safety.is_clarify):
        adaptive_guidance = build_adaptive_guidance_text(learned_state, global_guidance)

    return {
        "user_id": user_id,
        "guest_key": guest_key,
        "language": user_language,
        "session_id": chat_session_id,
        "learning_enabled": learning_enabled,
        "weak_signal": weak_signal,
        "adaptive_guidance": adaptive_guidance,
        "style_hints": style_hints,
        "conversation": conv,
        "message": message,
        "full_history": full_history,
        "recent_history": recent_history,
        "safety": safety,
        "prediction": prediction,
        "checkin": checkin,
        "emotion_analysis": emotion_analysis,
        "ai_personality": ai_personality,
        "memory_summary": memory_summary,
        "relevant_memories": relevant_memories,
        "llm_endpoint": llm_endpoint,
        "llm_model": llm_model,
        "analysis_context": analysis_context,
        "user_message": user_msg_record,
    }, None


# --- Emotion & Distress Analyzer ---

@api_bp.route("/analyze", methods=["POST"])
def api_analyze():
    """Run the dual-branch Emotion + Distress analyzer and persist the report."""
    rl = _check_api_rate_limit("analyze")
    if rl is not None:
        return rl
    reg, reg_err = _require_registry()
    if reg_err is not None:
        return reg_err

    data = _json_dict()
    raw_text = data.get("text")
    if not isinstance(raw_text, str):
        return jsonify({"error": "Text must be a string."}), 400
    text = raw_text.strip()
    model_key = str(data.get("model", "rf"))
    if model_key not in ("rf", "lr"):
        model_key = "rf"

    if not text:
        return jsonify({"error": "Please enter some text to analyze."}), 400
    if len(text) > MAX_MESSAGE_LENGTH:
        return jsonify({"error": f"Text is too long (max {MAX_MESSAGE_LENGTH} characters)."}), 400

    report = analyze_text(text, reg, model_key=model_key)
    report["structured_emotion"] = analyze_emotion(text)
    user_id, _guest_key = _owner_identity()
    save_text = bool(data.get("save_text", True))
    should_redact = (not save_text) or report["safety"]["is_crisis"]

    analysis_id = save_analysis(
        user_id=user_id,
        source_type="chat",
        text="[sensitive text not retained]" if should_redact else text,
        emotions=report["emotions"],
        scores={
            "kind": "analyzer",
            "dominant_emotion": report["dominant_emotion"],
            "intensity": report["intensity"],
            "distress": report["distress"],
            "stress_indicators": report["stress_indicators"],
            "positive_indicators": report["positive_indicators"],
            "emotion_backend": report["emotion_backend"],
        },
        report=report["mood_summary"],
        show_helpline=report["safety"]["is_crisis"] or report["safety"]["level"] == "elevated",
    )
    report["id"] = analysis_id
    return jsonify(report)


@api_bp.route("/analyses/compare", methods=["GET"])
def api_analyses_compare():
    """Aggregate emotion analyses across days for trend comparison."""
    if g.user is None:
        return jsonify({"authenticated": False, "daily": [], "recent": []})

    rows = get_user_analyses(g.user["id"], source_type="chat", limit=200)
    analyzer_rows = [
        r for r in rows
        if isinstance(r.get("emotions"), dict) and any(k in r["emotions"] for k in EMOTION_ORDER)
    ]

    by_day: dict[str, list[dict]] = {}
    for row in analyzer_rows:
        day = str(row.get("created_at", ""))[:10]
        if day:
            by_day.setdefault(day, []).append(row)

    daily = []
    for day in sorted(by_day.keys())[-14:]:
        entries = by_day[day]
        n = len(entries)
        avgs = {
            emo: round(sum(float(e["emotions"].get(emo, 0)) for e in entries) / n, 1)
            for emo in EMOTION_ORDER
        }
        dominant = max(EMOTION_ORDER, key=lambda e: avgs[e])
        daily.append({"date": day, "count": n, "emotions": avgs, "dominant": dominant})

    recent = [
        {
            "id": r["id"],
            "date": str(r.get("created_at", ""))[:16],
            "preview": (r.get("text") or "")[:90],
            "emotions": r["emotions"],
            "dominant": max(EMOTION_ORDER, key=lambda e: float(r["emotions"].get(e, 0))),
            "intensity": (r.get("scores") or {}).get("intensity", {}),
            "report": r.get("report", ""),
        }
        for r in analyzer_rows[:12]
    ]
    return jsonify({"authenticated": True, "daily": daily, "recent": recent})


# --- Engine Status & Prompt Preview ---

@api_bp.route("/engine/status")
def api_engine_status():
    """Check whether an allowlisted local Ollama / OpenAI-compatible server is reachable."""
    endpoint = str(request.args.get("endpoint", "")).strip()
    if not endpoint and g.user is not None:
        endpoint = get_user_preferences(g.user["id"])["settings"].get("llm_endpoint", "")
    if endpoint:
        ok_url, url_err = validate_llm_endpoint(endpoint)
        if not ok_url:
            return jsonify({"available": False, "blocked": True, "error": url_err, "message": url_err}), 400
    return jsonify(check_local_llm(endpoint))


@api_bp.route("/system-prompt")
def api_system_prompt():
    """Return the active system prompt template for transparency."""
    ai_personality = "empathetic"
    memory_summary = ""
    if g.user is not None:
        ai_personality = get_user_preferences(g.user["id"])["ai_personality"]
        memory_summary = get_user_memory(g.user["id"])["memory_summary"]
    return jsonify({
        "ai_personality": ai_personality,
        "system_prompt": build_system_prompt(
            stage="mild",
            ai_personality=ai_personality,
            memory_summary=memory_summary,
        ),
    })


# --- Questions & Metrics ---

@api_bp.route("/questions")
def api_questions():
    reg, reg_err = _require_registry()
    if reg_err is not None:
        return reg_err
    return jsonify(get_dass_questions_payload(reg))


@api_bp.route("/metrics")
def api_metrics():
    reg, reg_err = _require_registry()
    if reg_err is not None:
        return reg_err
    return jsonify(reg.metrics)


def _session_auth_error():
    """Return 401 when an authenticated page/session expired so frontend never hits misleading 404s."""
    if getattr(g, "session_expired", False) or (
        g.user is None and request.headers.get("X-Authenticated-Client") == "1"
    ):
        return (
            jsonify(
                {
                    "error": "Your session expired due to inactivity. Please sign in again.",
                    "auth_required": True,
                }
            ),
            401,
        )
    return None


@api_bp.route("/session", methods=["GET"])
def api_session_status():
    return jsonify(
        {
            "authenticated": g.user is not None,
            "expired": bool(getattr(g, "session_expired", False)),
        }
    )


# --- Conversations ---

@api_bp.route("/conversations", methods=["GET"])
def api_list_conversations():
    if (err := _session_auth_error()) is not None:
        return err
    user_id, guest_key = _owner_identity()
    return jsonify({"conversations": list_conversations(user_id=user_id, guest_key=guest_key)})


@api_bp.route("/conversations", methods=["POST"])
def api_create_conversation():
    if (err := _session_auth_error()) is not None:
        return err
    user_id, guest_key = _owner_identity()
    data = _json_dict()
    title = str(data.get("title", "New conversation")).strip() or "New conversation"
    conv = create_conversation(user_id=user_id, guest_key=guest_key, title=title)
    return jsonify({"conversation": conv}), 201


@api_bp.route("/conversations", methods=["DELETE"])
def api_delete_all_conversations():
    if (err := _session_auth_error()) is not None:
        return err
    user_id, guest_key = _owner_identity()
    removed = delete_all_conversations(user_id=user_id, guest_key=guest_key)
    return jsonify({"deleted": True, "count": removed})


@api_bp.route("/conversations/<int:conversation_id>", methods=["GET"])
def api_get_conversation(conversation_id: int):
    if (err := _session_auth_error()) is not None:
        return err
    user_id, guest_key = _owner_identity()
    conv = get_conversation(conversation_id, user_id=user_id, guest_key=guest_key)
    if conv is None:
        return jsonify({"error": "Conversation not found."}), 404
    messages = get_conversation_messages(conversation_id)
    reg = _registry()
    last_user_text = ""
    prior_history: list[dict] = []
    for m in messages:
        if m.get("role") == "user":
            last_user_text = str(m.get("content") or "")
            prior_history.append({"role": "user", "content": last_user_text})
        elif m.get("role") == "assistant" and m.get("prediction"):
            pred = m["prediction"]
            is_c = bool(pred.get("crisis_detected"))
            emo_rep = None
            und = None
            if not is_c and last_user_text:
                und = understand_emotions(last_user_text, history=prior_history[:-1])
                hl_rep = analyze_hinglish_context(last_user_text)
                if reg is not None:
                    try:
                        emo_rep = analyze_text(last_user_text, reg, model_key="rf", distress=pred)
                    except Exception:
                        emo_rep = None
            else:
                hl_rep = None
            m["checkin"] = build_friendly_checkin(
                prediction=pred,
                safety_level="crisis" if is_c else "safe",
                crisis=is_c,
                emotion_report=emo_rep,
                understanding=und,
                hinglish_info=hl_rep,
                user_text=last_user_text,
            )
    return jsonify({"conversation": conv, "messages": messages})


@api_bp.route("/conversations/<int:conversation_id>", methods=["PATCH"])
def api_rename_conversation(conversation_id: int):
    if (err := _session_auth_error()) is not None:
        return err
    user_id, guest_key = _owner_identity()
    data = _json_dict()
    title = str(data.get("title", "")).strip()
    if not title:
        return jsonify({"error": "Title cannot be empty."}), 400
    conv = rename_conversation(conversation_id, title, user_id=user_id, guest_key=guest_key)
    if conv is None:
        return jsonify({"error": "Conversation not found."}), 404
    return jsonify({"conversation": conv})


@api_bp.route("/conversations/<int:conversation_id>", methods=["DELETE"])
def api_delete_conversation(conversation_id: int):
    if (err := _session_auth_error()) is not None:
        return err
    user_id, guest_key = _owner_identity()
    if not delete_conversation(conversation_id, user_id=user_id, guest_key=guest_key):
        return jsonify({"error": "Conversation not found."}), 404
    return jsonify({"deleted": True, "id": conversation_id})


# --- Chat (Non-streaming & SSE Streaming) ---

@api_bp.route("/chat/stream", methods=["POST"])
def api_chat_stream():
    """Stream AI responses over Server-Sent Events (SSE) using the full hybrid pipeline."""
    data = _json_dict()
    ctx, err = _prepare_chat_pipeline(data)
    if err is not None:
        return err

    conv = ctx["conversation"]
    prediction = ctx["prediction"]
    safety = ctx["safety"]
    delay_seconds = 0.0 if current_app.config.get("TESTING") else 0.022

    def event_stream():
        engine_used = "hybrid_builtin"
        collected: list[str] = []
        completed = False

        rag_sources: list[dict] = []
        turn_result: dict | None = None
        if not ctx["llm_endpoint"] or safety.is_crisis or safety.is_clarify or safety.is_medication_request:
            allow_qwen3 = (not current_app.config.get("TESTING")) or bool(current_app.config.get("USE_LOCAL_QWEN3", False))
            turn_result = run_conversational_turn(
                user_msg=ctx["message"],
                history=ctx["full_history"],
                stage=prediction["stage"],
                confidence=prediction["confidence"],
                safety=safety,
                emotion_analysis=ctx["emotion_analysis"],
                ai_personality=ctx["ai_personality"],
                memory_summary=ctx["memory_summary"],
                relevant_memories=ctx["relevant_memories"],
                analysis_context=ctx["analysis_context"],
                adaptive_guidance=ctx["adaptive_guidance"],
                style_hints=ctx["style_hints"],
                allow_local_qwen3=allow_qwen3,
                conversation=conv,
                registry=_registry(),
            )
            rag_sources = turn_result.get("rag_sources", [])

        yield _sse_event(
            "meta",
            {
                "conversation": conv,
                "prediction": prediction,
                "checkin": ctx["checkin"],
                "emotion_analysis": ctx["emotion_analysis"],
                "rag_sources": rag_sources,
                "safety": safety.to_dict(),
                "memories_used": len(ctx["relevant_memories"]),
                "user_message": ctx["user_message"],
            },
        )

        try:
            if turn_result is not None:
                engine_used = turn_result["engine"]
                yield _sse_event("engine", {"engine": engine_used})
                for chunk in stream_reply_chunks(turn_result["reply"], delay_seconds=delay_seconds):
                    collected.append(chunk)
                    yield _sse_event("token", {"delta": chunk})
            else:
                for evt_type, val in generate_stream(
                    endpoint=ctx["llm_endpoint"],
                    model_name=ctx["llm_model"],
                    history=ctx["recent_history"],
                    user_msg=ctx["message"],
                    stage=prediction["stage"],
                    confidence=prediction["confidence"],
                    safety=safety,
                    ai_personality=ctx["ai_personality"],
                    memory_summary=ctx["memory_summary"],
                    relevant_memories=ctx["relevant_memories"],
                    analysis_context=ctx["analysis_context"],
                    adaptive_guidance=ctx["adaptive_guidance"],
                    style_hints=ctx["style_hints"],
                    delay_seconds=delay_seconds,
                ):
                    if evt_type == "engine":
                        engine_used = val
                        yield _sse_event("engine", {"engine": engine_used})
                    elif evt_type == "token":
                        collected.append(val)
                        yield _sse_event("token", {"delta": val})
            completed = True
        finally:
            raw_text = "".join(collected).strip()
            if raw_text:
                final_text = sanitize_output(raw_text)
                assistant_msg = save_chat_message(
                    conversation_id=conv["id"],
                    user_id=ctx["user_id"],
                    role="assistant",
                    content=final_text,
                    predicted_stage=prediction["stage"],
                    confidence=prediction["confidence"],
                    probabilities=prediction["probabilities"],
                    model_used=prediction["model_used"],
                    crisis_detected=safety.is_crisis,
                    llm_used=(engine_used in ("ollama_local", "qwen3_lora_local")),
                )
                if (
                    ctx["user_id"] is not None
                    and ctx["learning_enabled"]
                    and not (safety.is_crisis or safety.is_clarify)
                ):
                    log_chat_learning_exchange(
                        user_id=ctx["user_id"],
                        session_id=ctx["session_id"],
                        conversation_id=conv["id"],
                        assistant_message_id=assistant_msg["id"],
                        user_message=ctx["message"],
                        assistant_reply=final_text,
                        reply_style=classify_reply_style(final_text),
                        weak_signal=ctx["weak_signal"],
                        is_crisis_excluded=False,
                    )
                refreshed = get_conversation(
                    conv["id"],
                    user_id=ctx["user_id"],
                    guest_key=ctx["guest_key"],
                )
                if completed:
                    yield _sse_event(
                        "done",
                        {
                            "reply": final_text,
                            "engine": engine_used,
                            "user_need": (turn_result or {}).get("user_need"),
                            "conversation_insight": (turn_result or {}).get("conversation_insight"),
                            "llm_used": (engine_used in ("ollama_local", "qwen3_lora_local")),
                            "safety": safety.to_dict(),
                            "conversation": refreshed,
                            "assistant_message": assistant_msg,
                        },
                    )

    headers = {
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return Response(
        stream_with_context(event_stream()),
        mimetype="text/event-stream",
        headers=headers,
    )


@api_bp.route("/chat", methods=["POST"])
def api_chat():
    """Non-streaming JSON chat endpoint sharing the same hybrid AI pipeline."""
    data = _json_dict()
    ctx, err = _prepare_chat_pipeline(data)
    if err is not None:
        return err

    conv = ctx["conversation"]
    prediction = ctx["prediction"]
    safety = ctx["safety"]

    allow_qwen3 = (not current_app.config.get("TESTING")) or bool(current_app.config.get("USE_LOCAL_QWEN3", False))
    turn = run_conversational_turn(
        user_msg=ctx["message"],
        history=ctx["full_history"],
        stage=prediction["stage"],
        confidence=prediction["confidence"],
        safety=safety,
        emotion_analysis=ctx["emotion_analysis"],
        ai_personality=ctx["ai_personality"],
        memory_summary=ctx["memory_summary"],
        relevant_memories=ctx["relevant_memories"],
        analysis_context=ctx["analysis_context"],
        adaptive_guidance=ctx["adaptive_guidance"],
        style_hints=ctx["style_hints"],
        llm_endpoint=ctx["llm_endpoint"],
        llm_model=ctx["llm_model"],
        allow_local_qwen3=allow_qwen3,
        conversation=conv,
        registry=_registry(),
    )
    reply = sanitize_output(turn["reply"])
    engine_used = turn["engine"]
    assistant_msg_record = save_chat_message(
        conversation_id=conv["id"],
        user_id=ctx["user_id"],
        role="assistant",
        content=reply,
        predicted_stage=prediction["stage"],
        confidence=prediction["confidence"],
        probabilities=prediction["probabilities"],
        model_used=prediction["model_used"],
        crisis_detected=safety.is_crisis,
        llm_used=(engine_used in ("ollama_local", "qwen3_lora_local")),
    )
    if (
        ctx["user_id"] is not None
        and ctx["learning_enabled"]
        and not (safety.is_crisis or safety.is_clarify)
    ):
        log_chat_learning_exchange(
            user_id=ctx["user_id"],
            session_id=ctx["session_id"],
            conversation_id=conv["id"],
            assistant_message_id=assistant_msg_record["id"],
            user_message=ctx["message"],
            assistant_reply=reply,
            reply_style=classify_reply_style(reply),
            weak_signal=ctx["weak_signal"],
            is_crisis_excluded=False,
        )
    refreshed_conv = get_conversation(
        conv["id"],
        user_id=ctx["user_id"],
        guest_key=ctx["guest_key"],
    )

    return jsonify({
        "reply": reply,
        "language": ctx["language"],
        "prediction": prediction,
        "checkin": ctx["checkin"],
        "emotion_analysis": ctx["emotion_analysis"],
        "rag_sources": turn.get("rag_sources", []),
        "user_need": turn.get("user_need"),
        "conversation_insight": turn.get("conversation_insight"),
        "safety": safety.to_dict(),
        "engine": engine_used,
        "memories_used": len(ctx["relevant_memories"]),
        "llm_used": (engine_used == "ollama_local"),
        "conversation": refreshed_conv,
        "user_message": ctx["user_message"],
        "assistant_message": assistant_msg_record,
    })


# --- DASS-21 & History ---

@api_bp.route("/assess", methods=["POST"])
def api_assess():
    reg, reg_err = _require_registry()
    if reg_err is not None:
        return reg_err
    data = _json_dict()
    answers = data.get("answers", {})
    try:
        payload = predict_dass(answers, reg)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    user_id, _guest_key = _owner_identity()
    save_assessment(
        user_id=user_id,
        answers=answers,
        results=payload["results"],
        show_helpline=payload["show_helpline"],
    )
    return jsonify(payload)


@api_bp.route("/history")
def api_history():
    if g.user is None:
        return jsonify({"messages": [], "assessments": [], "authenticated": False})
    return jsonify({
        "authenticated": True,
        "messages": get_recent_messages(g.user["id"]),
        "assessments": get_recent_assessments(g.user["id"]),
    })


# --- Authenticated Account Data Endpoints ---

@api_bp.route("/preferences", methods=["GET", "PUT"])
def api_preferences():
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    if request.method == "PUT":
        data = _json_dict()
        settings = data.get("settings") if isinstance(data.get("settings"), dict) else None
        if settings and settings.get("llm_endpoint"):
            endpoint = str(settings["llm_endpoint"]).strip()
            ok_url, url_err = validate_llm_endpoint(endpoint)
            if not ok_url:
                return jsonify({"error": url_err}), 400
            settings = {**settings, "llm_endpoint": endpoint}
        prefs = save_user_preferences(
            g.user["id"],
            ai_personality=data.get("ai_personality"),
            theme=data.get("theme"),
            settings=settings,
        )
        return jsonify({"preferences": prefs})
    return jsonify({"preferences": get_user_preferences(g.user["id"])})


@api_bp.route("/memory", methods=["GET", "PUT"])
def api_memory():
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    if request.method == "PUT":
        data = _json_dict()
        return jsonify({"memory": save_user_memory(g.user["id"], str(data.get("memory_summary", "")))})
    return jsonify({"memory": get_user_memory(g.user["id"])})


@api_bp.route("/analyses", methods=["GET", "DELETE"])
def api_analyses():
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    if request.method == "DELETE":
        removed = delete_all_analyses(g.user["id"])
        return jsonify({"deleted": True, "count": removed})
    return jsonify({"analyses": get_user_analyses(g.user["id"], source_type=request.args.get("source_type"))})


@api_bp.route("/analyses/<int:analysis_id>", methods=["DELETE"])
def api_delete_analysis(analysis_id: int):
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    if not delete_analysis(analysis_id, g.user["id"]):
        return jsonify({"error": "Analysis record not found."}), 404
    return jsonify({"deleted": True, "id": analysis_id})


@api_bp.route("/mood-logs", methods=["GET", "POST"])
def api_mood_logs():
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    if request.method == "POST":
        data = _json_dict()
        mood = str(data.get("mood", "")).strip()
        if not mood:
            return jsonify({"error": "Mood cannot be empty."}), 400
        entry = create_mood_log(
            user_id=g.user["id"],
            mood=mood,
            note=str(data.get("note", "")),
            log_date=data.get("log_date") or None,
        )
        return jsonify({"mood_log": entry}), 201
    return jsonify({"mood_logs": list_mood_logs(g.user["id"])})


@api_bp.route("/mood-logs/<int:log_id>", methods=["DELETE"])
def api_delete_mood_log(log_id: int):
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    if not delete_mood_log(log_id, g.user["id"]):
        return jsonify({"error": "Mood log not found."}), 404
    return jsonify({"deleted": True, "id": log_id})


# --- Personal Dashboard, Journal & Self-Care ---

@api_bp.route("/personal-dashboard", methods=["GET"])
def api_personal_dashboard():
    """Return qualitative trends, mood history, journal, self-care, reports, and recent chats."""
    user_id, guest_key = _owner_identity()
    recent_convs = list_conversations(user_id=user_id, guest_key=guest_key, limit=6)

    if g.user is None:
        empty = build_personal_dashboard_insights(
            mood_logs=[],
            analyses=[],
            journal_entries=[],
            self_care_logs=[],
        )
        return jsonify({
            "authenticated": False,
            **empty,
            "recent_conversations": recent_convs,
            "recent_analyses": [],
            "journal_entries": [],
            "self_care_logs": [],
        })

    uid = g.user["id"]
    mood_logs = list_mood_logs(uid, limit=40)
    analyses = get_user_analyses(uid, limit=120)
    journal_entries = list_journal_entries(uid, limit=12)
    self_care_logs = list_self_care_logs(uid, limit=60)

    insights = build_personal_dashboard_insights(
        mood_logs=mood_logs,
        analyses=analyses,
        journal_entries=journal_entries,
        self_care_logs=self_care_logs,
    )

    recent_analyses = [
        {
            "id": a["id"],
            "source_type": a["source_type"],
            "date": str(a.get("created_at", ""))[:16],
            "report": a.get("report", ""),
            "preview": (a.get("text") or "")[:90],
            "emotions": a.get("emotions") or {},
            "show_helpline": bool(a.get("show_helpline")),
        }
        for a in analyses[:8]
    ]

    return jsonify({
        "authenticated": True,
        "user_name": g.user["name"],
        **insights,
        "recent_conversations": recent_convs,
        "recent_analyses": recent_analyses,
        "journal_entries": journal_entries,
        "self_care_logs": self_care_logs,
    })


@api_bp.route("/journal", methods=["GET", "POST"])
def api_journal():
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    if request.method == "POST":
        data = _json_dict()
        content = str(data.get("content", "")).strip()
        if not content:
            return jsonify({"error": "Journal entry cannot be empty."}), 400
        entry = create_journal_entry(
            user_id=g.user["id"],
            title=str(data.get("title", "Daily reflection")),
            content=content,
            mood=str(data.get("mood", "")),
            entry_date=data.get("entry_date") or None,
        )
        return jsonify({"entry": entry}), 201
    return jsonify({"entries": list_journal_entries(g.user["id"])})


@api_bp.route("/journal/<int:entry_id>", methods=["PATCH", "DELETE"])
def api_manage_journal(entry_id: int):
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    if request.method == "DELETE":
        if not delete_journal_entry(entry_id, g.user["id"]):
            return jsonify({"error": "Journal entry not found."}), 404
        return jsonify({"deleted": True, "id": entry_id})
    data = _json_dict()
    updated = update_journal_entry(
        entry_id,
        g.user["id"],
        title=str(data["title"]) if "title" in data and data["title"] is not None else None,
        content=str(data["content"]) if "content" in data and data["content"] is not None else None,
        mood=str(data["mood"]) if "mood" in data and data["mood"] is not None else None,
    )
    if updated is None:
        return jsonify({"error": "Journal entry not found or empty content."}), 404
    return jsonify({"entry": updated})


@api_bp.route("/self-care", methods=["GET", "POST"])
def api_self_care():
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    if request.method == "POST":
        data = _json_dict()
        activity = str(data.get("activity", "")).strip()
        if not activity:
            return jsonify({"error": "Activity name cannot be empty."}), 400
        log = log_self_care_activity(
            user_id=g.user["id"],
            activity=activity,
            completed_date=data.get("completed_date") or None,
        )
        return jsonify({"self_care_log": log}), 201
    return jsonify({"self_care_logs": list_self_care_logs(g.user["id"])})


@api_bp.route("/self-care/<int:log_id>", methods=["DELETE"])
def api_delete_self_care(log_id: int):
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    if not delete_self_care_log(log_id, g.user["id"]):
        return jsonify({"error": "Self-care log not found."}), 404
    return jsonify({"deleted": True, "id": log_id})


# --- Personalized AI Memory (3 tiers + mandatory review for AI summaries) ---

@api_bp.route("/memories", methods=["GET", "POST"])
def api_memories():
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    uid = g.user["id"]

    if request.method == "POST":
        data = _json_dict()
        summary = str(data.get("summary", "")).strip()
        if not summary:
            return jsonify({"error": "Memory summary cannot be empty."}), 400
        raw_tags = data.get("topic_tags", [])
        if isinstance(raw_tags, str):
            tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        else:
            tags = [str(t).strip() for t in raw_tags if str(t).strip()]
        # User-written memories are explicitly authored & approved by the user
        mem = create_conversation_memory(
            user_id=uid,
            summary=summary,
            topic_tags=tags,
            status="approved",
            source="user",
        )
        return jsonify({"memory": mem}), 201

    all_mems = list_conversation_memories(uid)
    pending = [m for m in all_mems if m["status"] == "pending_review"]
    approved = [m for m in all_mems if m["status"] == "approved"]
    prefs = get_user_preferences(uid)
    pref_mem = get_user_memory(uid)
    convs = list_conversations(user_id=uid, guest_key=None, limit=25)
    return jsonify({
        "pending_memories": pending,
        "approved_memories": approved,
        "preference_memory": pref_mem,
        "ai_personality": prefs["ai_personality"],
        "conversations": convs,
    })


@api_bp.route("/memories/summarize/<int:conversation_id>", methods=["POST"])
def api_summarize_conversation_to_memory(conversation_id: int):
    """Generate an AI summary for user review (NEVER auto-approved)."""
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    uid = g.user["id"]

    conv = get_conversation(conversation_id, user_id=uid, guest_key=None)
    if conv is None:
        return jsonify({"error": "Conversation not found."}), 404

    msgs = get_conversation_messages(conversation_id)
    if not any(m["role"] == "user" for m in msgs):
        return jsonify({"error": "Conversation has no user messages to summarize."}), 400

    prefs = get_user_preferences(uid)
    summary, tags = summarize_conversation(msgs, ai_personality=prefs["ai_personality"])
    mem = upsert_pending_conversation_summary(
        user_id=uid,
        conversation_id=conversation_id,
        summary=summary,
        topic_tags=tags,
    )
    return jsonify({"memory": mem}), 201


@api_bp.route("/memories/<int:memory_id>", methods=["PATCH", "DELETE"])
def api_manage_memory(memory_id: int):
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    uid = g.user["id"]

    if request.method == "DELETE":
        if not delete_conversation_memory(memory_id, uid):
            return jsonify({"error": "Memory not found."}), 404
        return jsonify({"deleted": True, "id": memory_id})

    data = _json_dict()
    summary = data.get("summary")
    status = data.get("status")
    raw_tags = data.get("topic_tags")
    tags = None
    if isinstance(raw_tags, str):
        tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
    elif isinstance(raw_tags, list):
        tags = [str(t).strip() for t in raw_tags if str(t).strip()]

    updated = update_conversation_memory(
        memory_id,
        uid,
        summary=str(summary) if summary is not None else None,
        topic_tags=tags,
        status=str(status) if status is not None else None,
    )
    if updated is None:
        return jsonify({"error": "Memory not found or invalid update."}), 404
    return jsonify({"memory": updated})


# --- Live Adaptive Learning & Feedback Controls ---

@api_bp.route("/chat/feedback", methods=["POST"])
def api_chat_feedback():
    """Record thumbs up/down feedback on a signed-in user's non-crisis reply."""
    if g.user is None:
        return jsonify({"error": "Sign in to rate replies."}), 401
    data = _json_dict()
    rating = str(data.get("rating", "")).strip().lower()
    raw_msg_id = data.get("assistant_message_id")
    if rating not in ("up", "down"):
        return jsonify({"error": "Rating must be 'up' or 'down'."}), 400
    try:
        msg_id = int(raw_msg_id)
    except (TypeError, ValueError):
        return jsonify({"error": "Valid assistant_message_id is required."}), 400

    uid = g.user["id"]
    learned_rec = get_learned_preferences(uid)
    if not learned_rec["learning_enabled"]:
        return jsonify({"saved": False, "reason": "learning_disabled"}), 200

    updated_log = record_learning_feedback(
        user_id=uid,
        assistant_message_id=msg_id,
        rating=rating,
    )
    if updated_log is None:
        return jsonify({"error": "Eligible exchange not found (crisis exchanges are excluded)."}), 404

    next_state = apply_feedback_learning(
        learned_rec["state"],
        reply_style=updated_log["reply_style"],
        rating=rating,
    )
    saved_prefs = save_learned_preferences(uid, next_state)
    return jsonify({
        "saved": True,
        "rating": rating,
        "learned": saved_prefs,
    })


@api_bp.route("/learning", methods=["GET", "DELETE"])
def api_learning():
    """View or reset/delete everything Serene has learned for the signed-in user."""
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    uid = g.user["id"]
    if request.method == "DELETE":
        res = reset_user_learning(uid)
        return jsonify({"reset": True, **res})
    return jsonify({
        "learned": get_learned_preferences(uid),
        "logged_exchanges": count_user_learning_logs(uid),
        "global_guidance": list_global_response_guidance(limit=5),
        "last_job_run": get_latest_learning_job_run(),
    })


@api_bp.route("/learning/toggle", methods=["PUT"])
def api_learning_toggle():
    """Enable or disable live learning for the signed-in user."""
    if g.user is None:
        return jsonify({"error": "Authentication required."}), 401
    data = _json_dict()
    enabled = bool(data.get("learning_enabled", True))
    saved = set_learning_enabled(g.user["id"], enabled)
    return jsonify({"learned": saved})


# --- Private Mental Health Insights / Conversation Reports ---

@api_bp.route("/insights/conversations", methods=["GET"])
def api_insights_conversations():
    """List user's conversations annotated with saved private report IDs."""
    if g.user is None:
        return jsonify({"error": "Authentication required.", "auth_required": True}), 401
    uid = g.user["id"]
    convs = list_conversations(user_id=uid, guest_key=None, limit=50)
    reports = list_conversation_reports(uid, limit=100)
    report_by_conv = {r.get("conversation_id"): r["id"] for r in reports if r.get("conversation_id")}
    for c in convs:
        c["report_id"] = report_by_conv.get(c["id"])
    return jsonify({"conversations": convs, "reports": reports})


@api_bp.route("/insights/conversations/<int:conversation_id>/analyze", methods=["POST"])
def api_analyze_conversation_insight(conversation_id: int):
    """Analyze a full user-owned conversation and optionally save a private insights report."""
    if g.user is None:
        return jsonify({"error": "Authentication required.", "auth_required": True}), 401
    uid = g.user["id"]
    conv = get_conversation(conversation_id, user_id=uid, guest_key=None)
    if conv is None:
        return jsonify({"error": "Conversation not found."}), 404

    msgs = get_conversation_messages(conversation_id)
    data = _json_dict()
    prefs = getattr(g, "user_preferences", None) or get_user_preferences(uid)
    default_retain = bool(prefs["settings"].get("store_sensitive_chat_details", True))
    include_risk = bool(data.get("include_risk", False))
    retain_sensitive = bool(data.get("retain_sensitive", default_retain))
    save_report_flag = bool(data.get("save_report", True))
    user_notes = str(data.get("user_notes", "") or "")

    insight = analyze_full_conversation(
        conv,
        msgs,
        include_risk_assessment=include_risk,
        registry=_registry(),
        retain_sensitive=retain_sensitive,
    )
    saved = None
    if save_report_flag:
        saved = save_conversation_report(
            uid,
            insight,
            user_notes=user_notes,
            retain_sensitive=retain_sensitive,
        )
    return jsonify({"insight": insight, "report": saved})


@api_bp.route("/insights/reports", methods=["GET"])
def api_list_insight_reports():
    """Return all private Mental Health Insights reports owned strictly by g.user."""
    if g.user is None:
        return jsonify({"error": "Authentication required.", "auth_required": True}), 401
    return jsonify({"reports": list_conversation_reports(g.user["id"])})


@api_bp.route("/insights/reports/<int:report_id>", methods=["GET", "PATCH", "DELETE"])
def api_manage_insight_report(report_id: int):
    """View, update notes/risk assessment on, or delete one user-owned private report."""
    if g.user is None:
        return jsonify({"error": "Authentication required.", "auth_required": True}), 401
    uid = g.user["id"]
    report = get_conversation_report(report_id, uid)
    if report is None:
        return jsonify({"error": "Insight report not found."}), 404

    if request.method == "DELETE":
        delete_conversation_report(report_id, uid)
        return jsonify({"deleted": True, "id": report_id})

    if request.method == "GET":
        return jsonify({"report": report})

    data = _json_dict()
    user_notes = data.get("user_notes")
    retain_sensitive = data.get("retain_sensitive")
    next_risk = None
    if data.get("include_risk") and report.get("conversation_id"):
        conv = get_conversation(int(report["conversation_id"]), user_id=uid, guest_key=None)
        if conv is not None:
            msgs = get_conversation_messages(conv["id"])
            fresh = analyze_full_conversation(conv, msgs, include_risk_assessment=True, registry=_registry())
            next_risk = fresh.get("risk_assessment") or {}

    updated = update_conversation_report(
        report_id,
        uid,
        user_notes=str(user_notes) if user_notes is not None else None,
        risk_assessment=next_risk,
        retain_sensitive=bool(retain_sensitive) if retain_sensitive is not None else None,
    )
    return jsonify({"report": updated})
