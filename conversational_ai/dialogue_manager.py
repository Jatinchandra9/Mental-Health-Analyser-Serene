"""Unified 9-step Conversational Pipeline: Bounded Memory + Emotion + RAG + Qwen3-1.7B LoRA + Safety.

Step flow:
  1. Preserve original text + detect language & typos (`hinglish_normalizer`)
  2. Read isolated per-user conversation history & summarize older turns beyond 6 turns
  3. Run separate emotion + intensity classification (`analyze_emotion`)
  4. Safety screening (`screen_input`) — crisis & medication boundaries strictly override LLMs
  5. Identify immediate user need (`listening_only` | `context_followup` | `coping` | `casual`)
  6. Retrieve cited evidence-based RAG chunks when helpful (`rag_engine`)
  7. Generate empathetic, language-matched reply via singleton `Qwen/Qwen3-1.7B` LoRA (or Ollama / Context Hybrid)
  8. Sanitize output & attach safety boundaries
  9. Return structured payload to Flask API (`app/routes/api.py`)
"""

from __future__ import annotations

import os
import re
from typing import Any

from app.ai.conversation_insights import (
    analyze_full_conversation,
    extract_conversation_context_digest,
)
from app.ai.llm_client import call_local_llm, generate_empathetic_reply
from app.ai.memory_engine import build_memory_recall_question
from app.ai.prompts import PERSONALITY_MODES
from app.ai.safety import MEDICATION_REFUSAL_TEXT, get_safety_response, sanitize_output
from conversational_ai.datasets_pipeline import QWEN3_SYSTEM_PROMPT
from conversational_ai.inference import generate_mental_health_response, summarize_older_turns
from conversational_ai.rag_engine import retrieve_knowledge
from multilingual_ml.hinglish_normalizer import detect_language_detailed, normalize_hinglish_text
from multilingual_ml.predict_emotion import analyze_emotion

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_LOCALIZED_RAG_TIPS: dict[str, dict[str, str]] = {
    "cbt_reframing": {
        "hinglish": "*Ek chhota step:* Jo thought sabse zyada pareshaan kar raha hai use ek line mein likho aur dekho ki is waqt kya tumhare control mein hai.",
        "hindi": "*एक छोटा कदम:* जो विचार सबसे ज़्यादा परेशान कर रहा है उसे एक वाक्य में लिखें और देखें कि अभी आपके नियंत्रण में क्या है।",
    },
    "sleep_hygiene": {
        "hinglish": "*Neend ke liye chhoti tip:* Sone se pehle dimaag mein chal rahi 1-2 baatein paper par likh kar side rakh do aur screens door rakho.",
        "hindi": "*नींद के लिए छोटा उपाय:* सोने से पहले मन के विचार कागज़ पर लिखकर अलग रख दें और स्क्रीन से थोड़ा दूर रहें।",
    },
    "anxiety_coping": {
        "hinglish": "*5-4-3-2-1 Grounding:* Apne aas-paas 5 cheezein dekho, 4 cheezein chhoo kar mehsoos karo, aur 3 slow breaths lo.",
        "hindi": "*शांत होने का तरीका:* अपने आस-पास 5 चीज़ें देखें, 4 को महसूस करें, और 3 गहरी व धीमी साँसें लें।",
    },
    "behavioral_activation": {
        "hinglish": "*Chhoti shuruat:* Bade targets chhod kar bas ek 5-minute ka aasan kaam try karo — action se mood thoda move hota hai.",
        "hindi": "*छोटी शुरुआत:* बड़े काम के बजाय आज सिर्फ 5 मिनट का कोई एक आसान कदम चुनें।",
    },
    "academic_exam_stress": {
        "hinglish": "*Study tip:* Poora syllabus dekhne ke bajay sirf ek 20-minute ka focused block rakho aur 5 minute ka break lo.",
        "hindi": "*पढ़ाई का तरीका:* पूरा सिलेबस एक साथ देखने के बजाय सिर्फ 20 मिनट का एक छोटा लक्ष्य तय करें और फिर 5 मिनट रुकें।",
    },
}

_LISTENING_RE = re.compile(
    r"\b(just\s+listen|don'?t\s+give\s+advice|no\s+advice|don'?t\s+fix|just\s+vent|sirf\s+suno|advice\s+mat\s+do|solution\s+nahi)\b",
    re.I,
)

# Common CS / college subjects users mention across multi-turn exam conversations
_SUBJECT_RE = re.compile(
    r"\b(ADA|DSA|DBMS|OS|CN|OOP|ML|AI|Math|Maths|Physics|Chemistry|Biology|Calculus|Statistics|Algorithms|Compiler|COA)\b"
)


def extract_conversation_state(history: list[dict[str, Any]], current_msg: str) -> dict[str, Any]:
    """Extract already-answered exam subjects, stressors, and asked questions from recent turns."""
    prior_user_msgs = [str(m.get("content", "")) for m in (history or [])[-8:] if m.get("role") == "user"]
    prior_asst_msgs = [str(m.get("content", "")) for m in (history or [])[-6:] if m.get("role") == "assistant"]

    combined_prior = " ".join(prior_user_msgs)
    exam_in_history = bool(re.search(r"\b(exam|exams|padhai|paper|syllabus|test|viva)\b", combined_prior, re.I))
    asked_subject = any("which subject" in m.lower() or "kaun sa subject" in m.lower() for m in prior_asst_msgs)

    subj_match = _SUBJECT_RE.search(current_msg)
    mentioned_subject = subj_match.group(1) if subj_match else None
    if mentioned_subject is None:
        prev_m = _SUBJECT_RE.search(combined_prior)
        mentioned_subject = prev_m.group(1) if prev_m else None

    syllabus_incomplete = bool(
        re.search(r"\b(haven'?t\s+completed|not\s+completed|incomplete|baaki|pending|unfinished)\b", current_msg, re.I)
        and re.search(r"\bsyllabus\b", current_msg, re.I)
    )
    current_exam_cue = bool(
        subj_match
        or syllabus_incomplete
        or re.search(r"\b(exam|exams|syllabus|unit|units|topic|padhai|paper|is\s+wajah\s+se)\b", current_msg, re.I)
    )
    return {
        "exam_in_history": exam_in_history,
        "asked_subject": asked_subject,
        "subject": mentioned_subject if current_exam_cue else None,
        "syllabus_incomplete": syllabus_incomplete,
        "exam_continuation": bool(exam_in_history and (subj_match or syllabus_incomplete or current_exam_cue)),
    }


_INSIGHT_REQUEST_RE = re.compile(
    r"\b("
    r"(?:what\s+(?:is|'s)\s+my|check\s+my|show\s+my|give\s+me\s+my)\s+(?:mental\s+health\s+risk|mental\s+health\s+insights?|emotional\s+report|mental\s+state)"
    r"|analyze\s+(?:my|this)\s+(?:conversation|chat)"
    r"|mental\s+health\s+insights?"
    r"|conversation\s+report"
    r"|emotional\s+report"
    r"|is\s+chat\s+ka\s+(?:analysis|report)"
    r"|(?:mera|meri)\s+mental\s+health\s+(?:risk|condition|insights?|report|score)"
    r"|(?:check|show|tell|batao)\s+(?:my\s+)?mental\s+health\s+risk"
    r"|mera\s+risk\s+(?:kitna|kya)\s+hai"
    r"|mera\s+mental\s+state"
    r")\b|मेरी\s+(?:(?:पूरी\s+)?(?:बातचीत|चैट)\s+का\s+विश्लेषण|मानसिक\s+(?:स्थिति|स्वास्थ्य\s+जोखिम)|भावनात्मक\s+रिपोर्ट)",
    re.I,
)
_ENDING_RE = re.compile(
    r"^(?:thanks|thank\s+you|thx|shukriya|bye|good\s*night|gn|take\s+care|talk\s+later|see\s+you|chalta\s+hu|chalti\s+hu|ab\s+(?:sone|chalta|rakhta)\s+hu|feeling\s+better\s+now[,!\s]*(?:bye|thanks))[\s!,.?]*$"
    r"|^(?:ok|okay|alright|theek\s+hai)[,\s]+(?:thanks|thank\s+you|bye|good\s*night|see\s+you)[\s!,.?]*$",
    re.I,
)


def detect_user_need(user_msg: str, emotion_info: dict[str, Any], conv_state: dict[str, Any]) -> str:
    if emotion_info.get("safety_flag") in ("crisis", "imminent", "clarify"):
        return "crisis_safety"
    if _INSIGHT_REQUEST_RE.search(user_msg):
        return "insight_request"
    if _ENDING_RE.search(user_msg.strip()):
        return "ending_conversation"
    if _LISTENING_RE.search(user_msg):
        return "listening_only"
    if conv_state.get("exam_continuation") and emotion_info.get("primary_emotion") not in ("Loneliness", "Anger", "Grief", "Relationship"):
        return "context_followup"
    if re.match(r"^(hi|hello|hey|namaste|kya\s+haal)[\s!?.]*$", user_msg.strip(), re.I):
        return "casual"
    return "empathy_and_support"


def _format_chat_insight_response(insight: dict[str, Any], chat_lang: str) -> str:
    """Format an explicit user-requested conversation & risk insight safely without clinical diagnosis."""
    main_emos = insight.get("emotions", {}).get("main") or ["General reflection"]
    traj = insight.get("emotions", {}).get("trajectory") or ""
    stressors = insight.get("concerns", {}).get("stressors") or []
    risk = insight.get("risk_assessment") or {}
    est_label = risk.get("estimate_label") or "Text-based reflection summary"
    evidence = (risk.get("evidence_notes") or [""])[0]

    if chat_lang == "hindi":
        emo_str = ", ".join(main_emos)
        st_str = ", ".join(stressors) if stressors else "कोई स्पष्ट ट्रिगर नहीं"
        return (
            f"**आपकी बातचीत का सारांश और मानसिक स्वास्थ्य झलक:**\n\n"
            f"{insight.get('summary', '')}\n\n"
            f"- **मुख्य भावनाएँ:** {emo_str} (अनुमानित तीव्रता: {insight.get('estimated_intensity', 'Low')})\n"
            f"- **मुख्य चिंताएँ:** {st_str}\n"
            f"- **टेक्स्ट पैटर्न अनुमान:** {est_label}\n\n"
            f"यह केवल बातचीत के शब्दों पर आधारित एक **अनुमान** है, कोई मेडिकल जांच या निदान नहीं है। कम स्कोर का मतलब यह नहीं है कि अगर आप परेशान महसूस कर रहे हैं तो मदद की ज़रूरत नहीं है।\n\n"
            "आप अपनी निजी रिपोर्ट को विस्तार से देखने, नोट्स जोड़ने या डिलीट करने के लिए **Insights & Reports (`/reports`)** सेक्शन खोल सकते हैं।"
        )

    if chat_lang == "hinglish":
        emo_str = ", ".join(main_emos)
        st_str = ", ".join(stressors) if stressors else "everyday reflection"
        return (
            f"**Is chat ke Mental Health Insights aur summary:**\n\n"
            f"{insight.get('summary', '')}\n\n"
            f"- **Main emotions:** {emo_str} (Intensity: {insight.get('estimated_intensity', 'Low')})\n"
            f"- **Observed stressors:** {st_str}\n"
            f"- **Pattern estimate:** {est_label} — {evidence}\n\n"
            f"Yaad rakhna: yeh sirf conversation ke text patterns par ek estimate hai, clinical diagnosis nahi. "
            f"Agar estimate kam dikhe tab bhi aapki actual feelings sabse zyada matter karti hain.\n\n"
            "Poora private report save karne, review karne ya delete karne ke liye **Insights & Reports (`/reports`)** page khol sakte ho."
        )

    emo_str = ", ".join(main_emos)
    st_str = ", ".join(stressors) if stressors else "everyday reflection"
    return (
        f"**Here is a look at your Mental Health Insights from this conversation:**\n\n"
        f"{insight.get('summary', '')}\n\n"
        f"- **Main emotions expressed:** {emo_str} (estimated intensity: {insight.get('estimated_intensity', 'Low')})\n"
        f"- **Observed concerns & shifts:** {st_str}. {traj}\n"
        f"- **Text pattern estimate:** {est_label} — {evidence}\n\n"
        f"*Note:* This is a conservative pattern estimate based only on chat text, not a medical or clinical diagnosis or validated screening. "
        f"A lower text estimate never guarantees safety or means everything is fine if you still feel distressed.\n\n"
        "You can review, save notes to, or delete this report privately anytime in your **Mental Health Insights & Reports (`/reports`)** section."
    )


def _reply_matches_language(reply: str, expected_chat_lang: str) -> bool:
    """Verify generated LLM text matches the target language/script and has zero CJK corruption."""
    text = str(reply or "").strip()
    if not text or "\ufffd" in text or _CJK_RE.search(text):
        return False
    info = detect_language_detailed(text)
    if expected_chat_lang == "hindi":
        return info["devanagari_ratio"] >= 0.45
    if expected_chat_lang == "hinglish":
        return info["chat_language"] == "hinglish" and info["devanagari_ratio"] < 0.1
    return info["chat_language"] == "english"


def _apply_rag_note(base_reply: str, rag_docs: list[dict[str, Any]], chat_lang: str, need: str) -> str:
    """Gently weave cited RAG practical guidance in the exact detected user language."""
    if not rag_docs or need in ("listening_only", "casual", "crisis_safety"):
        return base_reply
    top = rag_docs[0]
    loc = _LOCALIZED_RAG_TIPS.get(str(top.get("id", "")))
    if chat_lang in ("hinglish", "hindi"):
        note = (loc or {}).get(chat_lang)
        if not note:
            return base_reply
        return f"{base_reply}\n\n{note}"
    tip_words = set(re.findall(r"[a-z]{5,}", top["practical_tip"].lower()))
    reply_words = set(re.findall(r"[a-z]{5,}", base_reply.lower()))
    if len(tip_words & reply_words) >= 3:
        return base_reply
    return f"{base_reply}\n\n*{top['title']} ({top['citation']}):* {top['practical_tip']}"


def _build_qwen3_system_context(
    *,
    ai_personality: str,
    memory_summary: str,
    relevant_memories: list[dict] | None,
    analysis_context: str,
    adaptive_guidance: str,
    need: str,
    conv_state: dict[str, Any] | None = None,
    context_digest: dict[str, Any] | None = None,
) -> str:
    """Build compact Qwen3 instruction block preserving personality, memory, analysis, and safety."""
    parts = [QWEN3_SYSTEM_PROMPT]
    style_desc = PERSONALITY_MODES.get(ai_personality, PERSONALITY_MODES["empathetic"])
    parts.append(f"Style preference: {style_desc}")
    if context_digest:
        digest_notes: list[str] = []
        if context_digest.get("suggestions_already_given"):
            digest_notes.append("Already suggested in this chat (do NOT repeat verbatim): " + ", ".join(context_digest["suggestions_already_given"][:3]))
        if context_digest.get("questions_already_asked"):
            digest_notes.append("Questions already asked: " + ", ".join(context_digest["questions_already_asked"]))
        if context_digest.get("suggestion_feedback") == "not_helpful":
            digest_notes.append("User noted earlier advice didn't help—empathize gently and adapt or offer pure listening.")
        elif context_digest.get("suggestion_feedback") == "helpful":
            digest_notes.append("User noted an earlier step helped—acknowledge the small win warmly.")
        if digest_notes:
            parts.append("Conversation continuity: " + " | ".join(digest_notes))
    if conv_state and conv_state.get("subject"):
        subj = conv_state["subject"]
        syl = " (and mentioned unfinished syllabus)" if conv_state.get("syllabus_incomplete") else ""
        parts.append(
            f"Active conversation anchor: User specifically mentioned subject {subj}{syl}. "
            f"Acknowledge {subj} and their syllabus directly; do not re-ask which subject."
        )
    if need == "listening_only":
        parts.append("Important for this turn: the user wants empathetic listening ONLY—do NOT offer advice or step-by-step plans.")
    if analysis_context and analysis_context.strip():
        parts.append(f"Emotion analysis shared by user (explain warmly as a reflection, not diagnosis): {analysis_context.strip()[:500]}")
    approved = [str(m["summary"]).strip() for m in (relevant_memories or []) if m.get("status") == "approved" and m.get("summary")]
    if not approved and memory_summary and memory_summary.strip():
        approved = [memory_summary.strip()]
    if approved:
        parts.append("Approved user context (treat gently without assuming): " + " | ".join(approved[:2]))
    if adaptive_guidance and adaptive_guidance.strip():
        parts.append(adaptive_guidance.strip()[:350])
    return "\n\n".join(parts)


def run_conversational_turn(
    *,
    user_msg: str,
    history: list[dict[str, Any]] | None = None,
    stage: str = "minimum",
    confidence: float | None = None,
    safety: Any = None,
    emotion_analysis: dict[str, Any] | None = None,
    ai_personality: str = "empathetic",
    memory_summary: str = "",
    relevant_memories: list[dict] | None = None,
    analysis_context: str = "",
    adaptive_guidance: str = "",
    style_hints: dict | None = None,
    llm_endpoint: str = "",
    llm_model: str = "",
    allow_local_qwen3: bool = True,
    conversation: dict[str, Any] | None = None,
    registry: Any = None,
) -> dict[str, Any]:
    """Execute the 9-step RAG + Emotion + Bounded Memory + Qwen3-1.7B + Safety pipeline."""
    full_history = list(history or [])
    older_summary, recent_history = summarize_older_turns(full_history, keep_recent=6)
    if emotion_analysis is None:
        emotion_analysis = analyze_emotion(user_msg, conversation_context=recent_history, safety=safety)

    chat_lang = emotion_analysis.get("chat_language", "english")

    # Step 4: Hard safety & clinical boundaries BEFORE any LLM generation
    if safety and (safety.is_crisis or safety.is_clarify):
        return {
            "reply": get_safety_response(safety, chat_lang),
            "engine": "safety_guard",
            "user_need": "crisis_safety",
            "rag_sources": [],
            "emotion_analysis": emotion_analysis,
        }
    if safety and safety.is_medication_request:
        return {
            "reply": MEDICATION_REFUSAL_TEXT,
            "engine": "safety_guard",
            "user_need": "medication_boundary",
            "rag_sources": [],
            "emotion_analysis": emotion_analysis,
        }

    conv_state = extract_conversation_state(recent_history, user_msg)
    need = detect_user_need(user_msg, emotion_analysis, conv_state)
    context_digest = extract_conversation_context_digest(full_history, user_msg)

    # Explicit user request for whole-conversation risk / emotional report / mental health insights
    if need == "insight_request":
        insight_msgs = list(full_history)
        if not insight_msgs or insight_msgs[-1].get("role") != "user" or insight_msgs[-1].get("content") != user_msg:
            insight_msgs.append({"role": "user", "content": user_msg})
        # Exclude the meta-question itself if earlier user messages exist so the insight summarizes what they discussed
        target_msgs = [m for m in insight_msgs[:-1]] if any(m.get("role") == "user" for m in insight_msgs[:-1]) else insight_msgs
        insight = analyze_full_conversation(
            conversation or {"title": "Current conversation"},
            target_msgs,
            include_risk_assessment=True,
            registry=registry,
        )
        return {
            "reply": sanitize_output(_format_chat_insight_response(insight, chat_lang)),
            "engine": "conversation_insights",
            "user_need": "insight_request",
            "conversation_insight": insight,
            "rag_sources": [],
            "emotion_analysis": emotion_analysis,
        }

    # Natural conversation wrap-up / goodbye
    if need == "ending_conversation":
        if chat_lang == "hindi":
            reply = "ध्यान रखिए अपना! जब भी बात करने का मन करे, मैं यहीं हूँ।"
        elif chat_lang == "hinglish":
            reply = "Bilkul yaar, take care! Jab bhi mann kare baat karne ya check-in karne aa jaana."
        else:
            reply = "Take good care of yourself—I'm right here whenever you feel like talking again."
        return {
            "reply": sanitize_output(reply),
            "engine": "hybrid_builtin",
            "user_need": "ending_conversation",
            "rag_sources": [],
            "emotion_analysis": emotion_analysis,
        }

    rag_docs = retrieve_knowledge(
        user_msg,
        history=recent_history,
        emotion_info=emotion_analysis,
        top_k=2,
    )

    rag_notes: list[str] = []
    if rag_docs and need not in ("listening_only", "casual"):
        rag_notes = [f"- {d['title']} ({d['citation']}): {d['practical_tip']}" for d in rag_docs]

    has_analysis_ctx = bool(analysis_context and analysis_context.strip())
    has_recall_q = bool(build_memory_recall_question(user_msg, relevant_memories or []))

    # Pure listening request ("don't give advice, just listen") matched cleanly per language
    if need == "listening_only" and not has_analysis_ctx:
        if chat_lang == "hindi":
            reply = "मैं यहीं हूँ और सिर्फ़ सुन रहा हूँ — अभी कोई सलाह या हल देने की ज़रूरत नहीं है। जो भी मन में चल रहा है, बिना किसी दबाव के बता सकते हैं।"
        elif chat_lang == "hinglish":
            reply = (
                "Main yahin hoon aur sirf sun raha hoon — koi advice ya solution dene ki zaroorat nahi hai. "
                "Jo bhi mann mein chal raha hai bina kisi pressure ke share kar sakte ho."
            )
        else:
            reply = "I'm right here listening—no advice, no fixing, no pressure. Take your time and share whatever feels heaviest right now."
        return {
            "reply": sanitize_output(reply),
            "engine": "hybrid_builtin",
            "user_need": need,
            "rag_sources": [],
            "emotion_analysis": emotion_analysis,
        }

    # Step 7a: Local Qwen3-1.7B LoRA handles English (plus Indic when SERENE_ALLOW_SMALL_LLM_INDIC=1), always gated by language fidelity
    allow_indic_llm = os.getenv("SERENE_ALLOW_SMALL_LLM_INDIC", "0") == "1"
    if allow_local_qwen3 and (chat_lang == "english" or allow_indic_llm):
        sys_prompt = _build_qwen3_system_context(
            ai_personality=ai_personality,
            memory_summary=memory_summary,
            relevant_memories=relevant_memories,
            analysis_context=analysis_context,
            adaptive_guidance=adaptive_guidance,
            need=need,
            conv_state=conv_state,
            context_digest=context_digest,
        )
        qwen_reply, _qwen_err = generate_mental_health_response(
            user_msg,
            recent_history,
            emotion_context=emotion_analysis,
            system_prompt=sys_prompt,
            rag_notes=rag_notes,
            older_summary=older_summary,
        )
        # Ensure explicit multi-turn subject anchors (like ADA) & language fidelity hold cleanly
        if (
            qwen_reply
            and _reply_matches_language(qwen_reply, chat_lang)
            and not (need == "context_followup" and conv_state.get("subject") and conv_state["subject"].lower() not in qwen_reply.lower())
        ):
            return {
                "reply": qwen_reply,
                "engine": "qwen3_lora_local",
                "user_need": need,
                "rag_sources": [{"id": d["id"], "title": d["title"], "citation": d["citation"]} for d in rag_docs] if need not in ("listening_only", "casual") else [],
                "emotion_analysis": emotion_analysis,
            }

    # Step 7b: Try optional Ollama endpoint if configured by user (with language-fidelity check)
    if llm_endpoint:
        ollama_reply = call_local_llm(
            llm_endpoint,
            llm_model,
            recent_history,
            user_msg,
            stage,
            ai_personality=ai_personality,
            memory_summary=memory_summary,
            relevant_memories=relevant_memories,
            safety_level=safety.level if safety else "safe",
            analysis_context=analysis_context,
            adaptive_guidance=adaptive_guidance,
        )
        if ollama_reply and _reply_matches_language(ollama_reply, chat_lang):
            return {
                "reply": sanitize_output(ollama_reply),
                "engine": "ollama_local",
                "user_need": need,
                "rag_sources": [{"id": d["id"], "title": d["title"], "citation": d["citation"]} for d in rag_docs],
                "emotion_analysis": emotion_analysis,
            }

    # Step 7c: Language-matched multi-turn exam continuation & RAG-grounded empathetic engine
    if not has_analysis_ctx and not has_recall_q and need == "context_followup" and (conv_state["subject"] or conv_state["syllabus_incomplete"]):
        subj = conv_state["subject"] or "that exam"
        if chat_lang == "hindi":
            if conv_state["syllabus_incomplete"]:
                reply = (
                    f"{subj} का सिलेबस पूरा न होने की वजह से तनाव बढ़ना बहुत स्वाभाविक है — जब बड़ा हिस्सा बाकी लगे तो शुरू करना भी मुश्किल लगता है।\n\n"
                    f"अभी {subj} की कितनी यूनिट्स बाकी हैं? चाहें तो सबसे आसान हिस्से से एक छोटा लक्ष्य तय कर सकते हैं।"
                )
            else:
                reply = f"परीक्षा पास आने पर {subj} का दबाव काफी लग सकता है। अभी {subj} में कौन-सा टॉपिक सबसे ज़्यादा कठिन या अधूरा लग रहा है?"
        elif chat_lang == "hinglish":
            if conv_state["syllabus_incomplete"]:
                reply = (
                    f"{subj} ka syllabus complete na hone ki wajah se pressure badh raha hai — "
                    "jab poora portion baaki lagta hai toh start karna bhi mushkil ho jata hai.\n\n"
                    "Kitne units abhi baaki hain? Chaho toh hum sabse easy ya high-weight unit se ek chhota target set kar sakte hain."
                )
            else:
                reply = (
                    f"{subj} kaafi demanding ho sakta hai jab exam paas aa raha ho. "
                    f"Abhi {subj} mein kaunse topics ya units sabse zyada tough ya unfinished lag rahe hain?"
                )
        else:
            if conv_state["syllabus_incomplete"]:
                reply = (
                    f"Falling behind on your {subj} syllabus can feel really overwhelming right before exams—when a lot is still unfinished, even starting feels heavy.\n\n"
                    f"How many units or chapters in {subj} are left, and would breaking one manageable section into a short 20-minute plan help?"
                )
            else:
                reply = (
                    f"{subj} can feel demanding as exams get closer. "
                    f"Which topics or units in {subj} feel toughest or least finished right now?"
                )
        return {
            "reply": sanitize_output(reply),
            "engine": "hybrid_builtin",
            "user_need": "context_followup",
            "rag_sources": [{"id": d["id"], "title": d["title"], "citation": d["citation"]} for d in rag_docs],
            "emotion_analysis": emotion_analysis,
        }

    norm = normalize_hinglish_text(user_msg)
    if (
        not has_analysis_ctx
        and not has_recall_q
        and chat_lang == "english"
        and re.search(r"\b(exam|exams)\b", norm)
        and not re.search(r"\b(hopeless|worthless|sad|depressed|sleep|insomnia)\b", norm)
        and not conv_state["asked_subject"]
        and not conv_state["subject"]
    ):
        reply = (
            "Exam season can build up real pressure—thank you for sharing that. "
            "Which subject or paper is worrying you most right now?"
        )
    else:
        base = generate_empathetic_reply(
            user_msg,
            stage,
            confidence,
            False,
            ai_personality=ai_personality,
            memory_summary=memory_summary,
            relevant_memories=relevant_memories,
            history=recent_history,
            safety_level=safety.level if safety else "safe",
            analysis_context=analysis_context,
            is_medication_request=False,
            style_hints=style_hints,
            context_digest=context_digest,
            user_need=need,
        )
        reply = _apply_rag_note(base, rag_docs, chat_lang, need)

    return {
        "reply": sanitize_output(reply),
        "engine": "hybrid_builtin",
        "user_need": need,
        "rag_sources": [{"id": d["id"], "title": d["title"], "citation": d["citation"]} for d in rag_docs] if need not in ("listening_only", "casual") else [],
        "emotion_analysis": emotion_analysis,
    }
