"""Repository layer for all 7 tables with strict per-user / per-guest ownership checks."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from app.database.db import get_db

DEFAULT_PREFERENCES = {
    "ai_personality": "empathetic",
    "theme": "light",
    "settings": {
        "model": "rf",
        "show_ml_badges": False,
        "store_sensitive_chat_details": True,
        "llm_endpoint": "",
        "llm_model": "",
    },
}


# =====================================================================
# Users
# =====================================================================

def _init_user_defaults(db: sqlite3.Connection, user_id: int) -> None:
    """Create initial user_preferences and memory rows for a newly registered user."""
    db.execute(
        "INSERT OR IGNORE INTO user_preferences (user_id, ai_personality, theme, settings_json) VALUES (?, ?, ?, ?)",
        (
            user_id,
            DEFAULT_PREFERENCES["ai_personality"],
            DEFAULT_PREFERENCES["theme"],
            json.dumps(DEFAULT_PREFERENCES["settings"]),
        ),
    )
    db.execute(
        "INSERT OR IGNORE INTO memory (user_id, memory_summary) VALUES (?, ?)",
        (user_id, ""),
    )


def create_user(name: str, email: str, password_hash: str) -> dict[str, Any] | None:
    """Create a user plus default preferences and empty memory row."""
    db = get_db()
    try:
        cursor = db.execute(
            "INSERT INTO users (name, email, password_hash, auth_provider) VALUES (?, ?, ?, 'local')",
            (name.strip(), email.strip().lower(), password_hash),
        )
        user_id = int(cursor.lastrowid)
        _init_user_defaults(db, user_id)
        db.commit()
    except sqlite3.IntegrityError:
        return None
    return get_user_by_id(user_id)


def create_google_user(
    name: str,
    email: str,
    google_sub: str,
    *,
    avatar_url: str = "",
    email_verified: bool = True,
) -> dict[str, Any] | None:
    """Create a new Google-authenticated user without storing a password."""
    db = get_db()
    try:
        cursor = db.execute(
            """
            INSERT INTO users (name, email, password_hash, auth_provider, google_sub, email_verified, avatar_url)
            VALUES (?, ?, '', 'google', ?, ?, ?)
            """,
            (
                name.strip(),
                email.strip().lower(),
                google_sub.strip(),
                1 if email_verified else 0,
                avatar_url.strip(),
            ),
        )
        user_id = int(cursor.lastrowid)
        _init_user_defaults(db, user_id)
        db.commit()
    except sqlite3.IntegrityError:
        return None
    return get_user_by_id(user_id)


def get_user_by_email(email: str) -> dict[str, Any] | None:
    """Fetch a user by email (includes password_hash for login verification)."""
    row = get_db().execute(
        """
        SELECT id, name, email, password_hash, auth_provider, google_sub, email_verified, avatar_url, created_at
        FROM users WHERE email = ?
        """,
        (email.strip().lower(),),
    ).fetchone()
    return dict(row) if row else None


def get_user_by_google_sub(google_sub: str) -> dict[str, Any] | None:
    """Fetch a user profile by immutable Google subject identifier (sub)."""
    clean_sub = (google_sub or "").strip()
    if not clean_sub:
        return None
    row = get_db().execute(
        """
        SELECT id, name, email, auth_provider, google_sub, email_verified, avatar_url,
               CASE WHEN password_hash != '' THEN 1 ELSE 0 END AS has_password,
               created_at
        FROM users WHERE google_sub = ?
        """,
        (clean_sub,),
    ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    """Fetch a user profile by id (never returns password_hash)."""
    row = get_db().execute(
        """
        SELECT id, name, email, auth_provider, google_sub, email_verified, avatar_url,
               CASE WHEN password_hash != '' THEN 1 ELSE 0 END AS has_password,
               created_at
        FROM users WHERE id = ?
        """,
        (user_id,),
    ).fetchone()
    return dict(row) if row else None


def get_user_with_password(user_id: int) -> dict[str, Any] | None:
    """Fetch a user record including password_hash for sensitive actions."""
    row = get_db().execute(
        """
        SELECT id, name, email, password_hash, auth_provider, google_sub, email_verified, avatar_url, created_at
        FROM users WHERE id = ?
        """,
        (user_id,),
    ).fetchone()
    return dict(row) if row else None


def link_google_account(
    user_id: int,
    google_sub: str,
    *,
    avatar_url: str = "",
    email_verified: bool = True,
) -> tuple[bool, str | None]:
    """Safely attach a Google subject ID to an already-verified existing user."""
    db = get_db()
    clean_sub = (google_sub or "").strip()
    if not clean_sub:
        return False, "Missing Google account identifier."
    row = db.execute("SELECT password_hash, google_sub FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        return False, "User account not found."
    if row["google_sub"] and row["google_sub"] != clean_sub:
        return False, "Your account is already linked to a different Google profile."
    provider = "local+google" if row["password_hash"] else "google"
    try:
        db.execute(
            """
            UPDATE users
            SET google_sub = ?,
                auth_provider = ?,
                email_verified = CASE WHEN ? THEN 1 ELSE email_verified END,
                avatar_url = CASE WHEN ? != '' THEN ? ELSE avatar_url END
            WHERE id = ?
            """,
            (clean_sub, provider, 1 if email_verified else 0, avatar_url.strip(), avatar_url.strip(), user_id),
        )
        db.commit()
    except sqlite3.IntegrityError:
        return False, "This Google account is already linked to another user."
    return True, None


def unlink_google_account(user_id: int) -> tuple[bool, str | None]:
    """Unlink Google sign-in only if the user has a local password configured."""
    db = get_db()
    row = db.execute("SELECT password_hash, google_sub FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        return False, "User account not found."
    if not row["google_sub"]:
        return False, "No Google account is linked."
    if not row["password_hash"]:
        return False, "Set a local password first before disconnecting Google Sign-In."
    db.execute(
        "UPDATE users SET google_sub = NULL, auth_provider = 'local', avatar_url = '' WHERE id = ?",
        (user_id,),
    )
    db.commit()
    return True, None


def update_google_profile_fields(user_id: int, *, avatar_url: str = "", email_verified: bool = True) -> None:
    """Refresh safe non-destructive OIDC metadata on returning Google login."""
    db = get_db()
    clean_avatar = avatar_url.strip()
    db.execute(
        """
        UPDATE users
        SET email_verified = CASE WHEN ? THEN 1 ELSE email_verified END,
            avatar_url = CASE WHEN ? != '' THEN ? ELSE avatar_url END
        WHERE id = ?
        """,
        (1 if email_verified else 0, clean_avatar, clean_avatar, user_id),
    )
    db.commit()


def update_user_profile(user_id: int, name: str, email: str) -> dict[str, Any] | None:
    """Update a user's display name and email. Returns None on email conflict."""
    db = get_db()
    try:
        db.execute(
            "UPDATE users SET name = ?, email = ? WHERE id = ?",
            (name.strip(), email.strip().lower(), user_id),
        )
        db.commit()
    except sqlite3.IntegrityError:
        return None
    return get_user_by_id(user_id)


def update_user_password(user_id: int, password_hash: str) -> None:
    """Update a user's salted password hash."""
    db = get_db()
    db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))
    db.commit()


def delete_user_account(user_id: int) -> bool:
    """Delete a user and cascade-delete all associated records."""
    db = get_db()
    cursor = db.execute("DELETE FROM users WHERE id = ?", (user_id,))
    db.commit()
    return cursor.rowcount > 0


def get_user_data_summary(user_id: int) -> dict[str, int]:
    """Return record counts owned by the given user."""
    db = get_db()
    return {
        "conversations": db.execute(
            "SELECT COUNT(*) AS c FROM conversations WHERE user_id = ?", (user_id,)
        ).fetchone()["c"],
        "messages": db.execute(
            "SELECT COUNT(*) AS c FROM messages WHERE user_id = ?", (user_id,)
        ).fetchone()["c"],
        "analyses": db.execute(
            "SELECT COUNT(*) AS c FROM analyses WHERE user_id = ?", (user_id,)
        ).fetchone()["c"],
        "mood_logs": db.execute(
            "SELECT COUNT(*) AS c FROM mood_logs WHERE user_id = ?", (user_id,)
        ).fetchone()["c"],
        "journal_entries": db.execute(
            "SELECT COUNT(*) AS c FROM journal_entries WHERE user_id = ?", (user_id,)
        ).fetchone()["c"],
        "self_care_logs": db.execute(
            "SELECT COUNT(*) AS c FROM self_care_logs WHERE user_id = ?", (user_id,)
        ).fetchone()["c"],
        "conversation_memories": db.execute(
            "SELECT COUNT(*) AS c FROM conversation_memories WHERE user_id = ?", (user_id,)
        ).fetchone()["c"],
        "conversation_reports": db.execute(
            "SELECT COUNT(*) AS c FROM conversation_reports WHERE user_id = ?", (user_id,)
        ).fetchone()["c"],
    }


# =====================================================================
# Conversations
# =====================================================================

def _owner_clause(user_id: int | None, guest_key: str | None) -> tuple[str, tuple[Any, ...]]:
    if user_id is not None:
        return "user_id = ?", (user_id,)
    return "user_id IS NULL AND guest_key = ?", (guest_key or "",)


def create_conversation(
    *,
    user_id: int | None,
    guest_key: str | None,
    title: str = "New conversation",
) -> dict[str, Any]:
    """Create and return a conversation scoped to the caller."""
    db = get_db()
    clean_title = (title or "New conversation").strip()[:80]
    cursor = db.execute(
        "INSERT INTO conversations (user_id, guest_key, title) VALUES (?, ?, ?)",
        (user_id, None if user_id is not None else guest_key, clean_title),
    )
    db.commit()
    return get_conversation(int(cursor.lastrowid), user_id=user_id, guest_key=guest_key)  # type: ignore[return-value]


def list_conversations(
    *,
    user_id: int | None,
    guest_key: str | None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List conversations owned by the caller, newest first."""
    where_sql, params = _owner_clause(user_id, guest_key)
    scoped_where = where_sql.replace("user_id", "c.user_id").replace("guest_key", "c.guest_key")
    rows = get_db().execute(
        f"""
        SELECT c.id, c.title, c.created_at, c.updated_at,
               COUNT(m.id) AS message_count
        FROM conversations c
        LEFT JOIN messages m ON m.conversation_id = c.id
        WHERE {scoped_where}
        GROUP BY c.id
        ORDER BY c.updated_at DESC, c.id DESC
        LIMIT ?
        """,
        (*params, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def get_conversation(
    conversation_id: int,
    *,
    user_id: int | None,
    guest_key: str | None,
) -> dict[str, Any] | None:
    """Fetch a conversation strictly owned by the caller."""
    where_sql, params = _owner_clause(user_id, guest_key)
    row = get_db().execute(
        f"SELECT id, title, created_at, updated_at FROM conversations WHERE id = ? AND {where_sql}",
        (conversation_id, *params),
    ).fetchone()
    return dict(row) if row else None


def rename_conversation(
    conversation_id: int,
    title: str,
    *,
    user_id: int | None,
    guest_key: str | None,
) -> dict[str, Any] | None:
    """Rename a conversation if strictly owned by the caller."""
    clean_title = title.strip()[:80]
    if not clean_title:
        return None
    where_sql, params = _owner_clause(user_id, guest_key)
    db = get_db()
    cursor = db.execute(
        f"""
        UPDATE conversations
        SET title = ?, updated_at = datetime('now')
        WHERE id = ? AND {where_sql}
        """,
        (clean_title, conversation_id, *params),
    )
    db.commit()
    if cursor.rowcount == 0:
        return None
    return get_conversation(conversation_id, user_id=user_id, guest_key=guest_key)


def delete_conversation(
    conversation_id: int,
    *,
    user_id: int | None,
    guest_key: str | None,
) -> bool:
    """Delete a conversation and its messages if strictly owned by the caller."""
    where_sql, params = _owner_clause(user_id, guest_key)
    db = get_db()
    cursor = db.execute(
        f"DELETE FROM conversations WHERE id = ? AND {where_sql}",
        (conversation_id, *params),
    )
    db.commit()
    return cursor.rowcount > 0


def delete_all_conversations(
    *,
    user_id: int | None,
    guest_key: str | None,
) -> int:
    """Delete all conversations owned by the caller and return the count removed."""
    where_sql, params = _owner_clause(user_id, guest_key)
    db = get_db()
    cursor = db.execute(f"DELETE FROM conversations WHERE {where_sql}", params)
    db.commit()
    return int(cursor.rowcount)


# =====================================================================
# Messages
# =====================================================================

def _deserialize_message(row: sqlite3.Row) -> dict[str, Any]:
    probs = None
    if row["probabilities_json"]:
        try:
            probs = json.loads(row["probabilities_json"])
        except json.JSONDecodeError:
            probs = None
    prediction = None
    if row["role"] == "assistant" and row["predicted_stage"]:
        prediction = {
            "stage": row["predicted_stage"],
            "confidence": row["confidence"],
            "probabilities": probs,
            "model_used": row["model_used"],
            "crisis_detected": bool(row["crisis_detected"]),
        }
    return {
        "id": row["id"],
        "conversation_id": row["conversation_id"],
        "role": row["role"],
        "content": row["content"],
        "prediction": prediction,
        "llm_used": bool(row["llm_used"]),
        "created_at": row["created_at"],
    }


def save_chat_message(
    *,
    conversation_id: int | None,
    user_id: int | None,
    role: str,
    content: str,
    predicted_stage: str | None = None,
    confidence: float | None = None,
    probabilities: dict[str, float] | None = None,
    model_used: str | None = None,
    crisis_detected: bool = False,
    llm_used: bool = False,
) -> dict[str, Any]:
    """Persist a message row in `messages` and touch the parent conversation."""
    db = get_db()
    cursor = db.execute(
        """
        INSERT INTO messages (
            conversation_id, user_id, role, content, predicted_stage,
            confidence, probabilities_json, model_used, crisis_detected, llm_used
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            conversation_id,
            user_id,
            role,
            content,
            predicted_stage,
            confidence,
            json.dumps(probabilities) if probabilities else None,
            model_used,
            1 if crisis_detected else 0,
            1 if llm_used else 0,
        ),
    )
    if conversation_id is not None:
        db.execute(
            "UPDATE conversations SET updated_at = datetime('now') WHERE id = ?",
            (conversation_id,),
        )
    db.commit()
    row = db.execute(
        """
        SELECT id, conversation_id, role, content, predicted_stage, confidence,
               probabilities_json, model_used, crisis_detected, llm_used, created_at
        FROM messages
        WHERE id = ?
        """,
        (int(cursor.lastrowid),),
    ).fetchone()
    return _deserialize_message(row)


def get_conversation_messages(conversation_id: int) -> list[dict[str, Any]]:
    """Return all messages in a conversation (call only after verifying ownership)."""
    rows = get_db().execute(
        """
        SELECT id, conversation_id, role, content, predicted_stage, confidence,
               probabilities_json, model_used, crisis_detected, llm_used, created_at
        FROM messages
        WHERE conversation_id = ?
        ORDER BY id ASC
        """,
        (conversation_id,),
    ).fetchall()
    return [_deserialize_message(r) for r in rows]


def delete_last_assistant_message(conversation_id: int) -> None:
    """Remove the latest assistant message when regenerating."""
    db = get_db()
    row = db.execute(
        """
        SELECT id FROM messages
        WHERE conversation_id = ? AND role = 'assistant'
        ORDER BY id DESC LIMIT 1
        """,
        (conversation_id,),
    ).fetchone()
    if row:
        db.execute("DELETE FROM messages WHERE id = ?", (row["id"],))
        db.commit()


def get_recent_messages(user_id: int, limit: int = 20) -> list[dict[str, Any]]:
    """Return recent messages strictly owned by user_id."""
    rows = get_db().execute(
        """
        SELECT id, conversation_id, role, content, predicted_stage, confidence,
               probabilities_json, model_used, crisis_detected, llm_used, created_at
        FROM messages
        WHERE user_id = ?
        ORDER BY id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    return [_deserialize_message(r) for r in reversed(rows)]


# =====================================================================
# Analyses
# =====================================================================

def save_analysis(
    *,
    user_id: int | None,
    source_type: str,
    text: str,
    emotions: dict[str, Any],
    scores: dict[str, Any],
    report: str,
    show_helpline: bool = False,
) -> int:
    """Save an emotion/severity analysis record."""
    db = get_db()
    cursor = db.execute(
        """
        INSERT INTO analyses (user_id, source_type, text, emotions_json, scores_json, report, show_helpline)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            source_type,
            text,
            json.dumps(emotions),
            json.dumps(scores),
            report,
            1 if show_helpline else 0,
        ),
    )
    db.commit()
    return int(cursor.lastrowid)


def get_user_analyses(
    user_id: int,
    *,
    source_type: str | None = None,
    limit: int = 25,
) -> list[dict[str, Any]]:
    """Return analyses strictly owned by user_id."""
    sql = """
        SELECT id, source_type, text, emotions_json, scores_json, report, show_helpline, created_at
        FROM analyses
        WHERE user_id = ?
    """
    params: list[Any] = [user_id]
    if source_type in ("chat", "dass"):
        sql += " AND source_type = ?"
        params.append(source_type)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    rows = get_db().execute(sql, params).fetchall()
    return [
        {
            "id": row["id"],
            "source_type": row["source_type"],
            "text": row["text"],
            "emotions": json.loads(row["emotions_json"] or "{}"),
            "scores": json.loads(row["scores_json"] or "{}"),
            "report": row["report"],
            "show_helpline": bool(row["show_helpline"]),
            "created_at": row["created_at"],
        }
        for row in rows
    ]


def delete_analysis(analysis_id: int, user_id: int) -> bool:
    """Delete a single analysis record strictly owned by user_id."""
    db = get_db()
    cursor = db.execute("DELETE FROM analyses WHERE id = ? AND user_id = ?", (analysis_id, user_id))
    db.commit()
    return cursor.rowcount > 0


def delete_all_analyses(user_id: int) -> int:
    """Delete all analysis records owned by user_id."""
    db = get_db()
    cursor = db.execute("DELETE FROM analyses WHERE user_id = ?", (user_id,))
    db.commit()
    return int(cursor.rowcount)


def save_assessment(
    *,
    user_id: int | None,
    answers: dict[str, Any],
    results: dict[str, Any],
    show_helpline: bool,
) -> int:
    """Persist a DASS-21 check-in as a structured row inside `analyses`."""
    summary_parts = [
        f"{scale.title()}: {results[scale]['rf_stage']} ({results[scale]['rf_reg_score']}/42)"
        for scale in ("depression", "anxiety", "stress")
        if scale in results
    ]
    return save_analysis(
        user_id=user_id,
        source_type="dass",
        text=json.dumps(answers),
        emotions={
            scale: results[scale]["rf_stage"]
            for scale in ("depression", "anxiety", "stress")
            if scale in results
        },
        scores=results,
        report=" | ".join(summary_parts),
        show_helpline=show_helpline,
    )


def get_recent_assessments(user_id: int, limit: int = 10) -> list[dict[str, Any]]:
    """Return recent DASS-21 analyses strictly owned by user_id."""
    items = get_user_analyses(user_id, source_type="dass", limit=limit)
    return [
        {
            "id": item["id"],
            "results": item["scores"],
            "report": item["report"],
            "show_helpline": item["show_helpline"],
            "created_at": item["created_at"],
        }
        for item in items
    ]


# =====================================================================
# Mood Logs
# =====================================================================

def create_mood_log(
    *,
    user_id: int,
    mood: str,
    note: str = "",
    log_date: str | None = None,
) -> dict[str, Any]:
    """Create a mood log entry strictly owned by user_id."""
    db = get_db()
    if log_date:
        cursor = db.execute(
            "INSERT INTO mood_logs (user_id, mood, note, log_date) VALUES (?, ?, ?, ?)",
            (user_id, mood.strip(), note.strip(), log_date.strip()),
        )
    else:
        cursor = db.execute(
            "INSERT INTO mood_logs (user_id, mood, note) VALUES (?, ?, ?)",
            (user_id, mood.strip(), note.strip()),
        )
    db.commit()
    row = db.execute(
        "SELECT id, mood, note, log_date, created_at FROM mood_logs WHERE id = ? AND user_id = ?",
        (int(cursor.lastrowid), user_id),
    ).fetchone()
    return dict(row)


def list_mood_logs(user_id: int, limit: int = 30) -> list[dict[str, Any]]:
    """List mood logs strictly owned by user_id."""
    rows = get_db().execute(
        """
        SELECT id, mood, note, log_date, created_at
        FROM mood_logs
        WHERE user_id = ?
        ORDER BY log_date DESC, id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def delete_mood_log(log_id: int, user_id: int) -> bool:
    """Delete a mood log only if owned by user_id."""
    db = get_db()
    cursor = db.execute("DELETE FROM mood_logs WHERE id = ? AND user_id = ?", (log_id, user_id))
    db.commit()
    return cursor.rowcount > 0


# =====================================================================
# User Preferences
# =====================================================================

def get_user_preferences(user_id: int) -> dict[str, Any]:
    """Fetch user preferences, creating defaults if absent."""
    db = get_db()
    row = db.execute(
        "SELECT ai_personality, theme, settings_json, updated_at FROM user_preferences WHERE user_id = ?",
        (user_id,),
    ).fetchone()
    if row is None:
        db.execute(
            "INSERT OR IGNORE INTO user_preferences (user_id, ai_personality, theme, settings_json) VALUES (?, ?, ?, ?)",
            (
                user_id,
                DEFAULT_PREFERENCES["ai_personality"],
                DEFAULT_PREFERENCES["theme"],
                json.dumps(DEFAULT_PREFERENCES["settings"]),
            ),
        )
        db.commit()
        return {
            "ai_personality": DEFAULT_PREFERENCES["ai_personality"],
            "theme": DEFAULT_PREFERENCES["theme"],
            "settings": dict(DEFAULT_PREFERENCES["settings"]),
            "updated_at": None,
        }
    try:
        extra = json.loads(row["settings_json"] or "{}")
    except json.JSONDecodeError:
        extra = {}
    return {
        "ai_personality": row["ai_personality"],
        "theme": row["theme"],
        "settings": {**DEFAULT_PREFERENCES["settings"], **extra},
        "updated_at": row["updated_at"],
    }


ALLOWED_SETTING_KEYS = {
    "model",
    "show_ml_badges",
    "store_sensitive_chat_details",
    "llm_endpoint",
    "llm_model",
}


def save_user_preferences(
    user_id: int,
    *,
    ai_personality: str | None = None,
    theme: str | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Upsert allowlisted preferences strictly for user_id."""
    current = get_user_preferences(user_id)
    next_personality = ai_personality if ai_personality in {"empathetic", "calm_coach", "structured", "concise"} else current["ai_personality"]
    next_theme = theme if theme in {"dark", "light"} else current["theme"]
    filtered_settings = {
        k: v
        for k, v in (settings or {}).items()
        if k in ALLOWED_SETTING_KEYS
    }
    if "model" in filtered_settings and filtered_settings["model"] not in ("rf", "lr"):
        filtered_settings.pop("model")
    if "show_ml_badges" in filtered_settings:
        filtered_settings["show_ml_badges"] = bool(filtered_settings["show_ml_badges"])
    if "store_sensitive_chat_details" in filtered_settings:
        filtered_settings["store_sensitive_chat_details"] = bool(filtered_settings["store_sensitive_chat_details"])
    for str_key in ("llm_endpoint", "llm_model"):
        if str_key in filtered_settings:
            filtered_settings[str_key] = str(filtered_settings[str_key] or "").strip()[:200]
    next_settings = {**current["settings"], **filtered_settings}

    db = get_db()
    db.execute(
        """
        INSERT INTO user_preferences (user_id, ai_personality, theme, settings_json, updated_at)
        VALUES (?, ?, ?, ?, datetime('now'))
        ON CONFLICT(user_id) DO UPDATE SET
            ai_personality = excluded.ai_personality,
            theme = excluded.theme,
            settings_json = excluded.settings_json,
            updated_at = datetime('now')
        """,
        (user_id, next_personality, next_theme, json.dumps(next_settings)),
    )
    db.commit()
    return get_user_preferences(user_id)


# =====================================================================
# Memory
# =====================================================================

def get_user_memory(user_id: int) -> dict[str, Any]:
    """Fetch the user's personal AI memory summary."""
    row = get_db().execute(
        "SELECT memory_summary, updated_at FROM memory WHERE user_id = ?",
        (user_id,),
    ).fetchone()
    if row is None:
        return {"memory_summary": "", "updated_at": None}
    return {"memory_summary": row["memory_summary"], "updated_at": row["updated_at"]}


def save_user_memory(user_id: int, memory_summary: str) -> dict[str, Any]:
    """Save or clear the user's personal AI memory summary."""
    clean_summary = str(memory_summary).strip()[:2000]
    db = get_db()
    db.execute(
        """
        INSERT INTO memory (user_id, memory_summary, updated_at)
        VALUES (?, ?, datetime('now'))
        ON CONFLICT(user_id) DO UPDATE SET
            memory_summary = excluded.memory_summary,
            updated_at = datetime('now')
        """,
        (user_id, clean_summary),
    )
    db.commit()
    return get_user_memory(user_id)


# =====================================================================
# Personal Journal Entries
# =====================================================================

def create_journal_entry(
    *,
    user_id: int,
    title: str,
    content: str,
    mood: str = "",
    entry_date: str | None = None,
) -> dict[str, Any]:
    """Create a private journal entry strictly owned by user_id."""
    db = get_db()
    clean_title = (title or "Daily reflection").strip()[:100]
    clean_content = content.strip()[:4000]
    clean_mood = (mood or "").strip()[:32]
    if entry_date:
        cursor = db.execute(
            "INSERT INTO journal_entries (user_id, title, content, mood, entry_date) VALUES (?, ?, ?, ?, ?)",
            (user_id, clean_title, clean_content, clean_mood, entry_date.strip()),
        )
    else:
        cursor = db.execute(
            "INSERT INTO journal_entries (user_id, title, content, mood) VALUES (?, ?, ?, ?)",
            (user_id, clean_title, clean_content, clean_mood),
        )
    db.commit()
    row = db.execute(
        "SELECT id, title, content, mood, entry_date, created_at FROM journal_entries WHERE id = ? AND user_id = ?",
        (int(cursor.lastrowid), user_id),
    ).fetchone()
    return dict(row)


def list_journal_entries(user_id: int, limit: int = 50) -> list[dict[str, Any]]:
    """List journal entries strictly owned by user_id."""
    rows = get_db().execute(
        """
        SELECT id, title, content, mood, entry_date, created_at
        FROM journal_entries
        WHERE user_id = ?
        ORDER BY entry_date DESC, id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def update_journal_entry(
    entry_id: int,
    user_id: int,
    *,
    title: str | None = None,
    content: str | None = None,
    mood: str | None = None,
) -> dict[str, Any] | None:
    """Edit a journal entry strictly owned by user_id."""
    db = get_db()
    row = db.execute(
        "SELECT id, title, content, mood, entry_date, created_at FROM journal_entries WHERE id = ? AND user_id = ?",
        (entry_id, user_id),
    ).fetchone()
    if row is None:
        return None
    next_title = row["title"] if title is None else (title.strip()[:100] or "Daily reflection")
    next_content = row["content"] if content is None else content.strip()[:4000]
    if not next_content:
        return None
    next_mood = row["mood"] if mood is None else mood.strip()[:32]
    db.execute(
        "UPDATE journal_entries SET title = ?, content = ?, mood = ? WHERE id = ? AND user_id = ?",
        (next_title, next_content, next_mood, entry_id, user_id),
    )
    db.commit()
    updated = db.execute(
        "SELECT id, title, content, mood, entry_date, created_at FROM journal_entries WHERE id = ? AND user_id = ?",
        (entry_id, user_id),
    ).fetchone()
    return dict(updated)


def delete_journal_entry(entry_id: int, user_id: int) -> bool:
    """Delete a journal entry only if owned by user_id."""
    db = get_db()
    cursor = db.execute(
        "DELETE FROM journal_entries WHERE id = ? AND user_id = ?",
        (entry_id, user_id),
    )
    db.commit()
    return cursor.rowcount > 0


# =====================================================================
# Self-Care Activity Tracking
# =====================================================================

def log_self_care_activity(
    *,
    user_id: int,
    activity: str,
    completed_date: str | None = None,
) -> dict[str, Any]:
    """Record a completed self-care activity strictly owned by user_id."""
    db = get_db()
    clean_activity = activity.strip()[:80]
    if completed_date:
        cursor = db.execute(
            "INSERT INTO self_care_logs (user_id, activity, completed_date) VALUES (?, ?, ?)",
            (user_id, clean_activity, completed_date.strip()),
        )
    else:
        from datetime import date

        cursor = db.execute(
            "INSERT INTO self_care_logs (user_id, activity, completed_date) VALUES (?, ?, ?)",
            (user_id, clean_activity, date.today().isoformat()),
        )
    db.commit()
    row = db.execute(
        "SELECT id, activity, completed_date, created_at FROM self_care_logs WHERE id = ? AND user_id = ?",
        (int(cursor.lastrowid), user_id),
    ).fetchone()
    return dict(row)


def list_self_care_logs(user_id: int, limit: int = 60) -> list[dict[str, Any]]:
    """List self-care activity logs strictly owned by user_id."""
    rows = get_db().execute(
        """
        SELECT id, activity, completed_date, created_at
        FROM self_care_logs
        WHERE user_id = ?
        ORDER BY completed_date DESC, id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def delete_self_care_log(log_id: int, user_id: int) -> bool:
    """Delete a self-care log entry only if owned by user_id."""
    db = get_db()
    cursor = db.execute(
        "DELETE FROM self_care_logs WHERE id = ? AND user_id = ?",
        (log_id, user_id),
    )
    db.commit()
    return cursor.rowcount > 0


# =====================================================================
# Conversation Memories (with mandatory review status for AI summaries)
# =====================================================================

def _serialize_memory_row(row: sqlite3.Row) -> dict[str, Any]:
    tags = [t.strip() for t in str(row["topic_tags"] or "").split(",") if t.strip()]
    return {
        "id": row["id"],
        "conversation_id": row["conversation_id"],
        "summary": row["summary"],
        "topic_tags": tags,
        "status": row["status"],
        "source": row["source"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def create_conversation_memory(
    *,
    user_id: int,
    summary: str,
    topic_tags: list[str] | None = None,
    conversation_id: int | None = None,
    status: str = "pending_review",
    source: str = "ai_summary",
) -> dict[str, Any]:
    """Create a conversation memory row (AI summaries default to pending_review)."""
    clean_status = status if status in ("pending_review", "approved") else "pending_review"
    clean_source = source if source in ("ai_summary", "user") else "ai_summary"
    tags_str = ", ".join(sorted({t.strip().lower() for t in (topic_tags or []) if t.strip()}))
    db = get_db()
    cursor = db.execute(
        """
        INSERT INTO conversation_memories (user_id, conversation_id, summary, topic_tags, status, source)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, conversation_id, summary.strip()[:1000], tags_str, clean_status, clean_source),
    )
    db.commit()
    row = db.execute(
        "SELECT * FROM conversation_memories WHERE id = ? AND user_id = ?",
        (int(cursor.lastrowid), user_id),
    ).fetchone()
    return _serialize_memory_row(row)


def upsert_pending_conversation_summary(
    *,
    user_id: int,
    conversation_id: int,
    summary: str,
    topic_tags: list[str] | None = None,
) -> dict[str, Any]:
    """Update an existing pending AI summary for a conversation, or insert a new pending row.
    Never silently overwrites an already user-approved memory."""
    db = get_db()
    existing = db.execute(
        """
        SELECT id FROM conversation_memories
        WHERE user_id = ? AND conversation_id = ? AND status = 'pending_review' AND source = 'ai_summary'
        ORDER BY id DESC LIMIT 1
        """,
        (user_id, conversation_id),
    ).fetchone()
    if existing:
        tags_str = ", ".join(sorted({t.strip().lower() for t in (topic_tags or []) if t.strip()}))
        db.execute(
            """
            UPDATE conversation_memories
            SET summary = ?, topic_tags = ?, updated_at = datetime('now')
            WHERE id = ? AND user_id = ?
            """,
            (summary.strip()[:1000], tags_str, existing["id"], user_id),
        )
        db.commit()
        row = db.execute(
            "SELECT * FROM conversation_memories WHERE id = ? AND user_id = ?",
            (existing["id"], user_id),
        ).fetchone()
        return _serialize_memory_row(row)
    return create_conversation_memory(
        user_id=user_id,
        conversation_id=conversation_id,
        summary=summary,
        topic_tags=topic_tags,
        status="pending_review",
        source="ai_summary",
    )


def list_conversation_memories(
    user_id: int,
    *,
    status: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """List memories strictly owned by user_id."""
    sql = "SELECT * FROM conversation_memories WHERE user_id = ?"
    params: list[Any] = [user_id]
    if status in ("pending_review", "approved"):
        sql += " AND status = ?"
        params.append(status)
    sql += " ORDER BY updated_at DESC, id DESC LIMIT ?"
    params.append(limit)
    rows = get_db().execute(sql, params).fetchall()
    return [_serialize_memory_row(r) for r in rows]


def get_approved_memories(user_id: int, limit: int = 30) -> list[dict[str, Any]]:
    """Return ONLY user-approved memories eligible for AI prompt injection."""
    return list_conversation_memories(user_id, status="approved", limit=limit)


def update_conversation_memory(
    memory_id: int,
    user_id: int,
    *,
    summary: str | None = None,
    topic_tags: list[str] | None = None,
    status: str | None = None,
) -> dict[str, Any] | None:
    """Edit or approve/revoke a memory strictly owned by user_id."""
    db = get_db()
    row = db.execute(
        "SELECT * FROM conversation_memories WHERE id = ? AND user_id = ?",
        (memory_id, user_id),
    ).fetchone()
    if row is None:
        return None

    next_summary = row["summary"] if summary is None else summary.strip()[:1000]
    if not next_summary:
        return None
    next_tags = (
        row["topic_tags"]
        if topic_tags is None
        else ", ".join(sorted({t.strip().lower() for t in topic_tags if t.strip()}))
    )
    next_status = status if status in ("pending_review", "approved") else row["status"]

    db.execute(
        """
        UPDATE conversation_memories
        SET summary = ?, topic_tags = ?, status = ?, updated_at = datetime('now')
        WHERE id = ? AND user_id = ?
        """,
        (next_summary, next_tags, next_status, memory_id, user_id),
    )
    db.commit()
    updated = db.execute(
        "SELECT * FROM conversation_memories WHERE id = ? AND user_id = ?",
        (memory_id, user_id),
    ).fetchone()
    return _serialize_memory_row(updated)


def delete_conversation_memory(memory_id: int, user_id: int) -> bool:
    """Delete a conversation memory only if owned by user_id."""
    db = get_db()
    cursor = db.execute(
        "DELETE FROM conversation_memories WHERE id = ? AND user_id = ?",
        (memory_id, user_id),
    )
    db.commit()
    return cursor.rowcount > 0


# =====================================================================
# Live Adaptive Learning Logs & Preferences (Privacy-Preserving)
# =====================================================================

def get_learned_preferences(user_id: int) -> dict[str, Any]:
    """Fetch (or lazily initialize) a user's live learned-preferences record."""
    from app.ai.adaptive_learning import default_learned_state, summarize_learned_preferences

    db = get_db()
    row = db.execute(
        "SELECT * FROM learned_preferences WHERE user_id = ?",
        (user_id,),
    ).fetchone()
    if row is None:
        fresh = default_learned_state()
        db.execute(
            """
            INSERT OR IGNORE INTO learned_preferences (user_id, learning_enabled, preferences_json, summary_text)
            VALUES (?, 1, ?, ?)
            """,
            (user_id, json.dumps(fresh), summarize_learned_preferences(fresh)),
        )
        db.commit()
        return {
            "learning_enabled": True,
            "state": fresh,
            "summary_text": summarize_learned_preferences(fresh),
            "updated_at": None,
        }
    try:
        parsed = json.loads(row["preferences_json"] or "{}")
    except json.JSONDecodeError:
        parsed = default_learned_state()
    state = default_learned_state()
    if isinstance(parsed, dict):
        state.update(parsed)
    return {
        "learning_enabled": bool(row["learning_enabled"]),
        "state": state,
        "summary_text": row["summary_text"] or summarize_learned_preferences(state),
        "updated_at": row["updated_at"],
    }


def save_learned_preferences(
    user_id: int,
    state: dict[str, Any],
    *,
    learning_enabled: bool | None = None,
) -> dict[str, Any]:
    """Persist updated learned-preferences state for a user."""
    from app.ai.adaptive_learning import summarize_learned_preferences

    current = get_learned_preferences(user_id)
    enabled = current["learning_enabled"] if learning_enabled is None else bool(learning_enabled)
    summary = summarize_learned_preferences(state)
    db = get_db()
    db.execute(
        """
        INSERT INTO learned_preferences (user_id, learning_enabled, preferences_json, summary_text, updated_at)
        VALUES (?, ?, ?, ?, datetime('now'))
        ON CONFLICT(user_id) DO UPDATE SET
            learning_enabled = excluded.learning_enabled,
            preferences_json = excluded.preferences_json,
            summary_text = excluded.summary_text,
            updated_at = datetime('now')
        """,
        (user_id, 1 if enabled else 0, json.dumps(state), summary),
    )
    db.commit()
    return get_learned_preferences(user_id)


def set_learning_enabled(user_id: int, enabled: bool) -> dict[str, Any]:
    """Toggle whether Serene learns from this user's non-crisis conversations."""
    current = get_learned_preferences(user_id)
    return save_learned_preferences(user_id, current["state"], learning_enabled=enabled)


def reset_user_learning(user_id: int) -> dict[str, Any]:
    """Delete all per-user learning logs and reset learned preferences."""
    from app.ai.adaptive_learning import default_learned_state

    db = get_db()
    removed_logs = db.execute(
        "DELETE FROM chat_learning_logs WHERE user_id = ?",
        (user_id,),
    ).rowcount
    db.commit()
    fresh = default_learned_state()
    saved = save_learned_preferences(user_id, fresh)
    return {"deleted_logs": int(removed_logs), "learned": saved}


def log_chat_learning_exchange(
    *,
    user_id: int,
    session_id: str,
    conversation_id: int | None,
    assistant_message_id: int | None,
    user_message: str,
    assistant_reply: str,
    reply_style: str,
    weak_signal: str | None = None,
    is_crisis_excluded: bool = False,
) -> dict[str, Any] | None:
    """Log a non-crisis exchange linked to user_id and session_id.

    Safety rule: refuses to store content from crisis/self-harm messages.
    """
    if is_crisis_excluded:
        return None
    db = get_db()
    cur = db.execute(
        """
        INSERT INTO chat_learning_logs (
            user_id, session_id, conversation_id, assistant_message_id,
            user_message, assistant_reply, reply_style, weak_signal, is_crisis_excluded
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
        """,
        (
            user_id,
            str(session_id or "")[:64],
            conversation_id,
            assistant_message_id,
            user_message[:4000],
            assistant_reply[:6000],
            reply_style,
            weak_signal,
        ),
    )
    db.commit()
    row = db.execute("SELECT * FROM chat_learning_logs WHERE id = ?", (cur.lastrowid,)).fetchone()
    return dict(row) if row else None


def get_last_learning_log(user_id: int, conversation_id: int | None = None) -> dict[str, Any] | None:
    """Return the most recent non-crisis learning log row for implicit weak-signal checks."""
    db = get_db()
    if conversation_id is not None:
        row = db.execute(
            """
            SELECT * FROM chat_learning_logs
            WHERE user_id = ? AND conversation_id = ? AND is_crisis_excluded = 0
            ORDER BY id DESC LIMIT 1
            """,
            (user_id, conversation_id),
        ).fetchone()
    else:
        row = db.execute(
            """
            SELECT * FROM chat_learning_logs
            WHERE user_id = ? AND is_crisis_excluded = 0
            ORDER BY id DESC LIMIT 1
            """,
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def record_learning_feedback(
    *,
    user_id: int,
    assistant_message_id: int,
    rating: str,
) -> dict[str, Any] | None:
    """Attach thumbs up/down feedback to a logged exchange owned by user_id."""
    if rating not in ("up", "down"):
        return None
    db = get_db()
    row = db.execute(
        """
        SELECT * FROM chat_learning_logs
        WHERE user_id = ? AND assistant_message_id = ? AND is_crisis_excluded = 0
        ORDER BY id DESC LIMIT 1
        """,
        (user_id, assistant_message_id),
    ).fetchone()
    if row is None:
        return None
    prev_rating = row["feedback"]
    db.execute(
        "UPDATE chat_learning_logs SET feedback = ? WHERE id = ? AND user_id = ?",
        (rating, row["id"], user_id),
    )
    db.commit()
    updated = dict(row)
    updated["feedback"] = rating
    updated["previous_feedback"] = prev_rating
    return updated


def count_user_learning_logs(user_id: int) -> int:
    db = get_db()
    row = db.execute(
        "SELECT COUNT(*) AS c FROM chat_learning_logs WHERE user_id = ? AND is_crisis_excluded = 0",
        (user_id,),
    ).fetchone()
    return int(row["c"]) if row else 0


def list_global_response_guidance(limit: int = 6) -> list[dict[str, Any]]:
    db = get_db()
    rows = db.execute(
        """
        SELECT guidance_key, guidance_text, support_count, positive_rate, updated_at
        FROM global_response_guidance
        ORDER BY positive_rate DESC, support_count DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_latest_learning_job_run() -> dict[str, Any] | None:
    db = get_db()
    row = db.execute("SELECT * FROM learning_job_runs ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


# =====================================================================
# Private Conversation Insights Reports
# =====================================================================

def _decode_report_row(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    for src_col, dst_key in (
        ("emotions_json", "emotions"),
        ("concerns_json", "concerns"),
        ("patterns_json", "patterns"),
        ("suggestions_json", "suggestions"),
        ("risk_assessment_json", "risk_assessment"),
    ):
        raw = item.pop(src_col, "{}")
        try:
            item[dst_key] = json.loads(raw or "{}")
        except json.JSONDecodeError:
            item[dst_key] = {}
    item["retain_sensitive"] = bool(item.get("retain_sensitive", 1))
    return item


def save_conversation_report(
    user_id: int,
    report_data: dict[str, Any],
    *,
    user_notes: str = "",
    retain_sensitive: bool = True,
) -> dict[str, Any]:
    """Create or update a private Mental Health Insights report strictly owned by user_id."""
    db = get_db()
    conv_id = report_data.get("conversation_id")
    existing = (
        db.execute(
            "SELECT id FROM conversation_reports WHERE user_id = ? AND conversation_id = ?",
            (user_id, conv_id),
        ).fetchone()
        if conv_id is not None
        else None
    )
    fields = (
        str(report_data.get("conversation_title") or "Conversation")[:120],
        str(report_data.get("conversation_date") or "")[:32],
        str(report_data.get("summary") or "")[:1500],
        json.dumps(report_data.get("emotions") or {}),
        str(report_data.get("estimated_intensity") or "Low"),
        json.dumps(report_data.get("concerns") or {}),
        json.dumps(report_data.get("patterns") or {}),
        json.dumps(report_data.get("suggestions") or {}),
        json.dumps(report_data.get("risk_assessment") or {}),
        str(report_data.get("limitations") or "")[:1000],
        str(user_notes or "")[:2000],
        1 if retain_sensitive else 0,
    )
    if existing is not None:
        rid = int(existing["id"])
        db.execute(
            """
            UPDATE conversation_reports
            SET conversation_title = ?, conversation_date = ?, summary = ?,
                emotions_json = ?, estimated_intensity = ?, concerns_json = ?,
                patterns_json = ?, suggestions_json = ?, risk_assessment_json = ?,
                limitations = ?, user_notes = ?, retain_sensitive = ?,
                updated_at = datetime('now')
            WHERE id = ? AND user_id = ?
            """,
            (*fields, rid, user_id),
        )
    else:
        cur = db.execute(
            """
            INSERT INTO conversation_reports (
                user_id, conversation_id, conversation_title, conversation_date, summary,
                emotions_json, estimated_intensity, concerns_json, patterns_json,
                suggestions_json, risk_assessment_json, limitations, user_notes, retain_sensitive
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, conv_id, *fields),
        )
        rid = int(cur.lastrowid)
    db.commit()
    return get_conversation_report(rid, user_id)  # type: ignore[return-value]


def list_conversation_reports(user_id: int, limit: int = 50) -> list[dict[str, Any]]:
    """List saved conversation insights strictly scoped to user_id."""
    rows = get_db().execute(
        """
        SELECT * FROM conversation_reports
        WHERE user_id = ?
        ORDER BY updated_at DESC, id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    return [_decode_report_row(r) for r in rows]


def get_conversation_report(report_id: int, user_id: int) -> dict[str, Any] | None:
    """Fetch a single private report only if owned by user_id."""
    row = get_db().execute(
        "SELECT * FROM conversation_reports WHERE id = ? AND user_id = ?",
        (report_id, user_id),
    ).fetchone()
    return _decode_report_row(row) if row else None


def update_conversation_report(
    report_id: int,
    user_id: int,
    *,
    user_notes: str | None = None,
    risk_assessment: dict[str, Any] | None = None,
    retain_sensitive: bool | None = None,
) -> dict[str, Any] | None:
    """Update optional user notes or risk assessment on a strictly owned report."""
    existing = get_conversation_report(report_id, user_id)
    if existing is None:
        return None
    next_notes = str(user_notes)[:2000] if user_notes is not None else existing["user_notes"]
    next_risk = risk_assessment if risk_assessment is not None else existing["risk_assessment"]
    next_retain = existing["retain_sensitive"] if retain_sensitive is None else bool(retain_sensitive)
    db = get_db()
    db.execute(
        """
        UPDATE conversation_reports
        SET user_notes = ?, risk_assessment_json = ?, retain_sensitive = ?, updated_at = datetime('now')
        WHERE id = ? AND user_id = ?
        """,
        (next_notes, json.dumps(next_risk), 1 if next_retain else 0, report_id, user_id),
    )
    db.commit()
    return get_conversation_report(report_id, user_id)


def delete_conversation_report(report_id: int, user_id: int) -> bool:
    """Delete a conversation report only if owned by user_id."""
    db = get_db()
    cur = db.execute("DELETE FROM conversation_reports WHERE id = ? AND user_id = ?", (report_id, user_id))
    db.commit()
    return cur.rowcount > 0
