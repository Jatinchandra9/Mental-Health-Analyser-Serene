"""SQLite connection management, 10-table schema initialization, and safe migrations."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from flask import Flask, current_app, g

TABLES_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL DEFAULT '',
    auth_provider TEXT NOT NULL DEFAULT 'local',
    google_sub TEXT,
    email_verified INTEGER NOT NULL DEFAULT 0,
    avatar_url TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    guest_key TEXT,
    title TEXT NOT NULL DEFAULT 'New conversation',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER,
    user_id INTEGER,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    predicted_stage TEXT,
    confidence REAL,
    probabilities_json TEXT,
    model_used TEXT,
    crisis_detected INTEGER NOT NULL DEFAULT 0,
    llm_used INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER,
    source_type TEXT NOT NULL DEFAULT 'chat' CHECK (source_type IN ('chat', 'dass')),
    text TEXT NOT NULL DEFAULT '',
    emotions_json TEXT NOT NULL DEFAULT '{}',
    scores_json TEXT NOT NULL DEFAULT '{}',
    report TEXT NOT NULL DEFAULT '',
    show_helpline INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS mood_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    mood TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    log_date TEXT NOT NULL DEFAULT (date('now')),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS user_preferences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE,
    ai_personality TEXT NOT NULL DEFAULT 'empathetic',
    theme TEXT NOT NULL DEFAULT 'light' CHECK (theme IN ('dark', 'light')),
    settings_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE,
    memory_summary TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS journal_entries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    title TEXT NOT NULL DEFAULT 'Daily reflection',
    content TEXT NOT NULL,
    entry_date TEXT NOT NULL DEFAULT (date('now')),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS self_care_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    activity TEXT NOT NULL,
    completed_date TEXT NOT NULL DEFAULT (date('now')),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS conversation_memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    conversation_id INTEGER,
    summary TEXT NOT NULL,
    topic_tags TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending_review' CHECK (status IN ('pending_review', 'approved')),
    source TEXT NOT NULL DEFAULT 'ai_summary' CHECK (source IN ('ai_summary', 'user')),
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS chat_learning_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    conversation_id INTEGER,
    assistant_message_id INTEGER,
    user_message TEXT NOT NULL,
    assistant_reply TEXT NOT NULL,
    reply_style TEXT NOT NULL DEFAULT 'empathetic_prose',
    feedback TEXT CHECK (feedback IN ('up', 'down')),
    weak_signal TEXT,
    is_crisis_excluded INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE SET NULL,
    FOREIGN KEY (assistant_message_id) REFERENCES messages (id) ON DELETE SET NULL
);

CREATE TABLE IF NOT EXISTS learned_preferences (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL UNIQUE,
    learning_enabled INTEGER NOT NULL DEFAULT 1,
    preferences_json TEXT NOT NULL DEFAULT '{}',
    summary_text TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS global_response_guidance (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    guidance_key TEXT NOT NULL UNIQUE,
    guidance_text TEXT NOT NULL,
    support_count INTEGER NOT NULL DEFAULT 0,
    positive_rate REAL NOT NULL DEFAULT 0.0,
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS learning_job_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    exchanges_reviewed INTEGER NOT NULL DEFAULT 0,
    patterns_updated INTEGER NOT NULL DEFAULT 0,
    notes TEXT NOT NULL DEFAULT '',
    ran_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS conversation_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    conversation_id INTEGER,
    conversation_title TEXT NOT NULL DEFAULT 'Conversation',
    conversation_date TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL DEFAULT '',
    emotions_json TEXT NOT NULL DEFAULT '{}',
    estimated_intensity TEXT NOT NULL DEFAULT 'Low',
    concerns_json TEXT NOT NULL DEFAULT '{}',
    patterns_json TEXT NOT NULL DEFAULT '{}',
    suggestions_json TEXT NOT NULL DEFAULT '{}',
    risk_assessment_json TEXT NOT NULL DEFAULT '{}',
    limitations TEXT NOT NULL DEFAULT '',
    user_notes TEXT NOT NULL DEFAULT '',
    retain_sensitive INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE SET NULL
);
"""

INDEXES_SQL = """
CREATE UNIQUE INDEX IF NOT EXISTS idx_users_google_sub ON users (google_sub) WHERE google_sub IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations (user_id, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_conversations_guest ON conversations (guest_key, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages (conversation_id, id ASC);
CREATE INDEX IF NOT EXISTS idx_messages_user ON messages (user_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_analyses_user ON analyses (user_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_mood_logs_user ON mood_logs (user_id, log_date DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_journal_user ON journal_entries (user_id, entry_date DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_self_care_user ON self_care_logs (user_id, completed_date DESC, id DESC);
CREATE INDEX IF NOT EXISTS idx_conv_memories_user ON conversation_memories (user_id, status, updated_at DESC);
CREATE INDEX IF NOT EXISTS idx_learning_logs_user ON chat_learning_logs (user_id, id DESC);
CREATE INDEX IF NOT EXISTS idx_learning_logs_msg ON chat_learning_logs (assistant_message_id);
CREATE INDEX IF NOT EXISTS idx_conv_reports_user ON conversation_reports (user_id, updated_at DESC, id DESC);
"""


def _table_exists(db: sqlite3.Connection, table: str) -> bool:
    row = db.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _ensure_column(db: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    existing = {row["name"] for row in db.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in existing:
        db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def _migrate_legacy_tables(db: sqlite3.Connection) -> None:
    """Copy records from earlier Phase 1/2 tables (`chat_messages`, `dass_assessments`) once."""
    if _table_exists(db, "chat_messages"):
        msg_count = db.execute("SELECT COUNT(*) AS c FROM messages").fetchone()["c"]
        if msg_count == 0:
            legacy_cols = {
                row["name"] for row in db.execute("PRAGMA table_info(chat_messages)").fetchall()
            }
            conv_col = "conversation_id" if "conversation_id" in legacy_cols else "NULL"
            prob_col = "probabilities_json" if "probabilities_json" in legacy_cols else "NULL"
            llm_col = "llm_used" if "llm_used" in legacy_cols else "0"
            db.execute(
                f"""
                INSERT INTO messages (
                    conversation_id, user_id, role, content, predicted_stage,
                    confidence, probabilities_json, model_used, crisis_detected, llm_used, created_at
                )
                SELECT
                    {conv_col}, user_id, role, content, predicted_stage,
                    confidence, {prob_col}, model_used, crisis_detected, {llm_col}, created_at
                FROM chat_messages
                ORDER BY id ASC
                """
            )
        db.execute("DROP TABLE chat_messages")

    if _table_exists(db, "dass_assessments"):
        analyses_count = db.execute("SELECT COUNT(*) AS c FROM analyses").fetchone()["c"]
        if analyses_count == 0:
            db.execute(
                """
                INSERT INTO analyses (
                    user_id, source_type, text, emotions_json, scores_json, report, show_helpline, created_at
                )
                SELECT
                    user_id, 'dass', answers_json, '{}', results_json,
                    'Migrated DASS-21 assessment', show_helpline, created_at
                FROM dass_assessments
                ORDER BY id ASC
                """
            )
        db.execute("DROP TABLE dass_assessments")


def get_db() -> sqlite3.Connection:
    """Return a request-scoped SQLite connection."""
    if "db" not in g:
        db_path = Path(current_app.config["DATABASE_PATH"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        g.db = conn
    return g.db


def close_db(_exc: BaseException | None = None) -> None:
    """Close the request-scoped SQLite connection if open."""
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def init_db() -> None:
    """Create all 10 tables, migrate legacy tables if present, and build indexes."""
    db = get_db()
    db.executescript(TABLES_SQL)
    _ensure_column(db, "users", "auth_provider", "TEXT NOT NULL DEFAULT 'local'")
    _ensure_column(db, "users", "google_sub", "TEXT")
    _ensure_column(db, "users", "email_verified", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(db, "users", "avatar_url", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(db, "conversations", "guest_key", "TEXT")
    _ensure_column(db, "conversations", "updated_at", "TEXT")
    _ensure_column(db, "journal_entries", "mood", "TEXT NOT NULL DEFAULT ''")
    _migrate_legacy_tables(db)
    db.executescript(INDEXES_SQL)
    db.commit()


def init_app(app: Flask) -> None:
    """Register teardown handler and ensure schema exists on startup."""
    app.teardown_appcontext(close_db)
    with app.app_context():
        init_db()
