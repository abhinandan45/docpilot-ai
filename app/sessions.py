import json
import sqlite3
from datetime import datetime
from typing import List, Dict
from app.config import settings

def init_session_db():
    conn = sqlite3.connect(settings.UI_HISTORY_DB)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT,
            updated_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            sources TEXT,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_message(session_id: str, role: str, content: str, sources: List[str] = None):
    init_session_db()
    conn = sqlite3.connect(settings.UI_HISTORY_DB)
    cur = conn.cursor()
    now = datetime.now().isoformat()

    # Check if session exists; if not, create with first user message as title
    cur.execute("SELECT title FROM sessions WHERE session_id = ?", (session_id,))
    row = cur.fetchone()
    if not row:
        title = (content[:38] + "...") if len(content) > 38 else content
        cur.execute(
            "INSERT INTO sessions (session_id, title, updated_at) VALUES (?, ?, ?)",
            (session_id, title, now)
        )
    else:
        cur.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (now, session_id))

    cur.execute(
        "INSERT INTO chat_messages (session_id, role, content, sources, created_at) VALUES (?, ?, ?, ?, ?)",
        (session_id, role, content, json.dumps(sources or []), now)
    )
    conn.commit()
    conn.close()

def list_sessions() -> List[Dict]:
    init_session_db()
    conn = sqlite3.connect(settings.UI_HISTORY_DB)
    cur = conn.cursor()
    cur.execute("SELECT session_id, title, updated_at FROM sessions ORDER BY updated_at DESC")
    rows = cur.fetchall()
    conn.close()
    return [{"session_id": r[0], "title": r[1], "updated_at": r[2]} for r in rows]

def get_session_messages(session_id: str) -> List[Dict]:
    init_session_db()
    conn = sqlite3.connect(settings.UI_HISTORY_DB)
    cur = conn.cursor()
    cur.execute(
        "SELECT role, content, sources FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
        (session_id,)
    )
    rows = cur.fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1], "sources": json.loads(r[2])} for r in rows]

def delete_session(session_id: str):
    init_session_db()
    conn = sqlite3.connect(settings.UI_HISTORY_DB)
    cur = conn.cursor()
    cur.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
    cur.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    conn.commit()
    conn.close()
