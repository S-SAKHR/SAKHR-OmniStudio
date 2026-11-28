import os
import sqlite3
from datetime import datetime, timezone

DB_PATH = os.path.join("data", "sakhr_cache.db")


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS transcripts (
            cache_key TEXT PRIMARY KEY,
            source_type TEXT NOT NULL,
            transcript_text TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_transcripts_created ON transcripts(created_at DESC);"
    )
    return conn


def get_cached_transcript(cache_key: str) -> str | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT transcript_text FROM transcripts WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
    return row[0] if row else None


def save_cached_transcript(cache_key: str, source_type: str, text: str) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO transcripts (cache_key, source_type, transcript_text, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                source_type = excluded.source_type,
                transcript_text = excluded.transcript_text,
                created_at = excluded.created_at
            """,
            (cache_key, source_type, text, now),
        )


def list_recent_transcripts(limit: int = 30) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT cache_key, source_type, length(transcript_text), created_at
            FROM transcripts
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [
        {
            "cache_key": r[0],
            "source_type": r[1],
            "chars": r[2],
            "created_at": r[3],
        }
        for r in rows
    ]
