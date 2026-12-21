import sqlite3
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/legal_assistant.db")


def get_connection(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    conn = get_connection(db_path)
    with conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                act_slug TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                filename TEXT NOT NULL,
                source_type TEXT NOT NULL DEFAULT 'pdf',
                section_count INTEGER NOT NULL DEFAULT 0,
                uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS sections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                act_slug TEXT NOT NULL,
                chapter TEXT NOT NULL DEFAULT 'General',
                section_num TEXT NOT NULL,
                heading TEXT NOT NULL,
                body_text TEXT NOT NULL,
                order_index INTEGER NOT NULL,
                UNIQUE(act_slug, section_num),
                FOREIGN KEY (act_slug) REFERENCES documents(act_slug) ON DELETE CASCADE
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS sections_fts USING fts5(
                act_slug UNINDEXED,
                section_num,
                heading,
                body_text,
                content='sections',
                content_rowid='id'
            );

            CREATE TRIGGER IF NOT EXISTS sections_ai AFTER INSERT ON sections BEGIN
                INSERT INTO sections_fts(rowid, act_slug, section_num, heading, body_text)
                VALUES (new.id, new.act_slug, new.section_num, new.heading, new.body_text);
            END;

            CREATE TRIGGER IF NOT EXISTS sections_ad AFTER DELETE ON sections BEGIN
                INSERT INTO sections_fts(sections_fts, rowid, act_slug, section_num, heading, body_text)
                VALUES ('delete', old.id, old.act_slug, old.section_num, old.heading, old.body_text);
            END;

            CREATE TABLE IF NOT EXISTS threads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                matter_title TEXT NOT NULL,
                client_ref TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS thread_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer_markdown TEXT NOT NULL,
                status TEXT NOT NULL, -- 'answered' | 'not_found'
                citations_json TEXT NOT NULL DEFAULT '[]',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (thread_id) REFERENCES threads(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS pinned_sections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id INTEGER NOT NULL,
                act_slug TEXT NOT NULL,
                section_num TEXT NOT NULL,
                note TEXT DEFAULT '',
                pinned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(thread_id, act_slug, section_num),
                FOREIGN KEY (thread_id) REFERENCES threads(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                status TEXT NOT NULL,
                latency_ms INTEGER NOT NULL,
                model_used TEXT NOT NULL,
                cited_count INTEGER NOT NULL DEFAULT 0,
                error_detail TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
    conn.close()


def search_sections_fts(
    conn: sqlite3.Connection, query: str, limit: int = 8
) -> list[dict[str, Any]]:
    clean_q = " ".join(
        token for token in query.replace('"', "").split() if token.isalnum()
    )
    if not clean_q:
        return []
    fts_expr = " OR ".join(f'"{tok}"*' for tok in clean_q.split()[:10])
    rows = conn.execute(
        """
        SELECT s.id, s.act_slug, d.title AS act_title, s.chapter,
               s.section_num, s.heading, s.body_text,
               bm25(sections_fts) AS fts_score
        FROM sections_fts
        JOIN sections s ON sections_fts.rowid = s.id
        JOIN documents d ON s.act_slug = d.act_slug
        WHERE sections_fts MATCH ?
        ORDER BY fts_score
        LIMIT ?
        """,
        (fts_expr, limit),
    ).fetchall()
    return [dict(r) for r in rows]


def delete_thread(conn: sqlite3.Connection, thread_id: int) -> bool:
    with conn:
        cur = conn.execute("DELETE FROM threads WHERE id = ?", (thread_id,))
    return cur.rowcount > 0