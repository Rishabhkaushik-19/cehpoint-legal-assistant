import sqlite3
from pathlib import Path
from typing import Any

from app.ingestion.chunker import chunk_parsed_document
from app.ingestion.parser import parse_document
from app.schemas.document import ParsedActDocument


def save_document_to_sqlite(
    conn: sqlite3.Connection, doc: ParsedActDocument
) -> int:
    with conn:
        # Remove existing record if re-ingesting the same act_slug
        conn.execute("DELETE FROM documents WHERE act_slug = ?", (doc.act_slug,))
        conn.execute(
            """
            INSERT INTO documents (act_slug, title, filename, source_type, section_count)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                doc.act_slug,
                doc.title,
                doc.filename,
                doc.source_type,
                len(doc.sections),
            ),
        )
        conn.executemany(
            """
            INSERT INTO sections (act_slug, chapter, section_num, heading, body_text, order_index)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    s.act_slug,
                    s.chapter,
                    s.section_num,
                    s.heading,
                    s.body_text,
                    s.order_index,
                )
                for s in doc.sections
            ],
        )
    return len(doc.sections)


def ingest_file(
    file_path: Path,
    conn: sqlite3.Connection,
    embedder: Any,
    qdrant_store: Any,
    act_slug: str | None = None,
    title: str | None = None,
) -> dict[str, Any]:
    doc = parse_document(file_path, act_slug=act_slug, title=title)
    sections_saved = save_document_to_sqlite(conn, doc)

    chunks = chunk_parsed_document(doc)
    if chunks:
        # Delete stale vectors for this act_slug before upserting
        qdrant_store.delete_by_act_slug(doc.act_slug)
        vectors = embedder.encode([c.text for c in chunks])
        qdrant_store.upsert_chunks(chunks, vectors)

    return {
        "act_slug": doc.act_slug,
        "title": doc.title,
        "sections_parsed": sections_saved,
        "chunks_indexed": len(chunks),
    }


def preload_corpus_if_empty(
    corpus_dir: Path,
    conn: sqlite3.Connection,
    embedder: Any,
    qdrant_store: Any,
) -> list[dict[str, Any]]:
    existing_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    if existing_count > 0:
        return []

    results: list[dict[str, Any]] = []
    if not corpus_dir.exists():
        return results

    files = sorted(
        p for p in corpus_dir.iterdir() if p.suffix.lower() in {".pdf", ".html", ".htm"}
    )
    for file_path in files:
        summary = ingest_file(file_path, conn, embedder, qdrant_store)
        results.append(summary)

    return results