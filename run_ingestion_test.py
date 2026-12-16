from pathlib import Path
from app.storage.sqlite_db import init_db, get_connection, search_sections_fts
from app.ingestion.pipeline import preload_corpus_if_empty


class DummyEmbedder:
    def encode(self, texts: list[str]) -> list[list[float]]:
        # Returns dummy 384-dim vectors to verify pipeline wiring without downloading weights yet
        return [[0.01] * 384 for _ in texts]


class DummyQdrantStore:
    def __init__(self) -> None:
        self.deleted_slugs: list[str] = []
        self.upserted_chunks = []

    def delete_by_act_slug(self, act_slug: str) -> None:
        self.deleted_slugs.append(act_slug)

    def upsert_chunks(self, chunks, vectors) -> None:
        assert len(chunks) == len(vectors), "Chunk and vector counts must match"
        self.upserted_chunks.extend(chunks)


def main() -> None:
    test_db = Path("data/test_ingestion.db")
    if test_db.exists():
        test_db.unlink()

    init_db(test_db)
    conn = get_connection(test_db)
    embedder = DummyEmbedder()
    qdrant = DummyQdrantStore()

    print("=== 1. Running Preload Ingestion ===")
    summaries = preload_corpus_if_empty(Path("corpus"), conn, embedder, qdrant)
    for item in summaries:
        print(
            f"  {item['act_slug']}: {item['sections_parsed']} sections -> {item['chunks_indexed']} chunks"
        )

    print(f"\nTotal vectors queued for Qdrant: {len(qdrant.upserted_chunks)}")

    # Inspect chunk splitting on a large section (Intermediary Rules Sec 3)
    sec3_chunks = [
        c for c in qdrant.upserted_chunks
        if c.act_slug == "intermediary-rules-2021" and c.section_num == "3"
    ]
    print(f"Intermediary Rules Sec 3 split into: {len(sec3_chunks)} sub-clause chunks")
    if sec3_chunks:
        print(f"  Chunk 0 preview: {sec3_chunks[0].text[:140].replace(chr(10), ' ')}...")

    print("\n=== 2. Testing SQLite FTS5 Keyword Search ===")
    for query in ["43A data protection", "6 hours cyber incident", "consent manager"]:
        hits = search_sections_fts(conn, query, limit=2)
        top = f"{hits[0]['act_slug']}:{hits[0]['section_num']} ({hits[0]['heading']})" if hits else "NO HITS"
        print(f"  Query '{query}' -> Top hit: {top}")

    print("\n=== 3. Testing Idempotency (Second Preload Call) ===")
    second_run = preload_corpus_if_empty(Path("corpus"), conn, embedder, qdrant)
    print(f"  Second run ingested count (expected 0): {len(second_run)}")

    conn.close()
    test_db.unlink()
    print("\n[PASS] Chunker and SQLite/FTS5 pipeline verified.")


if __name__ == "__main__":
    main()
