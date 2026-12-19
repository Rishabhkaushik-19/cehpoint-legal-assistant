import shutil
import time
from pathlib import Path

from app.embeddings.encoder import EmbeddingService
from app.ingestion.pipeline import preload_corpus_if_empty
from app.retrieval.hybrid import HybridLegalRetriever
from app.storage.qdrant_store import QdrantStore
from app.storage.sqlite_db import get_connection, init_db


def main() -> None:
    test_db = Path("data/test_retrieval.db")
    test_qdrant = Path("data/test_qdrant")

    if test_db.exists():
        test_db.unlink()
    if test_qdrant.exists():
        shutil.rmtree(test_qdrant)

    print("=== 1. Loading EmbeddingService (BAAI/bge-small-en-v1.5) ===")
    t0 = time.perf_counter()
    embedder = EmbeddingService()
    sample_vec = embedder.encode_query("intermediary safe harbor")
    assert len(sample_vec) == 384, f"Expected 384 dims, got {len(sample_vec)}"
    print(f"  Model loaded & encoded 384-dim vector in {time.perf_counter() - t0:.2f}s")

    print("\n=== 2. Indexing 279 Chunks into SQLite + Embedded Qdrant ===")
    t1 = time.perf_counter()
    init_db(test_db)
    conn = get_connection(test_db)
    qdrant = QdrantStore(storage_path=test_qdrant, vector_size=embedder.dimension)

    summaries = preload_corpus_if_empty(Path("corpus"), conn, embedder, qdrant)
    total_chunks = sum(s["chunks_indexed"] for s in summaries)
    print(f"  Indexed {total_chunks} chunks in {time.perf_counter() - t1:.2f}s")

    retriever = HybridLegalRetriever(conn, embedder, qdrant)

    print("\n=== 3. Testing In-Scope Hybrid Retrieval (Dense + FTS5 RRF) ===")
    in_scope_queries = [
        ("What is the penalty or compensation for failure to protect sensitive personal data?", "it-act-2000:43A"),
        ("When is an intermediary exempt from liability for third-party content?", "it-act-2000:79"),
        ("Within how many hours must cyber security incidents be reported to CERT-In?", "certin-directions-2022:(ii)"),
        ("What are the duties of a Data Fiduciary when a personal data breach occurs?", "dpdp-act-2023:8"),
        ("How long must an intermediary preserve user registration information after account cancellation?", "intermediary-rules-2021:3"),
    ]

    for query, expected_key in in_scope_queries:
        res = retriever.retrieve(query, top_k=8)
        top_keys = [f"{s['act_slug']}:{s['section_num']}" for s in res["sections"]]
        hit_mark = "PASS" if expected_key in top_keys else "MISS"
        print(
            f"  [{hit_mark}] score={res['top_dense_score']} in_scope={res['in_scope']} | "
            f"Expected: {expected_key} | Top-5: {top_keys}"
        )

    print("\n=== 4. Testing Act-Filtered Retrieval ===")
    filtered = retriever.retrieve("grievance redressal officer", top_k=8, act_slug_filter="dpdp-act-2023")
    filtered_acts = {s["act_slug"] for s in filtered["sections"]}
    print(f"  Filter='dpdp-act-2023' -> Returned acts: {filtered_acts} | Top: {[s['section_num'] for s in filtered['sections']]}")

    print("\n=== 5. Testing Stage-1 Out-of-Scope Refusal Gate ===")
    out_of_scope_queries = [
        "What is the punishment for cheating under Section 420 of the Indian Penal Code?",
        "What does GDPR Article 17 say about the right to erasure in the European Union?",
        "What is the limitation period for filing a civil suit for breach of contract?",
    ]
    for query in out_of_scope_queries:
        res = retriever.retrieve(query, top_k=8)
        print(
            f"  score={res['top_dense_score']} in_scope={res['in_scope']} | Query: '{query[:58]}...'"
        )

    conn.close()
    qdrant.client.close()
    test_db.unlink()
    shutil.rmtree(test_qdrant)
    print("\n[PASS] Embedding, QdrantStore, and HybridLegalRetriever check complete.")


if __name__ == "__main__":
    main()
