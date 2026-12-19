from app.embeddings.encoder import EmbeddingService
from app.storage.qdrant_store import QdrantStore
from app.storage.sqlite_db import get_connection
from app.retrieval.hybrid import HybridLegalRetriever

conn = get_connection()
retriever = HybridLegalRetriever(conn, EmbeddingService(), QdrantStore())

q = "If a company loses my leaked phone number and bank details because of poor cybersecurity, can I claim damages from them without naming any specific section?"

r = retriever.retrieve(q)
print(r["in_scope"], r["top_dense_score"], r["refusal_reason"])
print([(s["act_slug"], s["section_num"], s["dense_score"]) for s in r["sections"]])

# the raw scores the gate saw, even when it refused
vec = retriever.embedder.encode_query(q)
hits = retriever.qdrant.search_dense(vec, limit=12)
print([(h["act_slug"], h["section_num"], round(h["dense_score"], 3)) for h in hits])