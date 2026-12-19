# app/embeddings/reranker.py
from sentence_transformers import CrossEncoder


class LegalReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        # Downloads once to ~/.cache/huggingface; runs fine on CPU/MPS on MacBook Air
        self.model = CrossEncoder(model_name, max_length=512)

    def rerank(
        self,
        query: str,
        sections: list[dict],
        top_k: int = 5,
    ) -> list[dict]:
        """Score (query, heading + body_text) pairs and return top_k sorted descending."""
        if not sections:
            return []

        pairs = [
            (query, f"{s.get('heading', '')}\n{s.get('body_text', '')[:1800]}")
            for s in sections
        ]
        scores = self.model.predict(pairs)

        for section, score in zip(sections, scores):
            section["rerank_score"] = round(float(score), 4)

        return sorted(sections, key=lambda s: s["rerank_score"], reverse=True)[:top_k]