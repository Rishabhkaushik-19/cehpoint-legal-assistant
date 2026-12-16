from pathlib import Path
from typing import Any
from qdrant_client import QdrantClient, models
from app.schemas.document import SectionChunk

COLLECTION_NAME = "indian_cyber_laws"


class QdrantStore:
    def __init__(self, storage_path: Path = Path("data/qdrant"), vector_size: int = 384) -> None:
        storage_path.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(storage_path))
        self.vector_size = vector_size
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if COLLECTION_NAME not in existing:
            self.client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

    def delete_by_act_slug(self, act_slug: str) -> None:
        self.client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="act_slug",
                            match=models.MatchValue(value=act_slug),
                        )
                    ]
                )
            ),
        )

    def upsert_chunks(self, chunks: list[SectionChunk], vectors: list[list[float]]) -> None:
        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector=vec,
                payload={
                    "act_slug": chunk.act_slug,
                    "act_title": chunk.act_title,
                    "chapter": chunk.chapter,
                    "section_num": chunk.section_num,
                    "heading": chunk.heading,
                    "text": chunk.text,
                },
            )
            for chunk, vec in zip(chunks, vectors)
        ]
        self.client.upsert(collection_name=COLLECTION_NAME, points=points)

    def search_dense(
        self,
        query_vector: list[float],
        limit: int = 8,
        act_slug: str | None = None,
    ) -> list[dict[str, Any]]:
        query_filter = None
        if act_slug:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="act_slug",
                        match=models.MatchValue(value=act_slug),
                    )
                ]
            )

        hits = self.client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
        ).points

        return [
            {
                "act_slug": h.payload["act_slug"],
                "act_title": h.payload["act_title"],
                "chapter": h.payload["chapter"],
                "section_num": h.payload["section_num"],
                "heading": h.payload["heading"],
                "matched_text": h.payload["text"],
                "dense_score": float(h.score),
            }
            for h in hits
        ]