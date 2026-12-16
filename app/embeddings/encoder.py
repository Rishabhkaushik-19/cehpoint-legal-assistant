from sentence_transformers import SentenceTransformer

DEFAULT_EMBED_MODEL = "BAAI/bge-small-en-v1.5"


class EmbeddingService:
    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_embedding_dimension()

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def encode_query(self, query: str) -> list[float]:
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        return self.encode([prefixed])[0]
