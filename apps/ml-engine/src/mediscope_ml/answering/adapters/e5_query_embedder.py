"""QueryEmbedder running the ingestion's sentence-transformers model locally (ADR-003)."""

from typing import Any, Protocol

# Must be the model that embedded the chunks; e5 expects "query: " before questions
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
E5_QUERY_PREFIX = "query: "


class EncodingModel(Protocol):
    """The part of SentenceTransformer this adapter relies on."""

    def encode(self, sentences: list[str], *, normalize_embeddings: bool) -> Any: ...


class SentenceTransformerQueryEmbedder:
    """Embeds one question with the query prefix; the vector is L2-normalised."""

    def __init__(self, model: EncodingModel, *, query_prefix: str = "") -> None:
        self._model = model
        self._query_prefix = query_prefix

    @classmethod
    def load(
        cls, model_name: str = DEFAULT_MODEL, *, query_prefix: str = E5_QUERY_PREFIX
    ) -> "SentenceTransformerQueryEmbedder":
        """Load a model by name; downloads it on first use (optional `embedding` group)."""
        from sentence_transformers import SentenceTransformer

        return cls(
            SentenceTransformer(model_name, device="cpu"), query_prefix=query_prefix
        )

    def embed_query(self, text: str) -> tuple[float, ...]:
        (vector,) = self._model.encode(
            [self._query_prefix + text], normalize_embeddings=True
        )
        return tuple(float(value) for value in vector)
