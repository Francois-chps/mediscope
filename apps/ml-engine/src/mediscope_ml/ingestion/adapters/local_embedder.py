"""Embedder adapter running a sentence-transformers model locally (see ADR-003)."""

from collections.abc import Sequence
from typing import Any, Protocol

# Chosen in ADR-003. e5 models expect "passage: " before documents, "query: " before questions.
DEFAULT_MODEL = "intfloat/multilingual-e5-small"
E5_PASSAGE_PREFIX = "passage: "


class EncodingModel(Protocol):
    """The part of SentenceTransformer this adapter relies on."""

    def encode(
        self, sentences: list[str], *, batch_size: int, normalize_embeddings: bool
    ) -> Any: ...


class SentenceTransformerEmbedder:
    """Embeds passages in batches, with the passage prefix the model expects.

    Vectors are L2-normalised, so cosine similarity is a plain dot product.
    """

    def __init__(
        self, model: EncodingModel, *, passage_prefix: str = "", batch_size: int = 16
    ) -> None:
        self._model = model
        self._passage_prefix = passage_prefix
        self._batch_size = batch_size

    @classmethod
    def load(
        cls,
        model_name: str = DEFAULT_MODEL,
        *,
        passage_prefix: str = E5_PASSAGE_PREFIX,
        batch_size: int = 16,
    ) -> "SentenceTransformerEmbedder":
        """Load a model by name; downloads it on first use (optional `embedding` group)."""
        from sentence_transformers import SentenceTransformer

        return cls(
            SentenceTransformer(model_name, device="cpu"),
            passage_prefix=passage_prefix,
            batch_size=batch_size,
        )

    def embed(self, texts: Sequence[str]) -> Sequence[tuple[float, ...]]:
        if not texts:
            return []
        vectors = self._model.encode(
            [self._passage_prefix + text for text in texts],
            batch_size=self._batch_size,
            normalize_embeddings=True,
        )
        return [tuple(float(value) for value in vector) for vector in vectors]
