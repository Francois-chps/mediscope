"""Use case: find the SmPC passages relevant to a question."""

from mediscope_ml.answering.domain.model import AnsweringError, Passage, Question
from mediscope_ml.answering.domain.ports import PassageRetriever, QueryEmbedder
from mediscope_ml.ingestion.domain.model import SectionCode

MAX_PASSAGES = 50


class RetrievePassages:
    def __init__(
        self, embedder: QueryEmbedder, retriever: PassageRetriever, top_k: int = 5
    ) -> None:
        _check_top_k(top_k)
        self._embedder = embedder
        self._retriever = retriever
        self._top_k = top_k

    def execute(
        self,
        question: Question,
        sections: frozenset[SectionCode] | None = None,
        top_k: int | None = None,
    ) -> list[Passage]:
        """The `top_k` closest passages, optionally only in some sections."""
        limit = self._top_k if top_k is None else top_k
        _check_top_k(limit)
        vector = self._embedder.embed_query(question.text)
        return self._retriever.nearest(vector, limit=limit, sections=sections or None)


def _check_top_k(top_k: int) -> None:
    if not 1 <= top_k <= MAX_PASSAGES:
        raise AnsweringError(f"top_k must be between 1 and {MAX_PASSAGES}, got {top_k}")
