"""In-memory adapters: no I/O, used for tests and dry runs."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from mediscope_ml.answering.domain.model import Passage
from mediscope_ml.ingestion.domain.model import SectionCode


class FixedQueryEmbedder:
    """Returns the vector registered for each question text."""

    def __init__(self, vectors: Mapping[str, tuple[float, ...]]) -> None:
        self._vectors = dict(vectors)
        self.queries: list[str] = []

    def embed_query(self, text: str) -> tuple[float, ...]:
        self.queries.append(text)
        return self._vectors[text]


class InMemoryPassageRetriever:
    """Exact cosine search over a few passages and their vectors."""

    def __init__(self, passages: Sequence[tuple[Passage, tuple[float, ...]]]) -> None:
        self._passages = list(passages)

    def nearest(
        self,
        vector: Sequence[float],
        *,
        limit: int,
        sections: frozenset[SectionCode] | None = None,
    ) -> list[Passage]:
        scored = [
            replace(passage, score=_cosine(vector, stored))
            for passage, stored in self._passages
            if sections is None or passage.section_code in sections
        ]
        return sorted(scored, key=lambda p: p.score, reverse=True)[:limit]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.hypot(*a) * math.hypot(*b)
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0
