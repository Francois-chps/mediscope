"""Ports of the answering context."""

from collections.abc import Sequence
from typing import Protocol

from mediscope_ml.answering.domain.model import Passage
from mediscope_ml.ingestion.domain.model import SectionCode


class QueryEmbedder(Protocol):
    """Turns a question into a vector comparable with the stored chunks."""

    def embed_query(self, text: str) -> tuple[float, ...]: ...


class PassageRetriever(Protocol):
    """Finds the stored passages closest to a vector."""

    def nearest(
        self,
        vector: Sequence[float],
        *,
        limit: int,
        sections: frozenset[SectionCode] | None = None,
    ) -> list[Passage]:
        """At most `limit` passages, closest first, only in `sections` when given."""
        ...
