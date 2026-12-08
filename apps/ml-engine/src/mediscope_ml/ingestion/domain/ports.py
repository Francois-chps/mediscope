"""Ports of the ingestion context.

They describe what the use case needs from the outside world,
in domain terms, without saying how it is done.
"""

from collections.abc import Iterable, Sequence
from typing import Protocol

from mediscope_ml.ingestion.domain.model import (
    CisCode,
    DataSnapshot,
    EmbeddedChunk,
    Smpc,
)


class SmpcSource(Protocol):
    """Provides the SmPCs of a data snapshot."""

    @property
    def snapshot(self) -> DataSnapshot: ...

    def fetch(self) -> Iterable[Smpc]:
        """Yield SmPCs one by one (sources may be too large to fit in memory)."""
        ...


class Embedder(Protocol):
    """Turns texts into embedding vectors."""

    def embed(self, texts: Sequence[str]) -> Sequence[tuple[float, ...]]:
        """Return exactly one vector per text, in the same order."""
        ...


class ChunkStore(Protocol):
    """Persists embedded chunks."""

    def replace_smpc_chunks(
        self, cis_code: CisCode, chunks: Sequence[EmbeddedChunk]
    ) -> None:
        """Make `chunks` the only stored chunks of this SmPC (`chunk.key` is identity).

        Chunks left from a previous ingestion (e.g. a longer section) are removed.
        """
        ...
