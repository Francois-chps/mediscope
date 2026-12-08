"""Use case: ingest the SmPCs of a data snapshot into the chunk store."""

from dataclasses import dataclass
from itertools import islice

from mediscope_ml.ingestion.domain.model import (
    DEFAULT_CHUNKING,
    ChunkingPolicy,
    EmbeddedChunk,
)
from mediscope_ml.ingestion.domain.ports import ChunkStore, Embedder, SmpcSource


@dataclass(frozen=True, slots=True)
class IngestionReport:
    smpcs_read: int
    chunks_stored: int


class IngestSmpcs:
    def __init__(
        self,
        source: SmpcSource,
        embedder: Embedder,
        store: ChunkStore,
        policy: ChunkingPolicy = DEFAULT_CHUNKING,
    ) -> None:
        self._source = source
        self._embedder = embedder
        self._store = store
        self._policy = policy

    def execute(self, limit: int | None = None) -> IngestionReport:
        """Ingest every SmPC, or only the first `limit` ones."""
        snapshot = self._source.snapshot
        smpcs_read = 0
        chunks_stored = 0

        for smpc in islice(self._source.fetch(), limit):
            smpcs_read += 1
            chunks = smpc.to_chunks(snapshot, self._policy)
            vectors = (
                self._embedder.embed([chunk.text_to_embed for chunk in chunks])
                if chunks
                else []
            )
            self._store.replace_smpc_chunks(
                smpc.cis_code,
                [
                    EmbeddedChunk(chunk=chunk, vector=tuple(vector))
                    for chunk, vector in zip(chunks, vectors, strict=True)
                ],
            )
            chunks_stored += len(chunks)

        return IngestionReport(smpcs_read=smpcs_read, chunks_stored=chunks_stored)
