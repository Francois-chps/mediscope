"""ChunkStore adapter on PostgreSQL with pgvector (see ADR-004)."""

from collections.abc import Sequence

import psycopg
from psycopg import sql

from mediscope_ml.ingestion.domain.model import CisCode, EmbeddedChunk

TABLE = "smpc_chunks"

# HNSW parameters are justified in ADR-004 (338,518 chunks x 384 dimensions).
_SCHEMA = sql.SQL("""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS {table} (
    key text PRIMARY KEY,
    cis_code char(8) NOT NULL,
    drug_name text NOT NULL,
    section_code text NOT NULL,
    chunk_index integer NOT NULL,
    text text NOT NULL,
    smpc_revised_on date NOT NULL,
    snapshot_source text NOT NULL,
    snapshot_exported_on date NOT NULL,
    embedding vector({dimension}) NOT NULL
);
CREATE INDEX IF NOT EXISTS {cis_index} ON {table} (cis_code);
CREATE INDEX IF NOT EXISTS {vector_index} ON {table}
    USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
""")
_DELETE = sql.SQL("DELETE FROM {table} WHERE cis_code = %s")
_INSERT = sql.SQL("""
INSERT INTO {table} (
    key, cis_code, drug_name, section_code, chunk_index, text,
    smpc_revised_on, snapshot_source, snapshot_exported_on, embedding
) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
""")


class PgVectorChunkStore:
    """Replaces each SmPC's chunks in one transaction: delete its rows, insert the new.

    Vectors are sent as pgvector text literals, so no extra client library is needed.
    """

    def __init__(self, connection: psycopg.Connection, table: str = TABLE) -> None:
        self._connection = connection
        self._table = table

    @classmethod
    def connect(cls, dsn: str, table: str = TABLE) -> "PgVectorChunkStore":
        return cls(psycopg.connect(dsn, autocommit=True), table)

    def create_schema(self, dimension: int) -> None:
        """Create the extension, table and indexes if missing (idempotent)."""
        query = _SCHEMA.format(
            table=sql.Identifier(self._table),
            dimension=sql.Literal(dimension),
            cis_index=sql.Identifier(f"{self._table}_cis_code_idx"),
            vector_index=sql.Identifier(f"{self._table}_embedding_idx"),
        )
        with self._connection.transaction():
            self._connection.execute(query)

    def replace_smpc_chunks(
        self, cis_code: CisCode, chunks: Sequence[EmbeddedChunk]
    ) -> None:
        table = sql.Identifier(self._table)
        with self._connection.transaction(), self._connection.cursor() as cursor:
            cursor.execute(_DELETE.format(table=table), (str(cis_code),))
            cursor.executemany(
                _INSERT.format(table=table), [_row(embedded) for embedded in chunks]
            )

    def close(self) -> None:
        self._connection.close()


def _row(embedded: EmbeddedChunk) -> tuple[object, ...]:
    chunk = embedded.chunk
    return (
        chunk.key,
        str(chunk.cis_code),
        chunk.drug_name,
        str(chunk.section_code),
        chunk.index,
        chunk.text,
        chunk.smpc_revised_on,
        chunk.snapshot.source,
        chunk.snapshot.exported_on,
        _vector_literal(embedded.vector),
    )


def _vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(repr(value) for value in vector) + "]"
