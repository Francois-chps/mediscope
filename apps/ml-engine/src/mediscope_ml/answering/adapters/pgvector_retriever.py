"""PassageRetriever on the pgvector chunk table written by ingestion (see ADR-004)."""

from collections.abc import Sequence
from datetime import date

import psycopg
from psycopg import sql

from mediscope_ml.answering.domain.model import Passage
from mediscope_ml.ingestion.domain.model import CisCode, DataSnapshot, SectionCode

TABLE = "smpc_chunks"  # same table as the ingestion store
# Candidates the HNSW index explores per query: pgvector default (ADR-004),
# raised to the limit when it is larger, or fewer rows would come back
EF_SEARCH = 40

_SELECT = sql.SQL("""
SELECT key, cis_code, drug_name, section_code, text, smpc_revised_on,
       snapshot_source, snapshot_exported_on, embedding <=> %(vector)s::vector
FROM {table}
{where}
ORDER BY embedding <=> %(vector)s::vector
LIMIT %(limit)s
""")
_IN_SECTIONS = sql.SQL("WHERE section_code = ANY(%(sections)s)")


class PgVectorPassageRetriever:
    """Approximate nearest neighbours through the HNSW index, cosine distance.

    With a section filter, pgvector >= 0.8 keeps scanning the index until it has
    `limit` matching rows (iterative scan); older versions may return fewer rows.
    """

    def __init__(self, connection: psycopg.Connection, table: str = TABLE) -> None:
        self._connection = connection
        self._table = table
        self._iterative_scan = _supports_iterative_scan(connection)

    @classmethod
    def connect(cls, dsn: str, table: str = TABLE) -> "PgVectorPassageRetriever":
        return cls(psycopg.connect(dsn, autocommit=True), table)

    def nearest(
        self,
        vector: Sequence[float],
        *,
        limit: int,
        sections: frozenset[SectionCode] | None = None,
    ) -> list[Passage]:
        query = _SELECT.format(
            table=sql.Identifier(self._table),
            where=_IN_SECTIONS if sections else sql.SQL(""),
        )
        params = {
            "vector": "[" + ",".join(repr(float(v)) for v in vector) + "]",
            "limit": limit,
            "sections": sorted(str(code) for code in sections or ()),
        }
        with self._connection.transaction(), self._connection.cursor() as cursor:
            cursor.execute(
                sql.SQL("SET LOCAL hnsw.ef_search = {}").format(
                    sql.Literal(max(EF_SEARCH, limit))
                )
            )
            if sections and self._iterative_scan:
                cursor.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            rows = cursor.execute(query, params).fetchall()
        return [_passage(row) for row in rows]

    def close(self) -> None:
        self._connection.close()


def _passage(row: tuple[object, ...]) -> Passage:
    key, cis, name, section, text, revised, source, exported, distance = row
    if not (
        isinstance(revised, date)
        and isinstance(exported, date)
        and isinstance(distance, float)
    ):
        raise TypeError(f"Unexpected row types for chunk {key!r}")
    return Passage(
        key=str(key),
        cis_code=CisCode(str(cis)),
        drug_name=str(name),
        section_code=SectionCode(str(section)),
        text=str(text),
        smpc_revised_on=revised,
        snapshot=DataSnapshot(source=str(source), exported_on=exported),
        score=1.0 - distance,
    )


def _supports_iterative_scan(connection: psycopg.Connection) -> bool:
    row = connection.execute(
        "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
    ).fetchone()
    if row is None:
        return False
    major, minor = (int(part) for part in str(row[0]).split(".")[:2])
    return (major, minor) >= (0, 8)
