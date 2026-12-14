from collections.abc import Iterator
from datetime import date
from pathlib import Path

import psycopg
import pytest

from mediscope_ml.ingestion.adapters.bdpm.source import BdpmSmpcSource
from mediscope_ml.ingestion.adapters.in_memory import DeterministicEmbedder
from mediscope_ml.ingestion.adapters.pgvector_store import PgVectorChunkStore
from mediscope_ml.ingestion.application.ingest_smpcs import IngestSmpcs
from mediscope_ml.ingestion.domain.model import (
    CisCode,
    DataSnapshot,
    EmbeddedChunk,
    SectionCode,
    Smpc,
    SmpcSection,
)

TABLE = "test_smpc_chunks"
DIMENSION = 4
SNAPSHOT = DataSnapshot(source="BDPM", exported_on=date(2022, 4, 15))
FIXTURE = Path(__file__).parents[1] / "fixtures" / "bdpm" / "CIS_RCP_sample.csv"


@pytest.fixture
def connection(database_url: str) -> Iterator[psycopg.Connection]:
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
        yield conn
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")


@pytest.fixture
def store(connection: psycopg.Connection) -> PgVectorChunkStore:
    store = PgVectorChunkStore(connection, table=TABLE)
    store.create_schema(DIMENSION)
    return store


def embedded_chunks(cis: str, *codes: SectionCode) -> list[EmbeddedChunk]:
    smpc = Smpc(
        cis_code=CisCode(cis),
        drug_name=f"Drug {cis}",
        revised_on=date(2009, 8, 17),
        sections=tuple(
            SmpcSection(code=code, text=f"Text of {code}") for code in codes
        ),
    )
    return [
        EmbeddedChunk(chunk=chunk, vector=(1.0, float(i), 0.0, 0.5))
        for i, chunk in enumerate(smpc.to_chunks(SNAPSHOT))
    ]


def rows(connection: psycopg.Connection) -> list[tuple[object, ...]]:
    return connection.execute(
        f"SELECT key, cis_code, drug_name, section_code, chunk_index, text,"
        f" smpc_revised_on, snapshot_source, snapshot_exported_on, embedding::text"
        f" FROM {TABLE} ORDER BY key"
    ).fetchall()


def test_stores_chunks_with_their_metadata(
    store: PgVectorChunkStore, connection: psycopg.Connection
) -> None:
    store.replace_smpc_chunks(
        CisCode("61266250"), embedded_chunks("61266250", SectionCode.POSOLOGY)
    )

    assert rows(connection) == [
        (
            "61266250:4.2:0",
            "61266250",
            "Drug 61266250",
            "4.2",
            0,
            "Text of 4.2",
            date(2009, 8, 17),
            "BDPM",
            date(2022, 4, 15),
            "[1,0,0,0.5]",
        )
    ]


def test_replacing_removes_stale_chunks_of_that_smpc_only(
    store: PgVectorChunkStore, connection: psycopg.Connection
) -> None:
    store.replace_smpc_chunks(
        CisCode("61266250"),
        embedded_chunks("61266250", SectionCode.POSOLOGY, SectionCode.INDICATIONS),
    )
    store.replace_smpc_chunks(
        CisCode("12345678"), embedded_chunks("12345678", SectionCode.POSOLOGY)
    )

    store.replace_smpc_chunks(
        CisCode("61266250"), embedded_chunks("61266250", SectionCode.POSOLOGY)
    )

    assert [row[0] for row in rows(connection)] == ["12345678:4.2:0", "61266250:4.2:0"]


def test_replacing_with_no_chunks_clears_the_smpc(
    store: PgVectorChunkStore, connection: psycopg.Connection
) -> None:
    store.replace_smpc_chunks(
        CisCode("61266250"), embedded_chunks("61266250", SectionCode.POSOLOGY)
    )

    store.replace_smpc_chunks(CisCode("61266250"), [])

    assert rows(connection) == []


def test_create_schema_is_idempotent(store: PgVectorChunkStore) -> None:
    store.create_schema(DIMENSION)


def test_nearest_chunk_is_found_through_the_hnsw_index(
    store: PgVectorChunkStore, connection: psycopg.Connection
) -> None:
    store.replace_smpc_chunks(
        CisCode("61266250"),
        embedded_chunks("61266250", SectionCode.POSOLOGY, SectionCode.INDICATIONS),
    )
    connection.execute("SET enable_seqscan = off")

    plan = connection.execute(
        f"EXPLAIN SELECT key FROM {TABLE} ORDER BY embedding <=> '[1,1,0,0.5]' LIMIT 1"
    ).fetchall()
    (nearest,) = connection.execute(
        f"SELECT key FROM {TABLE} ORDER BY embedding <=> '[1,1,0,0.5]' LIMIT 1"
    ).fetchone() or (None,)

    assert any("embedding_idx" in line for (line,) in plan)
    assert nearest == "61266250:4.1:0"  # second chunk, vector [1,1,0,0.5]


def test_ingests_bdpm_fixture_end_to_end(
    store: PgVectorChunkStore, connection: psycopg.Connection
) -> None:
    source = BdpmSmpcSource(FIXTURE, SNAPSHOT)

    report = IngestSmpcs(source, DeterministicEmbedder(DIMENSION), store).execute()
    report_again = IngestSmpcs(
        source, DeterministicEmbedder(DIMENSION), store
    ).execute()

    (count,) = connection.execute(f"SELECT count(*) FROM {TABLE}").fetchone() or (0,)
    assert report.chunks_stored > 0
    assert count == report.chunks_stored == report_again.chunks_stored
