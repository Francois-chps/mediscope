from collections.abc import Iterator
from datetime import date

import psycopg
import pytest

from mediscope_ml.answering.adapters.pgvector_retriever import PgVectorPassageRetriever
from mediscope_ml.ingestion.adapters.pgvector_store import PgVectorChunkStore
from mediscope_ml.ingestion.domain.model import (
    CisCode,
    DataSnapshot,
    EmbeddedChunk,
    SectionCode,
    Smpc,
    SmpcSection,
)

TABLE = "test_retriever_chunks"
SNAPSHOT = DataSnapshot(source="BDPM", exported_on=date(2022, 4, 15))
# One chunk per ingested section, each pointing in its own direction
VECTORS = {
    SectionCode.INDICATIONS: (1.0, 0.0, 0.0),
    SectionCode.POSOLOGY: (0.9, 0.1, 0.0),
    SectionCode.PREGNANCY: (0.0, 1.0, 0.0),
    SectionCode.ADVERSE_EFFECTS: (0.0, 0.0, 1.0),
}


@pytest.fixture
def retriever(database_url: str) -> Iterator[PgVectorPassageRetriever]:
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
        store = PgVectorChunkStore(conn, table=TABLE)
        store.create_schema(dimension=3)
        smpc = Smpc(
            cis_code=CisCode("68634000"),
            drug_name="ADVIL 200 mg, comprimé enrobé",
            revised_on=date(2021, 3, 1),
            sections=tuple(
                SmpcSection(code=code, text=f"Text of {code}") for code in VECTORS
            ),
        )
        store.replace_smpc_chunks(
            smpc.cis_code,
            [
                EmbeddedChunk(chunk=chunk, vector=VECTORS[chunk.section_code])
                for chunk in smpc.to_chunks(SNAPSHOT)
            ],
        )
        yield PgVectorPassageRetriever(conn, table=TABLE)
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")


def test_returns_the_nearest_passages_with_their_citation(
    retriever: PgVectorPassageRetriever,
) -> None:
    passages = retriever.nearest((1.0, 0.0, 0.0), limit=2)

    assert [p.key for p in passages] == ["68634000:4.1:0", "68634000:4.2:0"]
    first = passages[0]
    assert first.cis_code == CisCode("68634000")
    assert first.drug_name == "ADVIL 200 mg, comprimé enrobé"
    assert first.section_code == SectionCode.INDICATIONS
    assert first.text == "Text of 4.1"
    assert first.smpc_revised_on == date(2021, 3, 1)
    assert first.snapshot == SNAPSHOT
    assert first.score == pytest.approx(1.0)
    assert passages[1].score < first.score


def test_searches_only_the_given_sections(retriever: PgVectorPassageRetriever) -> None:
    passages = retriever.nearest(
        (1.0, 0.0, 0.0),
        limit=5,
        sections=frozenset({SectionCode.PREGNANCY, SectionCode.ADVERSE_EFFECTS}),
    )

    assert sorted(p.section_code for p in passages) == [
        SectionCode.PREGNANCY,
        SectionCode.ADVERSE_EFFECTS,
    ]


def test_limit_caps_the_number_of_passages(retriever: PgVectorPassageRetriever) -> None:
    assert len(retriever.nearest((0.0, 1.0, 0.0), limit=1)) == 1
