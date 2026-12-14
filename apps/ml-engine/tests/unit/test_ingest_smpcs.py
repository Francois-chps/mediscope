from collections.abc import Sequence
from datetime import date

import pytest

from mediscope_ml.ingestion.adapters.in_memory import (
    DeterministicEmbedder,
    InMemoryChunkStore,
    InMemorySmpcSource,
)
from mediscope_ml.ingestion.application.ingest_smpcs import IngestionReport, IngestSmpcs
from mediscope_ml.ingestion.domain.model import (
    ChunkingPolicy,
    CisCode,
    DataSnapshot,
    SectionCode,
    Smpc,
    SmpcSection,
)

SNAPSHOT = DataSnapshot(source="iDoc Sante BDPM export", exported_on=date(2022, 4, 15))


def an_smpc(cis: str, *codes: SectionCode) -> Smpc:
    return Smpc(
        cis_code=CisCode(cis),
        drug_name=f"Drug {cis}",
        revised_on=date(2009, 8, 17),
        sections=tuple(
            SmpcSection(code=code, text=f"Text of {code}") for code in codes
        ),
    )


def ingest(
    *smpcs: Smpc,
    store: InMemoryChunkStore | None = None,
    embedder: DeterministicEmbedder | None = None,
) -> tuple[IngestionReport, InMemoryChunkStore]:
    store = store if store is not None else InMemoryChunkStore()
    use_case = IngestSmpcs(
        source=InMemorySmpcSource(SNAPSHOT, smpcs),
        embedder=embedder if embedder is not None else DeterministicEmbedder(),
        store=store,
    )
    return use_case.execute(), store


def test_stores_one_embedded_chunk_per_ingested_section() -> None:
    _, store = ingest(
        an_smpc("61266250", SectionCode.POSOLOGY, SectionCode.DRIVING),
        an_smpc("12345678", SectionCode.INTERACTIONS),
    )

    assert sorted(store.chunks) == ["12345678:4.5:0", "61266250:4.2:0"]


def test_reports_smpcs_read_and_chunks_stored() -> None:
    report, _ = ingest(
        an_smpc("61266250", SectionCode.POSOLOGY, SectionCode.CONTRAINDICATIONS),
        an_smpc("12345678", SectionCode.OVERDOSE),
    )

    assert report == IngestionReport(smpcs_read=2, chunks_stored=2)


def test_stops_after_the_limit() -> None:
    store = InMemoryChunkStore()
    use_case = IngestSmpcs(
        source=InMemorySmpcSource(
            SNAPSHOT,
            [
                an_smpc("61266250", SectionCode.POSOLOGY),
                an_smpc("12345678", SectionCode.POSOLOGY),
                an_smpc("87654321", SectionCode.POSOLOGY),
            ],
        ),
        embedder=DeterministicEmbedder(),
        store=store,
    )

    report = use_case.execute(limit=2)

    assert report == IngestionReport(smpcs_read=2, chunks_stored=2)
    assert sorted(store.chunks) == ["12345678:4.2:0", "61266250:4.2:0"]


def test_reports_progress_after_each_smpc() -> None:
    progress: list[IngestionReport] = []
    use_case = IngestSmpcs(
        source=InMemorySmpcSource(
            SNAPSHOT,
            [
                an_smpc("61266250", SectionCode.POSOLOGY, SectionCode.INDICATIONS),
                an_smpc("12345678", SectionCode.DRIVING),
            ],
        ),
        embedder=DeterministicEmbedder(),
        store=InMemoryChunkStore(),
    )

    use_case.execute(on_progress=progress.append)

    assert progress == [
        IngestionReport(smpcs_read=1, chunks_stored=2),
        IngestionReport(smpcs_read=2, chunks_stored=2),
    ]


def test_splits_sections_with_the_given_chunking_policy() -> None:
    smpc = Smpc(
        cis_code=CisCode("61266250"),
        drug_name="Drug 61266250",
        revised_on=date(2009, 8, 17),
        sections=(SmpcSection(code=SectionCode.POSOLOGY, text="One sentence. " * 20),),
    )
    store = InMemoryChunkStore()

    IngestSmpcs(
        source=InMemorySmpcSource(SNAPSHOT, [smpc]),
        embedder=DeterministicEmbedder(),
        store=store,
        policy=ChunkingPolicy(max_chars=100, overlap_chars=0),
    ).execute()

    assert len(store.chunks) > 1
    assert all(len(e.chunk.text) <= 100 for e in store.chunks.values())


def test_chunks_carry_the_source_snapshot() -> None:
    _, store = ingest(an_smpc("61266250", SectionCode.POSOLOGY))

    assert store.chunks["61266250:4.2:0"].chunk.snapshot == SNAPSHOT


class RecordingEmbedder(DeterministicEmbedder):
    def __init__(self) -> None:
        super().__init__()
        self.texts: list[str] = []

    def embed(self, texts: Sequence[str]) -> Sequence[tuple[float, ...]]:
        self.texts.extend(texts)
        return super().embed(texts)


def test_embeds_chunks_with_drug_name_and_section_heading() -> None:
    embedder = RecordingEmbedder()

    ingest(an_smpc("61266250", SectionCode.POSOLOGY), embedder=embedder)

    assert embedder.texts == [
        "Drug 61266250\n4.2 Posologie et mode d'administration\nText of 4.2"
    ]


def test_reingesting_does_not_duplicate_chunks() -> None:
    store = InMemoryChunkStore()
    smpc = an_smpc("61266250", SectionCode.POSOLOGY, SectionCode.INDICATIONS)

    ingest(smpc, store=store)
    ingest(smpc, store=store)

    assert len(store.chunks) == 2


def test_reingesting_removes_stale_chunks_of_the_smpc() -> None:
    store = InMemoryChunkStore()
    ingest(
        an_smpc("61266250", SectionCode.POSOLOGY, SectionCode.INDICATIONS),
        an_smpc("12345678", SectionCode.POSOLOGY),
        store=store,
    )

    ingest(an_smpc("61266250", SectionCode.POSOLOGY), store=store)

    assert sorted(store.chunks) == ["12345678:4.2:0", "61266250:4.2:0"]


def test_reingesting_an_smpc_without_chunks_clears_it() -> None:
    store = InMemoryChunkStore()
    ingest(an_smpc("61266250", SectionCode.POSOLOGY), store=store)

    ingest(an_smpc("61266250", SectionCode.DRIVING), store=store)

    assert store.chunks == {}


def test_does_not_call_embedder_when_nothing_to_ingest() -> None:
    embedder = DeterministicEmbedder()

    ingest(an_smpc("61266250", SectionCode.DRIVING), embedder=embedder)

    assert embedder.calls == 0


class MisbehavingEmbedder:
    """Returns one vector less than requested."""

    def embed(self, texts: Sequence[str]) -> Sequence[tuple[float, ...]]:
        return [(1.0,)] * (len(texts) - 1)


def test_fails_when_embedder_returns_wrong_number_of_vectors() -> None:
    use_case = IngestSmpcs(
        source=InMemorySmpcSource(
            SNAPSHOT,
            [an_smpc("61266250", SectionCode.POSOLOGY, SectionCode.INDICATIONS)],
        ),
        embedder=MisbehavingEmbedder(),
        store=InMemoryChunkStore(),
    )

    with pytest.raises(ValueError):
        use_case.execute()
