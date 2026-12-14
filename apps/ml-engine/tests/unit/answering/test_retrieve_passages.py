from datetime import date

import pytest

from mediscope_ml.answering.adapters.in_memory import (
    FixedQueryEmbedder,
    InMemoryPassageRetriever,
)
from mediscope_ml.answering.application.retrieve_passages import RetrievePassages
from mediscope_ml.answering.domain.model import AnsweringError, Passage, Question
from mediscope_ml.ingestion.domain.model import CisCode, DataSnapshot, SectionCode

QUESTION = Question("Peut-on prendre de l'ibuprofène pendant la grossesse ?")
SNAPSHOT = DataSnapshot(source="BDPM", exported_on=date(2022, 4, 15))


def a_passage(key: str, section: SectionCode) -> Passage:
    return Passage(
        key=key,
        cis_code=CisCode(key.split(":")[0]),
        drug_name="ADVIL 200 mg, comprimé enrobé",
        section_code=section,
        text=f"Text of {key}",
        smpc_revised_on=date(2021, 3, 1),
        snapshot=SNAPSHOT,
        score=0.0,
    )


def use_case(top_k: int = 5) -> tuple[RetrievePassages, FixedQueryEmbedder]:
    embedder = FixedQueryEmbedder({QUESTION.text: (1.0, 0.0)})
    retriever = InMemoryPassageRetriever(
        [
            (a_passage("68634000:4.6:0", SectionCode.PREGNANCY), (0.9, 0.1)),
            (a_passage("68634000:4.2:0", SectionCode.POSOLOGY), (1.0, 0.0)),
            (a_passage("68634000:4.8:0", SectionCode.ADVERSE_EFFECTS), (0.0, 1.0)),
        ]
    )
    return RetrievePassages(embedder, retriever, top_k=top_k), embedder


def test_returns_the_closest_passages_first() -> None:
    retrieve, _ = use_case(top_k=2)

    passages = retrieve.execute(QUESTION)

    assert [p.key for p in passages] == ["68634000:4.2:0", "68634000:4.6:0"]
    assert passages[0].score == pytest.approx(1.0)


def test_embeds_the_question_text() -> None:
    retrieve, embedder = use_case()

    retrieve.execute(QUESTION)

    assert embedder.queries == [QUESTION.text]


def test_can_search_only_some_sections() -> None:
    retrieve, _ = use_case()

    passages = retrieve.execute(QUESTION, sections=frozenset({SectionCode.PREGNANCY}))

    assert [p.key for p in passages] == ["68634000:4.6:0"]


def test_an_empty_section_filter_means_all_sections() -> None:
    retrieve, _ = use_case()

    assert len(retrieve.execute(QUESTION, sections=frozenset())) == 3


def test_top_k_can_be_overridden_per_question() -> None:
    retrieve, _ = use_case(top_k=5)

    assert len(retrieve.execute(QUESTION, top_k=1)) == 1


@pytest.mark.parametrize("top_k", [0, 51])
def test_top_k_is_bounded(top_k: int) -> None:
    retrieve, _ = use_case()

    with pytest.raises(AnsweringError):
        retrieve.execute(QUESTION, top_k=top_k)
    with pytest.raises(AnsweringError):
        use_case(top_k=top_k)
