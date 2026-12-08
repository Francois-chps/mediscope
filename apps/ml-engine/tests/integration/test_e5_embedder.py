"""Runs the real model: only with `uv sync --group embedding` (downloads ~470 MB once)."""

import math

import pytest

pytest.importorskip("sentence_transformers")

from mediscope_ml.ingestion.adapters.local_embedder import (  # noqa: E402
    SentenceTransformerEmbedder,
)

MODEL = "intfloat/multilingual-e5-small"


@pytest.fixture(scope="module")
def embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder.load(MODEL, passage_prefix="passage: ")


def test_embeds_french_passages_as_unit_vectors(
    embedder: SentenceTransformerEmbedder,
) -> None:
    vectors = embedder.embed(
        [
            "DOLIPRANE 500 mg\n4.2 Posologie et mode d'administration\n1 g par prise.",
            "DOLIPRANE 500 mg\n4.8 Effets indésirables\nRares réactions cutanées.",
        ]
    )

    assert [len(vector) for vector in vectors] == [384, 384]
    assert all(
        math.isclose(math.hypot(*vector), 1.0, rel_tol=1e-4) for vector in vectors
    )
