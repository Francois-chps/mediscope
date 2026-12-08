from typing import Any

from mediscope_ml.ingestion.adapters.local_embedder import SentenceTransformerEmbedder


class FakeModel:
    """Stands in for SentenceTransformer: no download, no torch."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def encode(
        self, sentences: list[str], *, batch_size: int, normalize_embeddings: bool
    ) -> Any:
        self.calls.append(
            {
                "sentences": sentences,
                "batch_size": batch_size,
                "normalize": normalize_embeddings,
            }
        )
        return [[float(len(sentence)), 0.5] for sentence in sentences]


def test_returns_one_vector_per_text_in_order() -> None:
    embedder = SentenceTransformerEmbedder(FakeModel())

    assert embedder.embed(["a", "abc"]) == [(1.0, 0.5), (3.0, 0.5)]


def test_adds_passage_prefix_and_normalises() -> None:
    model = FakeModel()
    embedder = SentenceTransformerEmbedder(
        model, passage_prefix="passage: ", batch_size=8
    )

    embedder.embed(["Posologie"])

    assert model.calls == [
        {"sentences": ["passage: Posologie"], "batch_size": 8, "normalize": True}
    ]


def test_does_not_call_model_without_texts() -> None:
    model = FakeModel()

    assert SentenceTransformerEmbedder(model).embed([]) == []
    assert model.calls == []
