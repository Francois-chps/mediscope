from typing import Any

from mediscope_ml.answering.adapters.e5_query_embedder import (
    SentenceTransformerQueryEmbedder,
)


class FakeModel:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], bool]] = []

    def encode(self, sentences: list[str], *, normalize_embeddings: bool) -> Any:
        self.calls.append((sentences, normalize_embeddings))
        return [[0.6, 0.8]]


def test_prefixes_the_question_and_normalises_the_vector() -> None:
    model = FakeModel()
    embedder = SentenceTransformerQueryEmbedder(model, query_prefix="query: ")

    vector = embedder.embed_query("Posologie du paracétamol ?")

    assert model.calls == [(["query: Posologie du paracétamol ?"], True)]
    assert vector == (0.6, 0.8)
    assert all(type(value) is float for value in vector)
