import math

import pytest

pytest.importorskip("sentence_transformers")

from mediscope_ml.answering.adapters.e5_query_embedder import (  # noqa: E402
    SentenceTransformerQueryEmbedder,
)
from mediscope_ml.ingestion.adapters.local_embedder import (  # noqa: E402
    SentenceTransformerEmbedder,
)


def test_question_is_closest_to_the_passage_that_answers_it() -> None:
    queries = SentenceTransformerQueryEmbedder.load()
    passages = SentenceTransformerEmbedder.load()
    pregnancy, overdose = passages.embed(
        [
            "4.6 Fertilité, grossesse et allaitement\n"
            "L'ibuprofène est contre-indiqué à partir du 6e mois de grossesse.",
            "4.9 Surdosage\nEn cas de surdosage, un lavage gastrique peut être fait.",
        ]
    )

    question = queries.embed_query("Peut-on prendre de l'ibuprofène enceinte ?")

    def similarity(v: tuple[float, ...]) -> float:
        return sum(a * b for a, b in zip(question, v, strict=True))

    assert math.isclose(sum(x * x for x in question), 1.0, rel_tol=1e-4)
    assert similarity(pregnancy) > similarity(overdose)
