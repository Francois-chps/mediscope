import pytest

from mediscope_ml.answering.domain.model import (
    MAX_QUESTION_CHARS,
    InvalidQuestionError,
    Question,
)


def test_question_blanks_are_normalised() -> None:
    assert Question("  Peut-on   prendre\nde l'ibuprofène ? ").text == (
        "Peut-on prendre de l'ibuprofène ?"
    )


@pytest.mark.parametrize("text", ["", "   \n\t"])
def test_question_cannot_be_empty(text: str) -> None:
    with pytest.raises(InvalidQuestionError):
        Question(text)


def test_question_has_a_maximum_length() -> None:
    Question("a" * MAX_QUESTION_CHARS)

    with pytest.raises(InvalidQuestionError):
        Question("a" * (MAX_QUESTION_CHARS + 1))
