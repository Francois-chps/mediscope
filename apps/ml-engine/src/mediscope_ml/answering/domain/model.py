"""Answering domain model.

Pure Python. CIS codes, section codes and snapshots are shared with the ingestion
context (shared kernel): a passage is a stored chunk seen from the reader's side.
"""

from dataclasses import dataclass
from datetime import date

from mediscope_ml.ingestion.domain.model import CisCode, DataSnapshot, SectionCode

MAX_QUESTION_CHARS = 1000


class AnsweringError(ValueError):
    """Base class for answering rule violations."""


class InvalidQuestionError(AnsweringError):
    """Raised when a question is empty or too long."""


@dataclass(frozen=True, slots=True)
class Question:
    """A user question, with surrounding blanks removed."""

    text: str

    def __post_init__(self) -> None:
        text = " ".join(self.text.split())
        if not text:
            raise InvalidQuestionError("A question cannot be empty")
        if len(text) > MAX_QUESTION_CHARS:
            raise InvalidQuestionError(
                f"A question is at most {MAX_QUESTION_CHARS} characters, got {len(text)}"
            )
        object.__setattr__(self, "text", text)


@dataclass(frozen=True, slots=True)
class Passage:
    """A stored SmPC chunk returned for a question, with what a citation needs."""

    key: str
    cis_code: CisCode
    drug_name: str
    section_code: SectionCode
    text: str
    smpc_revised_on: date
    snapshot: DataSnapshot
    score: float  # cosine similarity to the question, higher is closer
