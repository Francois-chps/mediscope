"""Ingestion configuration, read from MEDISCOPE_* environment variables or `.env`."""

from pathlib import Path
from typing import Self

from pydantic import NonNegativeInt, PositiveInt, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from mediscope_ml.ingestion.adapters.local_embedder import DEFAULT_MODEL
from mediscope_ml.ingestion.adapters.pgvector_store import TABLE
from mediscope_ml.ingestion.domain.model import DEFAULT_CHUNKING, ChunkingPolicy


class IngestionSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MEDISCOPE_", env_file=".env", extra="ignore"
    )

    # Secret: holds the database password, hidden from logs and reprs
    database_url: SecretStr
    table: str = TABLE
    smpc_csv: Path = Path("data/raw/CIS_RCP.csv")
    embedding_model: str = DEFAULT_MODEL
    embedding_batch_size: PositiveInt = 16
    chunk_max_chars: PositiveInt = DEFAULT_CHUNKING.max_chars
    chunk_overlap_chars: NonNegativeInt = DEFAULT_CHUNKING.overlap_chars

    @model_validator(mode="after")
    def _check_chunking(self) -> Self:
        self.chunking_policy()  # its DomainError is a ValueError: pydantic reports it
        return self

    def chunking_policy(self) -> ChunkingPolicy:
        return ChunkingPolicy(
            max_chars=self.chunk_max_chars, overlap_chars=self.chunk_overlap_chars
        )
