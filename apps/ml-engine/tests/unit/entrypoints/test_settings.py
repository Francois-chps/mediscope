from pathlib import Path

import pytest
from pydantic import ValidationError

from mediscope_ml.ingestion.domain.model import ChunkingPolicy
from mediscope_ml.ingestion.entrypoints.settings import IngestionSettings

DSN = "postgresql://mediscope:s3cret@localhost:5432/mediscope"


@pytest.fixture(autouse=True)
def no_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate from the developer's environment and `.env`."""
    monkeypatch.chdir(tmp_path)
    for name in ("DATABASE_URL", "CHUNK_MAX_CHARS", "CHUNK_OVERLAP_CHARS", "TABLE"):
        monkeypatch.delenv(f"MEDISCOPE_{name}", raising=False)


def test_reads_prefixed_environment_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEDISCOPE_DATABASE_URL", DSN)
    monkeypatch.setenv("MEDISCOPE_CHUNK_MAX_CHARS", "800")

    settings = IngestionSettings()

    assert settings.database_url.get_secret_value() == DSN
    assert settings.chunking_policy() == ChunkingPolicy(
        max_chars=800, overlap_chars=100
    )


def test_reads_the_env_file(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        f"MEDISCOPE_DATABASE_URL={DSN}\nPOSTGRES_PASSWORD=x\n"
    )

    assert IngestionSettings().database_url.get_secret_value() == DSN


def test_database_url_is_required() -> None:
    with pytest.raises(ValidationError, match="database_url"):
        IngestionSettings()


def test_database_url_is_hidden_from_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEDISCOPE_DATABASE_URL", DSN)

    assert "s3cret" not in repr(IngestionSettings())


def test_rejects_an_invalid_chunking_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEDISCOPE_DATABASE_URL", DSN)
    monkeypatch.setenv("MEDISCOPE_CHUNK_OVERLAP_CHARS", "1000")

    with pytest.raises(ValidationError, match="overlap"):
        IngestionSettings()
