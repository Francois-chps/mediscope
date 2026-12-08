from pathlib import Path

import pytest
from typer.testing import CliRunner

from mediscope_ml.ingestion.entrypoints.cli import app

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MEDISCOPE_DATABASE_URL", raising=False)
    monkeypatch.delenv("MEDISCOPE_SMPC_CSV", raising=False)


def test_requires_the_export_date() -> None:
    result = runner.invoke(app, ["ingest"])

    assert result.exit_code == 2
    assert "--exported-on" in result.output


def test_fails_without_database_url() -> None:
    result = runner.invoke(app, ["ingest", "--exported-on", "2022-04-15"])

    assert result.exit_code == 1
    assert "Invalid configuration" in result.output
    assert "database_url" in result.output


def test_fails_when_the_export_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEDISCOPE_DATABASE_URL", "postgresql://localhost/mediscope")

    result = runner.invoke(app, ["ingest", "--exported-on", "2022-04-15"])

    assert result.exit_code == 1
    assert "SmPC export not found: data/raw/CIS_RCP.csv" in result.output
