import re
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
    # Usage errors are coloured by rich on CI: compare the text without ANSI codes
    assert "--exported-on" in re.sub(r"\x1b\[[0-9;]*m", "", result.output)


def test_fails_without_database_url() -> None:
    result = runner.invoke(app, ["ingest", "--exported-on", "2022-04-15"])

    assert result.exit_code == 1
    assert "Invalid configuration" in result.output
    assert "database_url" in result.output


def test_tracebacks_do_not_show_local_variables() -> None:
    """Locals would include the database URL and its password."""
    assert app.pretty_exceptions_show_locals is False


def test_fails_cleanly_when_the_database_is_unreachable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(
        "MEDISCOPE_DATABASE_URL", "postgresql://mediscope:s3cret@127.0.0.1:1/mediscope"
    )
    csv = tmp_path / "CIS_RCP.csv"
    csv.write_text("header\n")

    result = runner.invoke(
        app, ["ingest", "--csv", str(csv), "--exported-on", "2022-04-15"]
    )

    assert result.exit_code == 1
    assert "Cannot connect to the database" in result.output
    assert "s3cret" not in result.output


def test_fails_when_the_export_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEDISCOPE_DATABASE_URL", "postgresql://localhost/mediscope")

    result = runner.invoke(app, ["ingest", "--exported-on", "2022-04-15"])

    assert result.exit_code == 1
    assert "SmPC export not found: data/raw/CIS_RCP.csv" in result.output
