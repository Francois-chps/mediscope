from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from typer.testing import CliRunner

from mediscope_ml.ingestion.adapters.in_memory import DeterministicEmbedder
from mediscope_ml.ingestion.entrypoints import cli

TABLE = "test_cli_chunks"
FIXTURE = Path(__file__).parents[1] / "fixtures" / "bdpm" / "CIS_RCP_sample.csv"
runner = CliRunner()


@pytest.fixture
def connection(
    database_url: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[psycopg.Connection]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MEDISCOPE_DATABASE_URL", database_url)
    monkeypatch.setenv("MEDISCOPE_TABLE", TABLE)
    # The real model needs torch: a deterministic embedder keeps the test fast
    monkeypatch.setattr(cli, "load_embedder", lambda _: DeterministicEmbedder(4))
    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")
        yield conn
        conn.execute(f"DROP TABLE IF EXISTS {TABLE}")


def count(connection: psycopg.Connection, sql: str) -> object:
    row = connection.execute(sql).fetchone()
    return row[0] if row else None


def test_ingests_the_export_and_prints_a_report(connection: psycopg.Connection) -> None:
    result = runner.invoke(
        cli.app, ["ingest", "--csv", str(FIXTURE), "--exported-on", "2022-04-15"]
    )

    assert result.exit_code == 0, result.output
    chunks = count(connection, f"SELECT count(*) FROM {TABLE}")
    assert f"Chunks stored  {chunks:,}" in result.output
    assert "Rows skipped" in result.output
    assert "Duration" in result.output
    assert (
        count(connection, f"SELECT DISTINCT snapshot_exported_on::text FROM {TABLE}")
        == "2022-04-15"
    )


def test_stops_after_the_limit(connection: psycopg.Connection) -> None:
    result = runner.invoke(
        cli.app,
        [
            "ingest",
            "--csv",
            str(FIXTURE),
            "--exported-on",
            "2022-04-15",
            "--limit",
            "2",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "SmPCs read     2\n" in result.output
    assert count(connection, f"SELECT count(DISTINCT cis_code) FROM {TABLE}") == 2
