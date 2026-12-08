"""`mediscope-ml` command line: wires the real adapters into the use cases."""

import time
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated

import psycopg
import typer
from pydantic import ValidationError

from mediscope_ml.ingestion.adapters.bdpm.source import BdpmSmpcSource
from mediscope_ml.ingestion.adapters.local_embedder import SentenceTransformerEmbedder
from mediscope_ml.ingestion.adapters.pgvector_store import PgVectorChunkStore
from mediscope_ml.ingestion.application.ingest_smpcs import (
    IngestionReport,
    IngestSmpcs,
)
from mediscope_ml.ingestion.domain.model import DataSnapshot
from mediscope_ml.ingestion.domain.ports import Embedder
from mediscope_ml.ingestion.entrypoints.settings import IngestionSettings

SNAPSHOT_SOURCE = "BDPM"
PROGRESS_EVERY = 100  # SmPCs

# Tracebacks must not print local variables: they would include the database URL
app = typer.Typer(no_args_is_help=True, pretty_exceptions_show_locals=False)


@app.callback()
def main() -> None:
    """MediScope ML engine."""


def load_embedder(settings: IngestionSettings) -> Embedder:
    try:
        return SentenceTransformerEmbedder.load(
            settings.embedding_model, batch_size=settings.embedding_batch_size
        )
    except ImportError as error:
        typer.echo(
            "The embedding model needs the optional dependencies: "
            "uv sync --group embedding",
            err=True,
        )
        raise typer.Exit(1) from error


@app.command()
def ingest(
    exported_on: Annotated[
        datetime,
        typer.Option(formats=["%Y-%m-%d"], help="Date the BDPM export was downloaded."),
    ],
    csv: Annotated[
        Path | None,
        typer.Option(
            exists=True,
            dir_okay=False,
            help="SmPC export (CIS_RCP.csv). Default: MEDISCOPE_SMPC_CSV.",
        ),
    ] = None,
    limit: Annotated[
        int | None, typer.Option(min=1, help="Stop after this many SmPCs.")
    ] = None,
) -> None:
    """Embed the SmPCs of a BDPM export and store them in PostgreSQL."""
    try:
        settings = IngestionSettings()
    except ValidationError as error:
        typer.echo(f"Invalid configuration:\n{error}", err=True)
        raise typer.Exit(1) from error

    csv_path = csv or settings.smpc_csv
    if not csv_path.is_file():
        typer.echo(f"SmPC export not found: {csv_path}", err=True)
        raise typer.Exit(1)

    source = BdpmSmpcSource(
        csv_path, DataSnapshot(source=SNAPSHOT_SOURCE, exported_on=exported_on.date())
    )
    try:
        store = PgVectorChunkStore.connect(
            settings.database_url.get_secret_value(), table=settings.table
        )
    except psycopg.OperationalError as error:
        typer.echo(f"Cannot connect to the database: {error}", err=True)
        raise typer.Exit(1) from error

    start = time.monotonic()
    try:
        embedder = load_embedder(settings)
        store.create_schema(dimension=len(embedder.embed(["dimension"])[0]))
        report = IngestSmpcs(
            source, embedder, store, settings.chunking_policy()
        ).execute(limit=limit, on_progress=_progress_printer(start))
    finally:
        store.close()

    _print_report(report, dict(source.skipped), time.monotonic() - start)


def _progress_printer(start: float) -> Callable[[IngestionReport], None]:
    def print_progress(report: IngestionReport) -> None:
        if report.smpcs_read % PROGRESS_EVERY == 0:
            typer.echo(
                f"{report.smpcs_read:,} SmPCs, {report.chunks_stored:,} chunks, "
                f"{_duration(time.monotonic() - start)}",
                err=True,
            )

    return print_progress


def _print_report(
    report: IngestionReport, skipped: dict[str, int], seconds: float
) -> None:
    reasons = ", ".join(
        f"{reason}: {count:,}" for reason, count in sorted(skipped.items())
    )
    typer.echo(f"SmPCs read     {report.smpcs_read:,}")
    typer.echo(f"Chunks stored  {report.chunks_stored:,}")
    typer.echo(
        f"Rows skipped   {sum(skipped.values()):,}"
        + (f" ({reasons})" if reasons else "")
    )
    typer.echo(f"Duration       {_duration(seconds)}")


def _duration(seconds: float) -> str:
    return str(timedelta(seconds=round(seconds)))
