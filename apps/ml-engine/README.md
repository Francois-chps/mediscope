# MediScope ML engine

Ingests the French drug database (BDPM) into PostgreSQL with pgvector: each
Summary of Product Characteristics (SmPC) is split into chunks, embedded with a
local model and stored with its metadata.

## Ingest the SmPCs

Commands run from the repository root.

1. Download the SmPC export (`CIS_RCP.csv`) into `data/raw/` (not committed).
2. Start PostgreSQL:

   ```sh
   cp .env.example .env   # then set the password
   docker compose up -d
   ```

3. Install the embedding model dependencies (CPU-only torch, ~700 MB) and run:

   ```sh
   uv sync --project apps/ml-engine --group embedding
   uv run --project apps/ml-engine --group embedding \
       mediscope-ml ingest --exported-on 2022-04-15 --limit 20
   ```

   `--exported-on` is the date the export was downloaded. `--limit` stops after a
   few SmPCs to try things out; without it the whole export is ingested
   (about 338,000 chunks, 15 to 20 hours on a laptop CPU). Re-running is safe: each
   SmPC's chunks are replaced.

At the end, the command prints a report:

```text
SmPCs read     30
Chunks stored  894
Rows skipped   25 (empty: 25)
Duration       0:02:25
```

### Configuration

Settings come from `MEDISCOPE_*` environment variables or the `.env` file:

| Variable | Default | |
|---|---|---|
| `MEDISCOPE_DATABASE_URL` | required | PostgreSQL connection string |
| `MEDISCOPE_SMPC_CSV` | `data/raw/CIS_RCP.csv` | SmPC export (or `--csv`) |
| `MEDISCOPE_TABLE` | `smpc_chunks` | Table of the chunks |
| `MEDISCOPE_EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | See ADR-003 |
| `MEDISCOPE_EMBEDDING_BATCH_SIZE` | `16` | |
| `MEDISCOPE_CHUNK_MAX_CHARS` | `1000` | Chunk size, in characters |
| `MEDISCOPE_CHUNK_OVERLAP_CHARS` | `100` | Overlap between chunks |

## Develop

From `apps/ml-engine`:

```sh
uv sync
uv run pytest tests/unit
uv run pytest tests/integration   # needs Docker, or MEDISCOPE_TEST_DATABASE_URL
uv run lint-imports
```

Coverage of unit and integration tests together (CI comments it on every pull
request and fails below 90%):

```sh
uv run pytest --cov --cov-report=term
```
