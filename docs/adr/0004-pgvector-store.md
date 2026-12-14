# ADR-004: PostgreSQL with pgvector as chunk store

- **Status**: Accepted
- **Date**: 2026-12-08
- **Related issue**: #18

## Context

Embedded chunks must be stored with their metadata (CIS code, drug name, section,
SmPC revision date, data snapshot) and searched by vector similarity. The full
export gives **338,518 chunks** of 384 dimensions (see ADR-003). Everything runs
locally on a laptop (4 cores, 3.7 GB RAM in WSL), for free.

A re-ingested SmPC can produce fewer chunks than before (e.g. a shorter section),
so storing by `chunk.key` alone would leave stale chunks behind.

The HNSW index was measured on 338,518 unit vectors of 384 dimensions, with
PostgreSQL 16 and pgvector 0.6.2 (same index format as 0.8.0), `maintenance_work_mem`
set to 1 GB and 3 parallel workers:

| Data | Build | Index size | Recall@10 (ef_search 40 / 100 / 200) |
|---|---|---|---|
| Random vectors (worst case) | 7 min | 661 MB | not meaningful, see below |
| Clustered vectors (12,000 clusters, ~1 per SmPC) | 5 min | 661 MB | 1.000 / 0.991 / 0.995 |

- The table itself is 536 MB; the index fits in memory only if the cache is warm:
  the first queries take ~100 ms, then ~15 ms. An exact scan takes 125–215 ms.
- Recall is measured against exact search on 200 queries near the data, with the
  index forced and checked with `EXPLAIN`. Uniform random vectors have no
  neighbourhoods; real embeddings are clustered like the second row.
- Inserting into the indexed table runs at ~60 rows/s, while embedding produces
  ~3.6 chunks/s: the index can stay in place during ingestion.

## Decision

- Store chunks in **PostgreSQL with pgvector** (`pgvector/pgvector:0.8.0-pg17`),
  one row per chunk in `smpc_chunks`, keyed by `chunk.key`, with every metadata
  field as a typed column and the vector as `vector(384)`.
- The `ChunkStore` port becomes `replace_smpc_chunks(cis_code, chunks)`: one
  transaction deletes the SmPC's rows and inserts the new ones, so re-ingesting
  is idempotent and leaves no stale chunks.
- Index the vectors with **HNSW, cosine distance, m = 16, ef_construction = 64**
  (pgvector defaults). They already give a recall above 0.99 here; higher values
  would slow the build and grow the index for no measurable gain.
  `ef_search` stays at its default (40) until a real evaluation set says otherwise.
- Use **psycopg 3** in the adapter, with queries built by `psycopg.sql`.
- Integration tests run against a throwaway container (Testcontainers), or the
  database in `MEDISCOPE_TEST_DATABASE_URL` when Docker is not available.
- `docker-compose.yml` starts the same image for local work; its password comes
  from an untracked `.env`.

## Consequences

**Positive**

- One database holds vectors and metadata: filtering by drug, section or
  snapshot is a `WHERE` clause, and the data survives restarts.
- The schema is created by the adapter (`create_schema`) and is idempotent.
- The integration tests use the same image as local development.

**Negative**

- About 1.2 GB on disk (table and index) for one snapshot.
- Building the index needs ~1 GB of `maintenance_work_mem`; with less, the build
  spills to disk and gets slower.
- Docker is needed to run the integration tests, unless a database URL is given.

## Alternatives considered

- **A dedicated vector database (Qdrant, Chroma)**: one more service to run, and
  metadata filtering would be split between two stores. Not needed at this size.
- **A local index file (FAISS)**: fast, but no metadata, no transactions and no
  idempotent updates by SmPC.
- **IVFFlat index**: smaller and faster to build, but needs data before creation
  and gives a lower recall for the same speed.
