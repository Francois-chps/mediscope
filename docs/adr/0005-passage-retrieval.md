# ADR-005: Passage retrieval

- **Status**: Accepted
- **Date**: 2026-12-14
- **Related issue**: #29

## Context

To answer a question, the SmPC passages closest to it must be found among the
chunks stored by ingestion (ADR-004), with what a citation needs: CIS code, drug
name, section, SmPC revision date and data snapshot.

Retrieval was measured on a subset of the 2022 export: **300 SmPCs, 8,762 chunks**
(10 common drugs and 290 random ones), ingested in 26 minutes with
multilingual-e5-small (ADR-003), in PostgreSQL 16 with pgvector 0.6.2 on a laptop CPU.

The evaluation set has 20 French questions about the 10 drugs, each with the
expected section. A hit is a passage of that drug, generics included, in that
section:

| Search | hit@1 | hit@5 | MRR |
|---|---|---|---|
| All sections | 0.65 | 0.85 | 0.72 |
| Only the expected section | 0.95 | 0.95 | 0.95 |
| Exact scan instead of HNSW (both rows) | same | same | same |

| Step | p50 | p95 |
|---|---|---|
| Embed the question (CPU) | 29 ms | 35 ms |
| HNSW search, all sections | 6 ms | 34 ms |
| HNSW search, one section | 2 ms | 6 ms |

- Without a filter, the right drug is in the top 5 for 19 questions out of 20, but
  often in a neighbouring section: chunks of the same SmPC look alike, because each
  one starts with the drug name (ADR-003).
- Restricting the search to the right section fixes all of these but one: a generic
  question ("can it be taken with other drugs?") where the brand name weighs too
  little and other drugs' interaction sections come first.
- The HNSW index (default `ef_search` 40) finds exactly what an exact scan finds.

## Decision

- A new bounded context, **`answering`**, with the same layers as `ingestion`
  (ADR-001). It shares the ingestion domain types (`CisCode`, `SectionCode`,
  `DataSnapshot`) and nothing else; import-linter checks both directions.
- Ports: `QueryEmbedder.embed_query(text)` and
  `PassageRetriever.nearest(vector, limit, sections)`. The use case
  `RetrievePassages` returns the top-k passages (5 by default, at most 50),
  optionally only in some sections.
- Questions are embedded with the ingestion model and the e5 `query: ` prefix
  (chunks are stored without a prefix, as in ADR-003).
- The pgvector adapter reads `smpc_chunks` through the HNSW index, cosine
  distance. `ef_search` stays at 40, raised to the limit when it is larger.
  With a section filter, pgvector 0.8 runs an iterative scan (`strict_order`) so
  that filtering cannot return fewer rows than asked.
- The score of a passage is its cosine similarity to the question.

## Consequences

**Positive**

- About 35 ms per question on CPU, embedding included.
- The section filter is a plain `WHERE` clause and lifts hit@1 from 0.65 to 0.95:
  the answering step can use it when the question names a topic (pregnancy,
  dosage, side effects).
- Every passage carries its citation; nothing else needs to be looked up.

**Negative**

- Without a section filter, one question out of three gets the right drug but the
  wrong section first.
- The evaluation set is small (20 questions) and written by hand: it shows
  orders of magnitude, not fine differences.
- On pgvector below 0.8 (the local pgserver), a filtered search may return fewer
  rows than asked when the section is rare; it did not happen on this subset.

## Alternatives considered

- **Filter by drug name** found in the question: would fix the last miss, but
  needs reliable name matching (brands, generics, typos). Left for later.
- **Hybrid search (full text + vectors)**: helps with brand names, adds a second
  index and a ranking fusion. Not needed at this level of quality.
- **A re-ranking model**: better ordering, but hundreds of milliseconds per
  question on CPU.
- **Raising `ef_search`**: the index already matches an exact scan here.
