# ADR-003: Local multilingual-e5-small as embedding model

- **Status**: Accepted
- **Date**: 2026-12-08
- **Related issue**: #16

## Context

Chunks must be turned into vectors to be retrieved. The model has to be free,
run locally (no API key, no data sent out), understand French medical text and
stay usable on a laptop CPU (i7-1065G7, 4 cores, 3.7 GB RAM in WSL, no GPU).

Three multilingual models were compared on real chunks, each prefixed with the
drug name and the section heading (see `Chunk.text_to_embed`):

- **Retrieval check**: 9 French questions (e.g. *"Peut-on prendre de l'ibuprofène
  pendant la grossesse ?"*) over 357 chunks: all chunks of 9 target SmPCs plus
  200 random chunks. A hit is a chunk of the right drug (brand or generic) in the
  expected section.
- **Speed**: the same 100 chunks encoded on CPU by each model, back to back.

Both used 1500-character chunks, the default at the time. RAM is the process
memory after encoding.

| Model | Dim | Max tokens | RAM | Chunks/s (CPU) | Hit@1 | Hit@5 | MRR |
|---|---|---|---|---|---|---|---|
| intfloat/multilingual-e5-small | 384 | 512 | 1.1 GB | 3.6 | 5/9 | 8/9 | 0.69 |
| intfloat/multilingual-e5-base | 768 | 512 | 1.5 GB | 0.9 | 5/9 | 8/9 | 0.67 |
| BAAI/bge-m3 | 1024 | 8192 | 2.1 GB | 0.2 | 7/9 | 8/9 | 0.82 |

Token lengths were measured with the e5 tokenizer (shared by the three models)
on ~1,200 random SmPCs, prefix included:

| Chunk size (chars) | Chunks | Median tokens | Max tokens | Over 512 tokens |
|---|---|---|---|---|
| 1500 (previous default) | 23,269 | 387 | 745 | 0.98% |
| 1200 | 28,115 | 316 | 619 | 0.22% |
| 1000 | 33,038 | 267 | 525 | 0.02% |

On the full export, the 1000-character policy gives **338,518 chunks** (238,595 with
1500/150) and 83.5M tokens; 28 chunks (0.008%) exceed 512 tokens, the longest by 20.

## Decision

- Use **intfloat/multilingual-e5-small** through `sentence-transformers`, on CPU,
  with the `passage: ` prefix for chunks (and `query: ` for questions later).
  Vectors are L2-normalised: cosine similarity is a dot product.
- Embed `Chunk.text_to_embed`: drug name, section number and heading, then the text,
  so a chunk stays meaningful out of context.
- Lower the default chunk size from 1500 to **1000 characters** (overlap 100), so that
  99.99% of chunks fit in 512 tokens instead of 99%. The total number of tokens to
  embed stays about the same, so ingestion time does not grow.
- Install `sentence-transformers` and the CPU build of `torch` in an optional
  `embedding` dependency group: CI and unit tests never download torch or a model.

## Consequences

**Positive**

- e5-small matches e5-base on the retrieval check with half the dimension, and is
  the fastest: about 19 h for the whole export (83.5M tokens at ~1,200 tokens/s) on
  this laptop, run once per snapshot.
- Small vectors (384 floats) keep the future pgvector index small (~0.5 GB).
- Swapping the model is an adapter setting (`SentenceTransformerEmbedder.load`,
  which defaults to e5-small and its `passage: ` prefix).

**Negative**

- bge-m3 retrieves better (MRR 0.82 vs 0.69) but is about 20× slower on CPU
  (over two weeks for the full export here). It stays the first candidate if a GPU becomes
  available; changing model means re-embedding every chunk.
- The retrieval check is tiny (9 questions): it rules out a bad model, it does not
  rank close ones. A proper evaluation set is still needed.
- 28 chunks still exceed 512 tokens and lose their last words (at most 20 tokens).
- torch is a large dependency (~700 MB installed), kept out of the default install.

## Alternatives considered

- **Hosted embedding APIs**: not free, and SmPC text would leave the machine for no gain.
- **Keeping 1500-character chunks**: 1% of chunks silently truncated by the model.
