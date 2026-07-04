# Demo corpus

Raw data is never committed. The corpus is `armanc/scientific_papers`
(arXiv subset, full article text) from Hugging Face.

## Compatibility note (important)

`armanc/scientific_papers` is a **script-based dataset** (it ships a Python
loading script). `datasets >= 4.0` removed support for loading scripts
entirely, and there is no auto-converted Parquet branch for this dataset.

The fetch step therefore runs with a pinned `datasets < 4.0` in an isolated
`uv`-managed script environment, loads with `trust_remote_code=True`, and
immediately writes local **Parquet** files. Everything downstream (chunking,
embedding, indexing) reads only the local Parquet — the pinned dependency is
quarantined to this one step and never enters the main environment.

## Fetching and ingesting

```bash
uv run scripts/fetch_corpus.py --stage 1   # 4,000 papers  → data/stage1/*.parquet
uv run scripts/fetch_corpus.py --stage 2   # ~200k papers  → data/stage2/*.parquet

uv run python -m anchorag.ingestion.pipeline --stage 1 --limit 1500
```

The fetch streams from the Hub — no multi-GB archive download for Stage 1.
Ingestion is idempotent (papers already in the DB are skipped), so it can be
interrupted and resumed freely.

## Measured Stage 1 numbers (2026-07-04, M4 MacBook Air, MPS)

- Corpus averages ~23 chunks/paper at the default chunk params
  (~350-word target, ~60-word overlap, avg 380 words/chunk measured), so
  1,500 papers ≈ 35k chunks — inside the 20-50k Stage 1 target.
- Embedding throughput ≈ 2.5-3 chunks/s with bge-m3, batch 32,
  max_seq_length 1024.
