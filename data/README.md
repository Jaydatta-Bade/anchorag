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

uv run python -m anchorag.ingestion.pipeline --stage 1 --limit 400
```

The fetch streams from the Hub — no multi-GB archive download for Stage 1.
Ingestion is idempotent (papers already in the DB are skipped), so it can be
interrupted and resumed freely. `--limit` counts *newly* ingested papers in
that run, not the total in the DB — if N papers already exist, ask for
`target - N` to land on an exact total.

## Current dev corpus (2026-07-06)

Development (Phases 2-6) is running against **400 papers** — enough chunk
diversity to exercise retrieval, hybrid fusion, and multi-hop routing without
the multi-hour embedding wall-clock of the full Stage 1 target. The full
Stage 1 corpus (per CLAUDE.md: ~3-5k papers / 20-50k chunks) is ingested
later, before the Phase 7 eval harness produces README-bound numbers —
those numbers are only ever measured against the full Stage 1 target, never
against this smaller dev subset.

## Measured numbers (2026-07-04/06, M4 MacBook Air, MPS)

- Corpus averages ~23 chunks/paper at the default chunk params
  (~350-word target, ~60-word overlap, avg 380 words/chunk measured), so
  400 papers ≈ 9k chunks.
- Embedding throughput ≈ 2.5-3 chunks/s with bge-m3, batch 32,
  max_seq_length 1024.
