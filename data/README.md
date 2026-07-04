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

## Fetching (Phase 1 will add the script)

```bash
uv run scripts/fetch_corpus.py --stage 1   # ~3-5k papers  → data/stage1/*.parquet
uv run scripts/fetch_corpus.py --stage 2   # ~150-200k papers → data/stage2/*.parquet
```

Exact corpus sizes and chunking parameters for both stages are documented in
the top-level README once measured.
