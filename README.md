# AnchorAG

A production-grade retrieval engine demonstrating three retrieval strategies
behind one interface — naive RAG, hybrid+reranked RAG, and agentic multi-hop
RAG — with a query router that picks the right one, and a citation-grounding
layer that guarantees every generated claim traces back to a real, verifiable
source chunk.

> 🚧 Under construction, phase by phase. The full README (architecture,
> benchmarks, trade-offs) is filled in at Phase 11 — numbers only go here
> once the eval harness in this repo has actually produced them.

## Quick start (Phase 0)

```bash
docker compose up -d          # Postgres 17 + pgvector 0.8
uv sync                       # install dependencies into .venv

# ingest the demo corpus (Phase 1)
uv run scripts/fetch_corpus.py --stage 1
uv run python -m anchorag.ingestion.pipeline --stage 1 --limit 1500

uv run uvicorn anchorag.api.app:app --reload
curl localhost:8000/health    # {"status":"ok","version":"0.1.0"}
```

## Development

```bash
uv run pytest                 # tests
uv run ruff check .           # lint
uv run ruff format .          # format
```
