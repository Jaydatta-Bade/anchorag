# AnchorAG

**Three retrieval strategies behind one interface — with a grounding layer that
verifies every generated claim against a real source chunk, or flags it.**

Most RAG demos trust the LLM to cite honestly. This one doesn't: after
generation, a deterministic verifier checks each claim's text against the
chunks it cites and renders a verdict (`grounded` / `unsupported` / `uncited` /
`synthesized`). Unverifiable claims are flagged in the UI and the logs — never
silently presented as fact. Everything else in the system exists to make that
guarantee cheap, fast, and observable.

## Demo

> 📹 **Video walkthrough coming soon.** The screenshots below are live captures
> against the running app — 1,201 arXiv papers, `gpt-5.4-mini` generation.

**Ask a question — watch it route, retrieve, generate, and verify.** Every
answer carries a live pipeline trace (`ROUTE → RETRIEVE → GENERATE → VERIFY`
with per-stage timings), the mode the router chose and its reasoning, inline
citation chips, and a grounding verdict.

![Grounded answer with a live pipeline trace and inline citations](docs/screenshots/02-grounded-answer.png)

**Click any citation to read the exact source chunk** the claim was verified
against — chunk ID, source paper, and similarity score.

![Expanded citation popover showing the source chunk text](docs/screenshots/03-citation-expanded.png)

**Follow-ups keep context.** A vague *"and how is it defined for mixed states?"*
is condensed into a standalone question (shown as `interpreted as:`) before
retrieval — and here the router escalates it from naive to hybrid. When the
corpus doesn't contain the answer, the model says so and the verifier flags the
unverifiable claim rather than letting it pass as fact.

![Conversation memory: a follow-up condensed to a standalone question, then honestly refused](docs/screenshots/04-conversation-memory.png)

**Comparative questions escalate to agentic multi-hop.** The planner decomposes
the query into sub-questions, retrieves for each, and synthesizes across
multiple papers — note the citations pointing to different source papers.

![Agentic multi-hop: query decomposed into sub-questions, synthesized across papers](docs/screenshots/05-agentic-multihop.png)

The empty state names what's in the corpus and offers routed sample questions:

![Landing / empty state describing the corpus](docs/screenshots/01-landing.png)

## Architecture

```
                        ┌──────────────────┐
   User Query  ────────▶│  Query Router     │  (LLM classifier, logged reasoning)
   (+ thread history →  └────────┬─────────┘
    condensed into a             │
    standalone question)         │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                   ▼
      ┌──────────────┐  ┌────────────────┐  ┌─────────────────┐
      │  Naive Mode   │  │ Hybrid+Rerank  │  │  Agentic Multi-  │
      │ dense top-k   │  │ dense ∪ BM25   │  │  Hop (LangGraph) │
      │               │  │ → RRF → cross- │  │  plan → retrieve │
      │               │  │ encoder rerank │  │  → fuse (MMR)    │
      └──────┬───────┘  └───────┬────────┘  └────────┬─────────┘
             │                  │                    │
             └──────────────────┼────────────────────┘
                                 ▼
                      ┌─────────────────────┐
                      │ Citation Grounding   │  every claim ↦ chunk ID,
                      │  & Verification      │  verified or flagged
                      └──────────┬──────────┘
                                 ▼
                    Grounded answer, streamed over SSE
                    with a live pipeline trace in the UI
```

- **Naive**: single-pass dense retrieval (bge-m3 → pgvector HNSW). The baseline.
- **Hybrid+Rerank**: dense + Postgres full-text search fused with Reciprocal
  Rank Fusion, then a bge-reranker-v2-m3 cross-encoder narrows to top-k. The
  production default.
- **Agentic**: for comparative/multi-hop questions — an LLM planner decomposes
  the query, retrieval runs per sub-question, results are deduplicated and
  diversified with MMR (reusing stored embeddings), then synthesized.
- **Router**: one prompted LLM call picks the mode and logs its reasoning; a
  malformed routing decision is a hard error, never a silent default.
- **Conversation memory**: the client sends its thread; follow-ups are
  condensed into standalone questions before retrieval. History is fenced off
  as continuity-only context — the verifier only ever accepts retrieved chunks
  as evidence, so a prior answer can never become a "source".

## Key engineering decisions

| Decision | Why |
|---|---|
| **pgvector over a dedicated vector DB** | Free to run locally, SQL joins/filtering for free, and sub-100ms HNSW at this scale. The sparse index (GIN over a generated `tsvector`) lives beside the vectors — no separate search infra. |
| **Chunking: ~350 words, 60-word overlap, paragraph-aware** | 350 words ≈ the 256–512-token passage-retrieval sweet spot; overlap keeps boundary-straddling facts intact; a hard word-window fallback survives punctuation-free formula text (a real OOM we hit). Deterministic, so chunk IDs stay stable — the grounding layer depends on that. |
| **Self-hosted bge-m3 + bge-reranker-v2-m3** | Zero per-token cost for the expensive parts (embedding, reranking); the only paid API is generation over already-retrieved chunks. Query and document embeddings must come from the same model — never mixed. |
| **Grounding threshold 0.6, not 0.5** | The canonical adversarial case — a claim stitched half-and-half from two unrelated chunks — scores exactly 0.5 against each source. 0.6 rejects it. Covered by unit tests. |
| **Compute-bound work off the event loop** | Embedding/reranking run via `asyncio.to_thread`; before this fix one query's rerank blocked every other request, including `/health` (verified: 10ms health responses mid-rerank after the fix). |
| **Warm-up + two caches** | Background model warm-up at startup (first-query retrieval 3.3s → ~350ms measured); an LRU cache on query embeddings; a TTL response cache (repeat query: 12ms, visibly badged "cached"). |
| **Modal A10G for bulk embedding only** | The GPU is for the one-time corpus pass, not the serving path. Measured: ~270 papers/min, $0.31 for 1,200 papers; a 75k-paper run projects to ~4.5h/~$7. The app itself runs fully local. |
| **Retrieval over MCP, not answers** | Other agents (e.g. the VendorGate policy reviewer) use AnchorAG as a `search` tool: hybrid retrieval + rerank only, no LLM call. The caller writes its own cited answer, so it needs chunks with stable IDs, document and section, not AnchorAG's prose. Side corpora live in their own **collection** in the same tables (denormalised onto `chunks`, btree-indexed; pgvector 0.8 iterative scans for filtered HNSW), and only allowlisted collections are reachable, so the arXiv corpus and its benchmarks are untouched. |
| **Streaming with a verification gate** | Tokens stream live over SSE, but the UI presents them as provisional; the final event carries the verifier's verdicts and the client swaps in the cited view. Fast UX without weakening the guarantee. |

## Benchmarks

Produced by `eval/run_benchmarks.py` against a 50-query golden dataset
(25 simple / 15 complex / 10 multi-hop, synthesized from real corpus chunks so
ground truth is known). Metric definitions are documented and unit-tested in
[eval/metrics.py](eval/metrics.py). Generation: `gpt-5.4-mini`.

**Quality, per mode** (149/150 runs completed, 400-paper corpus, 2026-07-06):

| Mode | Context precision | Context recall | Faithfulness | Citation accuracy |
|---|---|---|---|---|
| Naive | 0.756 | 0.920 | 0.750 | 0.982 |
| Hybrid+Rerank | **0.840** | 0.930 | 0.720 | 0.977 |
| Agentic | 0.752 | **0.980** | 0.768 | **1.000** |

The trade-offs land where the design says they should: hybrid's RRF+rerank buys
precision; agentic's decomposition buys recall (a multi-hop question needs
*both* source papers represented) and perfect citation accuracy; naive is the
fast baseline. Faithfulness in the 0.72–0.77 band is a real finding, not a
rounding artifact — see "Failure modes" below, and note the metric counts a
correct "I don't know" refusal as unfaithful (documented caveat in
`eval/metrics.py`).

**Same golden set, corpus tripled to 1,201 papers** (150/150 runs, 2026-07-11):

| Mode | Context precision | Context recall | Faithfulness | Citation accuracy |
|---|---|---|---|---|
| Naive | 0.604 | 0.820 | 0.629 | **1.000** |
| Hybrid+Rerank | **0.716** | 0.800 | 0.694 | **1.000** |
| Agentic | 0.679 | **0.960** | 0.715 | **1.000** |

An honest scaling result: the golden queries target the original 400 papers,
so tripling the corpus adds pure distractors — precision drops for every mode
(hybrid still leads), agentic's recall holds up best (0.96), and **citation
accuracy stays perfect**. Retrieval gets harder as a corpus grows; the
grounding guarantee doesn't degrade with it.

**Latency percentiles — before/after reranker optimization** (same corpus,
same golden set, same conditions: two queries in flight sharing one
laptop-class MPS GPU; a warm server handling a single query measures lower
still, e.g. ~350ms naive retrieval):

| Mode | p50 before | p50 after | p95 before | p95 after |
|---|---|---|---|---|
| Naive | 5.5s | **2.3s** | 14.1s | **3.7s** |
| Hybrid+Rerank | 27.6s | **7.8s** | 63.7s | **11.1s** |
| Agentic | 34.1s | **11.8s** | 95.1s | **20.8s** |

The optimization: cross-encoder max sequence length 1024→512 and hybrid's
candidate pool 50→20 (rationale in [reranker.py](src/anchorag/retrieval/reranker.py)).
Measured cost: hybrid context precision 0.716→0.688; other quality movement
was within run-to-run generation variance (naive's faithfulness *rose* with
retrieval unchanged). Two things worth noticing in the percentiles: the tail
compressed hardest (hybrid p95 5.7x), and naive — which never reranks — also
got 2.4x faster, because slow reranks had been starving concurrent queries of
the shared GPU. Cross-stage contention is invisible in averages and obvious
in percentiles, which is why the harness reports percentiles.

## Failure modes considered

**Hallucinated precision, caught.** During a live eval run the model answered a
sum-rule question with *"Its empirical value is known to be 3.706."* — a number
appearing in no retrieved chunk. The verifier flagged it `unsupported` and the
UI shows the claim in the flagged list instead of presenting it as fact. This
is the exact failure class the grounding layer exists for.

**Cross-chunk synthesis.** An answer that stitches half a claim from one chunk
and half from an unrelated one scores ≤0.5 against each cited source and is
rejected by the 0.6 threshold — covered by adversarial unit tests in
[tests/test_grounding.py](tests/test_grounding.py).

**Conversation laundering.** With chat memory enabled, a hallucination in turn
2 must not become "evidence" for turn 5 — history is injected as
continuity-only context and the verifier accepts retrieved chunks exclusively.

**Provider failure.** LLM timeouts/disconnects surface as clean 502s with the
full traceback in server logs (regression-tested), never raw 500s; an
unparseable router decision is a hard error, not a silent fallback.

## How to run it

```bash
docker compose up -d              # Postgres 17 + pgvector 0.8
uv sync                           # install into .venv
cp .env.example .env              # add OPENAI_API_KEY (or GEMINI_API_KEY)

uv run scripts/fetch_corpus.py --stage 1                       # fetch corpus → parquet
uv run python -m anchorag.ingestion.pipeline --stage 1 --limit 400   # chunk + embed + index

uv run uvicorn anchorag.api.app:app --port 8000                # API
cd frontend && npm install && cp .env.local.example .env.local && npm run dev   # UI → :3000
```

The eval harness: `uv run python -m eval.run_benchmarks --k 5 --concurrency 2`
(details and provider notes in [eval/README.md](eval/README.md)).

Optional bulk embedding on Modal (one-time, for a larger corpus):
`uv run modal run scripts/modal_embed.py --limit 1200` — see
[scripts/modal_embed.py](scripts/modal_embed.py) for the measured
cost/throughput and the resumability design.

## Collections, markdown ingestion and the MCP server

Besides the arXiv corpus, AnchorAG can serve small document sets — for
example a company's policies — to other agents over the
[Model Context Protocol](https://modelcontextprotocol.io).

**Collections.** Every document and chunk belongs to a collection. Existing
rows are `arxiv`, and the API, `/stats` and the eval harness always query
`arxiv`, so other collections never leak into answers or benchmark numbers.
In code, `retrieve_dense`, `retrieve_sparse`, `NaiveRag.retrieve` and
`HybridRag.retrieve` take `collection=None` (search everything, as before)
or a collection name. The schema upgrade runs on start of any ingestion and
is safe to repeat on an existing database.

**Markdown ingestion.** Each file is split at its headings and every section
is chunked on its own (same size/overlap as arXiv chunks), so a chunk never
spans two sections. Each chunk starts with its heading line and records it
as `section`. Re-running replaces a document's chunks in one transaction
(keyed by its absolute file URI), so it is idempotent; chunk IDs change on
re-ingest.

```bash
uv run python -m anchorag.ingestion.markdown --collection vendorgate-policies \
    ../vendorgate/data/policies/*.md
```

**MCP server.** Streamable HTTP on `127.0.0.1:8120`, MCP endpoint `/mcp`,
health check `GET /health` (answers once the models are warm). It binds to
localhost and has no auth of its own; only collections on
`MCP_ALLOWED_COLLECTIONS` (comma-separated, empty by default) are searchable.

```bash
MCP_ALLOWED_COLLECTIONS=vendorgate-policies uv run python -m anchorag.mcp_server
```

One tool:

```
search(query: str, collection: str, k: int = 5) -> {
  "collection": str,
  "results": [{"chunk_id": int, "document": str, "section": str | null,
               "text": str, "score": float}]
}
```

- Hybrid retrieval (dense embeddings + Postgres FTS, RRF), then a
  cross-encoder reranker (bge-m3 and bge-reranker-v2-m3 by default);
  no LLM call, so no LLM API key is needed. `score` is the reranker's
  relevance score — higher is better, not a probability.
- `query` 1–1000 characters (not only whitespace), `k` 1–20. Out-of-bounds
  arguments or a collection off the allowlist are tool errors.
- No matches is `"results": []`, never an error (logged as a warning).
- An `X-VendorGate-User` request header, if present, is logged with each
  search for traceability; it is not used for authorisation. Query text is
  not logged.

**Models.** The embedding and reranking models are settings:
`EMBEDDING_MODEL` and `EMBEDDING_DIM` (default `BAAI/bge-m3`, 1024), and
`RERANKER_MODEL` (default `BAAI/bge-reranker-v2-m3`). The benchmarks above
use the defaults. The vector column is created with `EMBEDDING_DIM`, so a
different embedding model needs its own database. Ingestion and the MCP
server check the column at startup and refuse to run on a mismatch, and
the embedder refuses a model whose output has another size.

**Docker image.** The `Dockerfile` builds the MCP server with CPU-only
torch, as a non-root user, with the models downloaded at build time (no
model hub access at run time). For a small CPU image, pass a lighter pair
as build arguments:

```bash
docker build -t anchorag-mcp \
  --build-arg EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 --build-arg EMBEDDING_DIM=384 \
  --build-arg RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2 .
docker run --rm -p 127.0.0.1:8120:8120 \
  -e DATABASE_URL=postgresql://… -e MCP_ALLOWED_COLLECTIONS=vendorgate-policies anchorag-mcp
```

That pair is about 220MB instead of about 4.5GB, English-only, and has not
been benchmarked on the arXiv golden set. On VendorGate's 20 policy
queries it matched or beat the default pair (recall@5 1.00 vs 0.95) at
roughly a tenth of the rerank time on CPU. Inside the container the server
listens on all interfaces, so publish its port on 127.0.0.1 only. The same
image runs ingestion:
`docker run … anchorag-mcp python -m anchorag.ingestion.markdown --collection … /docs/*.md`.

If port 5432 is taken on your machine (e.g. by a host Postgres), run
`POSTGRES_PORT=5434 docker compose up -d` and point `DATABASE_URL` at
`localhost:5434`.

## Where the interesting code lives

If you're reviewing, start here — roughly in order of what makes this project
worth a look:

| What | Where |
|---|---|
| **Claim verification** (the core guarantee) | [`src/anchorag/grounding/verifier.py`](src/anchorag/grounding/verifier.py) — parses `[chunk:ID]` markers, scores each claim against its cited chunk, assigns a verdict. Adversarial tests: [`tests/test_grounding.py`](tests/test_grounding.py) |
| **Shared grounded generation** | [`src/anchorag/grounding/service.py`](src/anchorag/grounding/service.py) — all three modes funnel through one cited-generation + verification path |
| **Hybrid retrieval** (RRF + rerank) | [`src/anchorag/retrieval/hybrid.py`](src/anchorag/retrieval/hybrid.py) |
| **Agentic pipeline** (LangGraph) | [`src/anchorag/agentic/`](src/anchorag/agentic/) — `planner.py`, `fusion.py` (MMR), `graph.py` |
| **Query router** | [`src/anchorag/retrieval/router.py`](src/anchorag/retrieval/router.py) |
| **Follow-up condensation** | [`src/anchorag/retrieval/condense.py`](src/anchorag/retrieval/condense.py) |
| **API + SSE streaming** | [`src/anchorag/api/app.py`](src/anchorag/api/app.py) — `/query`, `/query/stream`, `/stats` |
| **Eval harness + metrics** | [`eval/`](eval/) — `metrics.py` (unit-tested definitions), `run_benchmarks.py`, `golden_dataset/` |
| **MCP retrieval server** | [`src/anchorag/mcp_server.py`](src/anchorag/mcp_server.py), markdown ingestion in [`src/anchorag/ingestion/markdown.py`](src/anchorag/ingestion/markdown.py) |
| **Frontend** | [`frontend/app/page.tsx`](frontend/app/page.tsx) (chat thread + SSE client), `components/` |

## Tech stack

Python 3.12 · FastAPI (async, SSE streaming) · pgvector 0.8 / Postgres 17 ·
sentence-transformers (bge-m3 embeddings, bge-reranker-v2-m3 cross-encoder,
MPS-accelerated) · LangGraph (agentic pipeline) · OpenAI `gpt-5.4-mini`
(generation; Gemini/Moonshot fallbacks behind one provider protocol) · Modal
(A10G bulk embedding) · Next.js 16 + Tailwind v4 (frontend) · MCP Python SDK (retrieval
server) · pytest (137 tests) + ruff · uv for dependency management.

## Development

```bash
uv run pytest                     # backend tests
uv run ruff check . && uv run ruff format --check .
cd frontend && npm run lint && npx tsc --noEmit
```
