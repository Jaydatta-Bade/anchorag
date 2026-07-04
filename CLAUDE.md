# AnchorAG — Project Instructions for Claude Code

## Mission

Build **AnchorAG**: a production-grade retrieval engine that demonstrates three
retrieval strategies behind one clean interface — naive RAG, hybrid+reranked RAG,
and agentic multi-hop RAG — with a query router that picks the right one, and a
citation-grounding layer that guarantees every generated claim traces back to a
real, verifiable source chunk.

This is a portfolio project for a freelance AI engineer. The audience is
technical hiring managers and clients evaluating whether this person can be
trusted with production RAG systems. Every design decision should be made with
that audience in mind: prefer explicit, inspectable, benchmarked behavior over
"it just works" magic.

## Non-negotiable principles

1. **No uncited claims.** Every factual claim in a generated answer must map to
   a real chunk ID from the retrieved context. If a claim can't be grounded,
   it gets flagged or dropped — never silently presented as fact. This is the
   single most important rule in this codebase. Do not compromise on it for
   convenience anywhere in the pipeline.
2. **Measure before you claim.** Nothing goes in the README as a benchmark
   number unless it was actually produced by the eval harness in this repo,
   run against real data. Do not fabricate or estimate numbers.
3. **Explicit trade-offs over hidden cleverness.** When there's a choice
   (e.g., which reranker, which chunking strategy), write a short comment or
   ADR-style note explaining why, not just what.
4. **Fail loud, not silent.** Retrieval failures, empty result sets, and
   grounding failures should be visible in logs/traces, never swallowed.
5. **Scope discipline.** This is a portfolio project, not an infinite side
   project. Ship each phase to "done and demoable" before moving to the next.
   Resist scope creep — a working Phase 3 beats a half-built Phase 6.

## Architecture overview

```
                        ┌─────────────────┐
   User Query  ────────▶│  Query Router     │
                        └────────┬─────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                   ▼
      ┌──────────────┐  ┌────────────────┐  ┌─────────────────┐
      │  Naive Mode   │  │ Hybrid+Rerank  │  │  Agentic Multi-  │
      │ (fast, simple)│  │     Mode       │  │   Hop Mode       │
      └──────┬───────┘  └───────┬────────┘  └────────┬─────────┘
             │                  │                    │
             └──────────────────┼────────────────────┘
                                 ▼
                      ┌─────────────────────┐
                      │ Citation Grounding   │
                      │  & Verification      │
                      └──────────┬──────────┘
                                 ▼
                          Grounded Answer
                        (+ chunk-level citations)
```

- **Naive mode**: single-pass dense retrieval → LLM. Baseline for comparison
  and for simple factual queries where speed/cost matters most.
- **Hybrid+Rerank mode**: dense + BM25 fused with Reciprocal Rank Fusion (RRF)
  → cross-encoder reranker narrows candidates → LLM. This is the production
  default for most queries.
- **Agentic Multi-Hop mode**: for queries the router flags as complex/
  ambiguous/multi-hop — planner decomposes the query, iterative retrieval
  across sub-queries, context fusion (dedupe + MMR for diversity), then
  synthesis. Built with LangGraph.
- **Query Router**: a lightweight classifier (can start as a prompted LLM
  call, later optionally a small trained classifier) that decides which mode
  handles a given query, and logs its reasoning for traceability.
- **Citation Grounding**: shared by all three modes. Every output claim is
  checked against retrieved chunk text; unverifiable claims are flagged.
  Reuse/adapt the span-verification approach from the `clauselens-mcp`
  project if useful as a reference.

## Tech stack

Cost discipline matters here — this is a self-funded portfolio project. Default
to free/self-hosted components everywhere except LLM generation calls, which
are cheap at this scale regardless of provider.

- **Language**: Python 3.11+ (pinned to 3.12 — broadest wheel coverage for the
  ML stack), dependencies managed with **uv** (`uv sync`, `uv run`, dependency
  groups in `pyproject.toml`)
- **Embeddings**: `BAAI/bge-m3` via `sentence-transformers`, self-hosted —
  free, strong retrieval quality, no per-token API cost. Run locally via the
  MPS backend for development; use a Modal GPU function only for the final
  full-corpus bulk embedding pass (see "Compute strategy" below). Never mix
  embedding models within one index — documents and queries must use the same
  model.
- **Vector store**: pgvector (Postgres), self-hosted via Docker — chosen over
  a dedicated vector DB/managed service because it's free to run locally,
  gives SQL joins, filtering, and access-control patterns for free, and
  performs well (sub-100ms) at scale with proper HNSW indexing. Document this
  trade-off explicitly in the README. Use pgvector **0.8+** (image
  `pgvector/pgvector:pg17`): iterative index scans fix overfiltering on
  filtered vector queries, and `halfvec` halves vector storage — evaluate
  both for the Stage 2 ~1M+ chunk run and document the result.
- **Sparse/keyword search**: BM25 (rank_bm25 or Postgres full-text search)
- **Fusion**: Reciprocal Rank Fusion (RRF) to combine dense + sparse results
- **Reranker**: `BAAI/bge-reranker-v2-m3`, self-hosted via `sentence-transformers`
  or `FlagEmbedding` — free, runs fine on CPU/MPS since it only scores the top
  50-100 candidates per query, narrowing to top 5-10.
- **Agent orchestration**: LangGraph for the multi-hop agentic mode
- **API layer**: FastAPI, fully async
- **LLM for generation**: OpenAI, Anthropic, or Gemini — any is fine, cost is
  trivial here since the LLM is only called at query time over already-
  retrieved chunks, not during ingestion. Use Gemini's free tier for cheap
  iteration while debugging; use Claude or GPT for the final benchmark run
  and demo, since citation-following behavior matters for the grounding layer.
- **Frontend**: Next.js — chosen over Streamlit/Gradio because this project's
  pitch is retrieval engineering and citation grounding, not a notebook demo;
  a custom UI can show mode-routing decisions, per-query latency, and
  clickable citations in a way Streamlit's layout doesn't support well. Keep
  it deliberately minimal — see Phase 9.
- **Eval framework**: RAGAS or a custom eval harness — must produce faithfulness,
  context precision/recall, and citation-accuracy metrics
- **Observability**: structured logging at minimum; Langfuse integration is a
  stretch goal if time permits
- **Testing**: pytest, with real unit tests for the grounding/verification
  logic especially — this is the part that must never silently fail

## Compute strategy (M4 MacBook Air + Modal)

- **Local (M4, MPS backend)**: all development and debugging — chunking,
  retrieval, reranking, grounding, router, agentic pipeline, API, frontend.
  Also fine for embedding the small validation corpus (Stage 1, below).
- **Modal (deferred — not needed until the corpus scale-up step)**: only
  used for the one-time bulk embedding pass over the full-scale corpus
  (Stage 2, below). Use an A10G GPU function, not A100/H100 — embedding
  throughput at this model size isn't compute-bound enough to justify the
  higher per-second rate, and the free $30/month credit tier covers an A10G
  run comfortably. Do not build the Modal step until the pipeline is fully
  correct on the small local corpus — get correctness first, scale second.

## Repo structure (target)

```
anchorag/
├── CLAUDE.md                  (this file)
├── README.md                  (filled in at the end — see template below)
├── src/
│   └── anchorag/                (installable package — src layout)
│       ├── ingestion/           (chunking, embedding, indexing)
│       ├── retrieval/
│       │   ├── naive.py
│       │   ├── hybrid.py
│       │   ├── reranker.py
│       │   └── router.py
│       ├── agentic/             (LangGraph multi-hop pipeline)
│       ├── grounding/           (citation verification — the core guarantee)
│       ├── api/                 (FastAPI app)
│       └── config/
├── eval/
│   ├── golden_dataset/          (queries + expected answers/citations)
│   ├── run_benchmarks.py
│   └── results/                 (versioned benchmark output, not gitignored)
├── data/
│   └── README.md                (instructions to fetch the demo corpus, don't commit raw data)
├── tests/
├── frontend/                     (Next.js app — query box, mode indicator,
│                                  citations, latency readout; see Phase 9)
├── docker-compose.yml            (postgres+pgvector, one-command local setup)
├── pyproject.toml
└── .github/workflows/ci.yml       (lint + test on push)
```

## Demo dataset

**Source**: `armanc/scientific_papers` on Hugging Face (arXiv subset, ~215k
papers with full article text already extracted — not just abstracts). Free,
loads via the `datasets` library, no PDF parsing required. Full-length papers
are what actually stress a chunking/retrieval pipeline; abstracts alone are
too short to be a meaningful test. (Kaggle's `Cornell-University/arxiv`
metadata dump is a fine secondary source if richer category metadata is
needed for filtering demos later.)

**Compatibility caveat (verified 2026-07)**: `armanc/scientific_papers` is a
script-based dataset with no Parquet conversion on the Hub, and
`datasets >= 4.0` removed loading-script support entirely. Handle it by
quarantining the fetch: a standalone script (run via `uv run` with inline
metadata pinning `datasets < 4.0`) loads the dataset once with
`trust_remote_code=True` and writes local Parquet files; the rest of the
pipeline reads only that local Parquet and uses a modern `datasets`/pyarrow.
Do not let the pinned old `datasets` into the main environment.

Build in two stages, don't jump straight to full scale:

- **Stage 1 — build & validate**: ~3-5k papers / ~20-50k chunks. Everything
  from Phase 0 through Phase 7 gets built and correctness-tested against
  this. Runs entirely locally on the M4.
- **Stage 2 — scale run**: ~150-200k papers / ~1-1.5M chunks. Run once, via
  the Modal bulk-embedding step, after the pipeline is fully correct on
  Stage 1. This produces the "at scale" benchmark numbers for the README.
  Don't chase a bigger number than this — 1-1.5M chunks is enough to make a
  credible scale claim, and a well-benchmarked system at this size is more
  convincing than a vague, unbenchmarked claim about a larger one.

Document exact corpus size and chunking parameters for both stages in the
README.

## Build phases

Work through these in order. Each phase should end in a working, testable
state — commit and tag at the end of each phase.

**Phase 0 — Scaffolding**
Repo structure, docker-compose for Postgres+pgvector, config management,
CI skeleton (lint + test), empty FastAPI app that health-checks.

**Phase 1 — Ingestion pipeline**
Chunking strategy (with a documented rationale for chunk size/overlap),
embedding generation, batched writes to pgvector. Build and test this
entirely against the Stage 1 (~20-50k chunk) local corpus first — do not
reach for Modal or a bulk GPU run yet. The scale-up to Stage 2 happens later,
in Phase 8.

**Phase 2 — Naive RAG mode**
Simple dense retrieval → LLM → answer, no citations yet. This is the
baseline everything else is measured against.

**Phase 3 — Hybrid + Reranking mode**
Add BM25, RRF fusion, cross-encoder reranking. Benchmark against naive mode
on the same query set — this comparison is a key README artifact.

**Phase 4 — Citation grounding layer**
Build the verification module: every claim in an answer must map to a real
chunk ID. Write thorough unit tests for this specifically, including
adversarial cases (claims that combine two unrelated chunks).

**Phase 5 — Query router**
Classify incoming queries into naive / hybrid / agentic paths. Log routing
decisions with reasoning for traceability.

**Phase 6 — Agentic multi-hop mode**
LangGraph pipeline: planner → iterative retrieval → context fusion → synthesis,
using the same grounding layer from Phase 4. Test explicitly on multi-hop
queries that naive/hybrid modes get wrong.

**Phase 7 — Evaluation harness**
Build a golden dataset of at least 50 queries spanning simple/complex/multi-hop.
Compute faithfulness, context precision/recall, and citation accuracy across
all three modes. This produces the numbers for the README.

**Phase 8 — Scale-up + latency benchmarking**
This is where the Stage 2 corpus (~150-200k papers / ~1-1.5M chunks) comes in.
Wrap the embedding step as a Modal function (A10G GPU, batched) and run it
once against the full corpus, writing vectors into pgvector. Then instrument
p50/p95/p99 latency per mode. Add caching (embedding cache, response cache)
and async batching where it measurably helps. Re-run benchmarks before/after
to show the impact — this before/after comparison, plus the Modal run's cost
and wall-clock time, are valuable portfolio material for the README.

**Phase 9 — Frontend (Next.js)**
Build a deliberately minimal Next.js UI: a query box with a visible mode
indicator (which of the three retrieval modes handled this query), an answer
view with inline citations that expand to show the source chunk, and a
per-query latency readout. Do not add auth, multi-user sessions, or history
persistence — none of that adds portfolio value here and it's real
engineering weight for no reason.

**Phase 10 — Deployment**
Deploy a small, permanently-available demo rather than a full always-on
webapp at Stage 2 scale: re-index a small subset (the Stage 1 ~20-50k chunk
corpus) into a hosted Postgres/pgvector instance (Supabase free tier is
enough storage for this size), and deploy the FastAPI backend + Next.js
frontend as Modal web endpoints, which scale to zero and cost ~$0 while
idle. The full Stage 2 corpus does not need to stay live — its benchmark
numbers and a screen recording are what go in the README, not a hosted
million-vector index kept running indefinitely.

**Phase 11 — Polish & README**
Fill in the README using the template below. Record a short demo (screen
recording or asciinema) showing all three modes handling different query
types, including one where the router correctly escalates a query to
agentic mode, plus the deployed live demo and the Stage 2 benchmark numbers.

## README template (fill in at Phase 11)

1. One-line pitch
2. The problem (2-3 sentences)
3. Architecture diagram (reuse the one above, refined if it changed)
4. Key engineering decisions & trade-offs (pgvector choice, chunking strategy,
   reranker choice, router design — with reasons)
5. Benchmarks (latency percentiles per mode, recall@k, citation accuracy,
   naive vs hybrid vs agentic comparison table)
6. Failure modes considered (at minimum: synthesis hallucination across
   unrelated chunks, and how grounding catches it — show a real example)
7. How to run it (docker-compose up, one command to ingest demo data, one
   command to query)
8. Tech stack

## Definition of done

- All three retrieval modes work end-to-end against the Stage 1 demo corpus
- Router correctly distinguishes simple vs complex queries in the eval set
- Citation grounding has test coverage including adversarial cases
- Benchmark numbers in the README were produced by code in this repo, not
  hand-waved, and include both Stage 1 (correctness) and Stage 2 (scale)
  results
- The Modal bulk-embedding run for Stage 2 completed with documented cost
  and wall-clock time
- One-command local setup works from a clean clone
- A small live demo (Stage 1 scale) is deployed and reachable, costing ~$0
  while idle
- CI passes (lint + tests) on the main branch