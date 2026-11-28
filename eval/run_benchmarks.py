# /// script
# ///
"""Run the golden dataset through all three modes and score them.

Reduced retrieval-candidate settings for hybrid/agentic (ADR-style note):
the cross-encoder reranker is the dominant cost — reranking the default 50
candidates took ~150s for a single query in manual testing on this machine's
MPS backend. Across 50 golden queries that would make hybrid/agentic modes
alone take hours. This harness uses smaller candidate pools (tunable via
--hybrid-candidates / --agentic-sub-k / --agentic-candidates) to keep a full
run tractable; the trade-off is explicit and the values used are recorded
in the results file so the numbers are reproducible and honestly qualified.

Concurrency (ADR-style note): query x mode combinations run concurrently
(bounded by --concurrency) via a connection pool, not one at a time over a
single connection — sequential execution made total wall time the SUM of
every call's latency, and occasional multi-minute LLM retries turned a
150-combination run into hours. A single asyncpg Connection can't serve
concurrent queries ("another operation is in progress"), so this needs
db.create_pool(), not db.connect().

Usage:
    uv run python -m eval.run_benchmarks --k 5
"""

import argparse
import asyncio
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

from anchorag.agentic import AgenticRag
from anchorag.config import get_settings
from anchorag.grounding.service import generate_grounded
from anchorag.ingestion import db
from anchorag.ingestion.db import ARXIV_COLLECTION
from anchorag.ingestion.embedder import SentenceEmbedder
from anchorag.llm import build_llm
from anchorag.retrieval.hybrid import HybridRag
from anchorag.retrieval.naive import NaiveRag
from anchorag.retrieval.reranker import CrossEncoderReranker
from eval.llm_retry import RetryingLLM
from eval.metrics import QueryResult, aggregate

log = logging.getLogger(__name__)

GOLDEN_DATASET_PATH = Path(__file__).parent / "golden_dataset" / "queries.json"
RESULTS_DIR = Path(__file__).parent / "results"


async def run_one(mode: str, rag, conn, question: str, k: int) -> tuple[list, list[str], dict]:
    """Returns (chunks, sub_questions, timings) — same shape for all 3 modes.

    Retrieval is pinned to the arXiv collection the golden set was built from.
    """
    if mode == "naive":
        chunks, retrieval_ms = await rag.retrieve(conn, question, k=k, collection=ARXIV_COLLECTION)
        return chunks, [], {"retrieval_ms": retrieval_ms, "rerank_ms": 0.0}
    if mode == "hybrid":
        chunks, retrieval_ms, rerank_ms = await rag.retrieve(
            conn, question, k=k, collection=ARXIV_COLLECTION
        )
        return chunks, [], {"retrieval_ms": retrieval_ms, "rerank_ms": rerank_ms}
    chunks, sub_questions, timings = await rag.retrieve(conn, question, k=k)
    return (
        chunks,
        sub_questions,
        {
            "retrieval_ms": timings.get("planning_ms", 0.0) + timings.get("retrieval_ms", 0.0),
            "rerank_ms": timings.get("fusion_ms", 0.0),
        },
    )


DEFAULT_CONCURRENCY = 1


async def run_benchmarks(
    k: int,
    hybrid_candidates: int,
    agentic_sub_k: int,
    agentic_candidates: int,
    concurrency: int = DEFAULT_CONCURRENCY,
) -> tuple[list[QueryResult], dict]:
    queries = json.loads(GOLDEN_DATASET_PATH.read_text())
    if len(queries) < 50:
        raise RuntimeError(f"Golden dataset has only {len(queries)} queries, expected >= 50")

    settings = get_settings()
    llm = RetryingLLM(
        build_llm(
            settings.gemini_api_key,
            settings.generation_model,
            settings.moonshot_api_key,
            settings.moonshot_model,
            settings.openai_api_key,
            settings.openai_model,
        )
    )
    embedder = SentenceEmbedder(settings.embedding_model, settings.embedding_dim)
    reranker = CrossEncoderReranker(settings.reranker_model)

    rags = {
        "naive": NaiveRag(embedder, llm),
        "hybrid": HybridRag(embedder, reranker, llm, candidates=hybrid_candidates),
        "agentic": AgenticRag(
            embedder,
            reranker,
            llm,
            sub_k=agentic_sub_k,
            candidates_per_subq=agentic_candidates,
            collection=ARXIV_COLLECTION,
        ),
    }

    pool = await db.create_pool(settings.database_url)
    semaphore = asyncio.Semaphore(concurrency)
    total = len(queries) * len(rags)
    progress = {"done": 0}

    async def run_combo(query: dict, mode: str, rag) -> QueryResult | None:
        async with semaphore, pool.acquire() as conn:
            t0 = time.perf_counter()
            result = None
            try:
                chunks, sub_questions, timings = await run_one(
                    mode, rag, conn, query["question"], k
                )
                chunks_by_id = {c.chunk_id: c.text for c in chunks}
                generation = await generate_grounded(llm, query["question"], chunks_by_id)
                result = QueryResult(
                    query_id=query["id"],
                    complexity=query["complexity"],
                    mode=mode,
                    source_paper_ids=query["source_paper_ids"],
                    retrieved_paper_ids=[c.paper_id for c in chunks],
                    chunk_id_to_paper_id={c.chunk_id: c.paper_id for c in chunks},
                    report=generation.report,
                    retrieval_ms=timings["retrieval_ms"],
                    rerank_ms=timings["rerank_ms"],
                    generation_ms=generation.generation_ms,
                    sub_questions=sub_questions,
                )
            except Exception:
                # Fail loud in logs, but don't let one bad query kill the
                # whole run — the aggregate simply has one fewer sample for
                # that mode, and it's logged clearly.
                log.exception("Benchmark query failed: mode=%s id=%s", mode, query["id"])
            progress["done"] += 1
            elapsed = time.perf_counter() - t0
            log.info(
                "[%d/%d] mode=%s id=%s (%.1fs)",
                progress["done"],
                total,
                mode,
                query["id"],
                elapsed,
            )
            return result

    try:
        raw_results = await asyncio.gather(
            *(run_combo(query, mode, rag) for query in queries for mode, rag in rags.items())
        )
    finally:
        await pool.close()

    results = [r for r in raw_results if r is not None]
    summary = aggregate(results)
    summary["_run_config"] = {
        "k": k,
        "hybrid_candidates": hybrid_candidates,
        "agentic_sub_k": agentic_sub_k,
        "agentic_candidates_per_subq": agentic_candidates,
        "n_golden_queries": len(queries),
        "n_completed_runs": len(results),
        "n_expected_runs": total,
    }
    return results, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--hybrid-candidates", type=int, default=20)
    parser.add_argument("--agentic-sub-k", type=int, default=3)
    parser.add_argument("--agentic-candidates", type=int, default=12)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    results, summary = asyncio.run(
        run_benchmarks(
            args.k,
            args.hybrid_candidates,
            args.agentic_sub_k,
            args.agentic_candidates,
            concurrency=args.concurrency,
        )
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = RESULTS_DIR / f"benchmark-{timestamp}.json"
    out_path.write_text(
        json.dumps(
            {
                "summary": summary,
                "per_query": [
                    {
                        "query_id": r.query_id,
                        "complexity": r.complexity,
                        "mode": r.mode,
                        "retrieval_ms": r.retrieval_ms,
                        "rerank_ms": r.rerank_ms,
                        "generation_ms": r.generation_ms,
                        "all_grounded": r.report.all_grounded,
                        "n_claims": len(r.report.claims),
                        "sub_questions": r.sub_questions,
                    }
                    for r in results
                ],
            },
            indent=2,
        )
    )
    log.info("Wrote results to %s", out_path)

    print("\n=== Summary (per mode) ===")
    for mode in ("naive", "hybrid", "agentic"):
        if mode not in summary:
            continue
        s = summary[mode]
        print(
            f"{mode:8} n={s['n_queries']:>3}  "
            f"precision={_fmt(s['context_precision'])}  recall={_fmt(s['context_recall'])}  "
            f"faithfulness={_fmt(s['faithfulness'])}  citation_acc={_fmt(s['citation_accuracy'])}  "
            f"avg_retrieval_ms={_fmt(s['avg_retrieval_ms'], 0)}  "
            f"avg_rerank_ms={_fmt(s['avg_rerank_ms'], 0)}  "
            f"avg_generation_ms={_fmt(s['avg_generation_ms'], 0)}"
        )

    print("\n=== Latency percentiles, ms (per mode) ===")
    for mode in ("naive", "hybrid", "agentic"):
        if mode not in summary:
            continue
        for stage in ("retrieval", "rerank", "generation", "total"):
            p = summary[mode]["latency_ms"][stage]
            p50, p95, p99 = (_fmt(p[key], 0) for key in ("p50", "p95", "p99"))
            print(f"{mode:8} {stage:10} p50={p50:>7}  p95={p95:>7}  p99={p99:>7}")


def _fmt(value: float | None, ndigits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{ndigits}f}"


if __name__ == "__main__":
    main()
