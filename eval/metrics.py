"""Pure metric functions for the eval harness.

Kept separate from run_benchmarks.py and unit-tested directly — per
CLAUDE.md principle #2 ("measure before you claim"), the measurement code
itself has to be trustworthy, not just the pipeline it measures.

Metric definitions (ADR-style note):

- **Context precision**: of the chunks retrieved for a query, what fraction
  come from a paper the golden question was actually generated from.
  Relevance is paper-level, not exact-chunk-level — retrieval finding a
  *different* chunk from the right paper is still a correct retrieval, and
  scoring at chunk-granularity would unfairly punish that.
- **Context recall**: of the paper(s) a golden question was generated from,
  what fraction had at least one chunk retrieved. This is the retrieval
  half of the multi-hop story: a comparison question needs BOTH source
  papers represented, not just one.
- **Faithfulness**: reuses this project's own grounding verifier (Phase 4)
  rather than an LLM-as-judge — deterministic, inspectable, and it's the
  same mechanism the product actually relies on. Fraction of claims in the
  answer verified GROUNDED. `None` when the answer has no factual claims to
  check (nothing to be faithful or unfaithful about).
- **Citation accuracy**: of the GROUNDED claims specifically, what fraction
  cite a chunk from the *correct* source paper. This is stricter than
  faithfulness — a claim can be grounded in a real, textually-supporting
  chunk that is nonetheless the wrong source for this particular question
  (lexical overlap can occur across unrelated papers). `None` when there are
  no grounded claims to evaluate.

Known caveat (documented, not engineered around — scope discipline): a
correct "I don't know" refusal is a plain uncited sentence, so it scores as
unfaithful. This conflates "hallucinated" with "declined to answer" in the
aggregate faithfulness number. Worth a qualitative look at low-faithfulness
cases before treating the number as a pure hallucination rate.
"""

from dataclasses import dataclass, field

from anchorag.grounding import GroundingReport, Verdict


@dataclass(frozen=True)
class QueryResult:
    query_id: str
    complexity: str
    mode: str
    source_paper_ids: list[int]
    retrieved_paper_ids: list[int]  # parallel to the retrieved chunks, one per chunk
    chunk_id_to_paper_id: dict[int, int]
    report: GroundingReport
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    sub_questions: list[str] = field(default_factory=list)


def context_precision(retrieved_paper_ids: list[int], source_paper_ids: list[int]) -> float:
    if not retrieved_paper_ids:
        return 0.0
    relevant = sum(1 for p in retrieved_paper_ids if p in source_paper_ids)
    return relevant / len(retrieved_paper_ids)


def context_recall(retrieved_paper_ids: list[int], source_paper_ids: list[int]) -> float:
    if not source_paper_ids:
        return 1.0  # vacuous — nothing required
    found = sum(1 for p in source_paper_ids if p in retrieved_paper_ids)
    return found / len(source_paper_ids)


def faithfulness(report: GroundingReport) -> float | None:
    if not report.claims:
        return None
    grounded = sum(1 for c in report.claims if c.verdict == Verdict.GROUNDED)
    return grounded / len(report.claims)


def citation_accuracy(
    report: GroundingReport, source_paper_ids: list[int], chunk_id_to_paper_id: dict[int, int]
) -> float | None:
    grounded_claims = [c for c in report.claims if c.verdict == Verdict.GROUNDED]
    if not grounded_claims:
        return None
    correct = sum(
        1
        for c in grounded_claims
        if chunk_id_to_paper_id.get(c.supporting_chunk_id) in source_paper_ids
    )
    return correct / len(grounded_claims)


def score(result: QueryResult) -> dict[str, float | None]:
    return {
        "context_precision": context_precision(result.retrieved_paper_ids, result.source_paper_ids),
        "context_recall": context_recall(result.retrieved_paper_ids, result.source_paper_ids),
        "faithfulness": faithfulness(result.report),
        "citation_accuracy": citation_accuracy(
            result.report, result.source_paper_ids, result.chunk_id_to_paper_id
        ),
    }


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: list[float], p: float) -> float | None:
    """Linear-interpolation percentile (same convention as numpy's default).

    p in [0, 100]. None for an empty list rather than raising — an eval run
    where one mode produced no samples should still aggregate the others.
    """
    if not values:
        return None
    ordered = sorted(values)
    rank = (p / 100) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower)


def latency_percentiles(samples_ms: list[float]) -> dict[str, float | None]:
    return {f"p{p}": percentile(samples_ms, p) for p in (50, 95, 99)}


def aggregate(results: list[QueryResult]) -> dict[str, dict]:
    """Per-mode averages, skipping None (undefined) scores per metric."""
    by_mode: dict[str, list[QueryResult]] = {}
    for r in results:
        by_mode.setdefault(r.mode, []).append(r)

    summary: dict[str, dict] = {}
    for mode, mode_results in by_mode.items():
        scores = [score(r) for r in mode_results]
        totals = [r.retrieval_ms + r.rerank_ms + r.generation_ms for r in mode_results]
        summary[mode] = {
            "n_queries": len(mode_results),
            "context_precision": _mean([s["context_precision"] for s in scores]),
            "context_recall": _mean([s["context_recall"] for s in scores]),
            "faithfulness": _mean(
                [s["faithfulness"] for s in scores if s["faithfulness"] is not None]
            ),
            "citation_accuracy": _mean(
                [s["citation_accuracy"] for s in scores if s["citation_accuracy"] is not None]
            ),
            "avg_retrieval_ms": _mean([r.retrieval_ms for r in mode_results]),
            "avg_rerank_ms": _mean([r.rerank_ms for r in mode_results]),
            "avg_generation_ms": _mean([r.generation_ms for r in mode_results]),
            # p50/p95/p99 per stage and end-to-end — production latency is
            # discussed in percentiles, not averages (a mean hides the slow
            # tail that users actually feel).
            "latency_ms": {
                "retrieval": latency_percentiles([r.retrieval_ms for r in mode_results]),
                "rerank": latency_percentiles([r.rerank_ms for r in mode_results]),
                "generation": latency_percentiles([r.generation_ms for r in mode_results]),
                "total": latency_percentiles(totals),
            },
        }
    return summary
