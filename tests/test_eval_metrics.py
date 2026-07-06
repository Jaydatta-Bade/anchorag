from eval.metrics import (
    QueryResult,
    aggregate,
    citation_accuracy,
    context_precision,
    context_recall,
    faithfulness,
    score,
)

from anchorag.grounding import GroundingReport
from anchorag.grounding.verifier import ClaimCheck, Verdict


def _claim(verdict: Verdict, supporting_chunk_id: int | None = None) -> ClaimCheck:
    return ClaimCheck(
        text="a claim",
        cited_ids=(supporting_chunk_id,) if supporting_chunk_id else (),
        verdict=verdict,
        support_score=1.0 if verdict == Verdict.GROUNDED else 0.0,
        supporting_chunk_id=supporting_chunk_id,
    )


class TestContextPrecision:
    def test_all_retrieved_from_source_papers_is_perfect(self) -> None:
        assert context_precision([1, 1, 2], source_paper_ids=[1, 2]) == 1.0

    def test_none_from_source_papers_is_zero(self) -> None:
        assert context_precision([9, 9], source_paper_ids=[1]) == 0.0

    def test_partial_overlap(self) -> None:
        assert context_precision([1, 9], source_paper_ids=[1]) == 0.5

    def test_empty_retrieval_is_zero(self) -> None:
        assert context_precision([], source_paper_ids=[1]) == 0.0


class TestContextRecall:
    def test_both_source_papers_found(self) -> None:
        assert context_recall([1, 2, 2], source_paper_ids=[1, 2]) == 1.0

    def test_only_one_of_two_source_papers_found(self) -> None:
        assert context_recall([1, 1], source_paper_ids=[1, 2]) == 0.5

    def test_no_source_papers_is_vacuously_perfect(self) -> None:
        assert context_recall([1, 2], source_paper_ids=[]) == 1.0


class TestFaithfulness:
    def test_all_grounded_is_perfect(self) -> None:
        report = GroundingReport(claims=[_claim(Verdict.GROUNDED), _claim(Verdict.GROUNDED)])
        assert faithfulness(report) == 1.0

    def test_mixed_verdicts(self) -> None:
        report = GroundingReport(claims=[_claim(Verdict.GROUNDED), _claim(Verdict.UNCITED)])
        assert faithfulness(report) == 0.5

    def test_no_claims_is_undefined(self) -> None:
        assert faithfulness(GroundingReport(claims=[])) is None


class TestCitationAccuracy:
    def test_grounded_claim_citing_correct_paper(self) -> None:
        report = GroundingReport(claims=[_claim(Verdict.GROUNDED, supporting_chunk_id=10)])
        acc = citation_accuracy(report, source_paper_ids=[1], chunk_id_to_paper_id={10: 1})
        assert acc == 1.0

    def test_grounded_claim_citing_wrong_paper(self) -> None:
        # Real chunk, textually supports the claim, but it's from the wrong
        # paper — the canonical faithfulness-vs-citation-accuracy split.
        report = GroundingReport(claims=[_claim(Verdict.GROUNDED, supporting_chunk_id=10)])
        acc = citation_accuracy(report, source_paper_ids=[1], chunk_id_to_paper_id={10: 99})
        assert acc == 0.0

    def test_no_grounded_claims_is_undefined(self) -> None:
        report = GroundingReport(claims=[_claim(Verdict.UNCITED)])
        assert citation_accuracy(report, source_paper_ids=[1], chunk_id_to_paper_id={}) is None

    def test_only_grounded_claims_count_toward_denominator(self) -> None:
        report = GroundingReport(
            claims=[
                _claim(Verdict.GROUNDED, supporting_chunk_id=10),
                _claim(Verdict.UNSUPPORTED, supporting_chunk_id=11),
            ]
        )
        acc = citation_accuracy(report, source_paper_ids=[1], chunk_id_to_paper_id={10: 1, 11: 99})
        assert acc == 1.0  # the unsupported claim isn't counted at all


class TestAggregate:
    def test_averages_per_mode_and_skips_undefined_scores(self) -> None:
        naive_ok = QueryResult(
            query_id="q1",
            complexity="simple",
            mode="naive",
            source_paper_ids=[1],
            retrieved_paper_ids=[1],
            chunk_id_to_paper_id={10: 1},
            report=GroundingReport(claims=[_claim(Verdict.GROUNDED, supporting_chunk_id=10)]),
            retrieval_ms=10.0,
            rerank_ms=0.0,
            generation_ms=20.0,
        )
        naive_no_claims = QueryResult(
            query_id="q2",
            complexity="simple",
            mode="naive",
            source_paper_ids=[2],
            retrieved_paper_ids=[2],
            chunk_id_to_paper_id={},
            report=GroundingReport(claims=[]),
            retrieval_ms=30.0,
            rerank_ms=0.0,
            generation_ms=40.0,
        )
        summary = aggregate([naive_ok, naive_no_claims])
        assert summary["naive"]["n_queries"] == 2
        assert summary["naive"]["context_precision"] == 1.0
        # faithfulness is only defined for naive_ok — the None from
        # naive_no_claims must not silently zero out the average.
        assert summary["naive"]["faithfulness"] == 1.0
        assert summary["naive"]["avg_retrieval_ms"] == 20.0

    def test_separate_modes_do_not_mix(self) -> None:
        def make(mode: str) -> QueryResult:
            return QueryResult(
                query_id="q",
                complexity="simple",
                mode=mode,
                source_paper_ids=[1],
                retrieved_paper_ids=[1],
                chunk_id_to_paper_id={},
                report=GroundingReport(claims=[]),
                retrieval_ms=0.0,
                rerank_ms=0.0,
                generation_ms=0.0,
            )

        summary = aggregate([make("naive"), make("hybrid"), make("agentic")])
        assert set(summary) == {"naive", "hybrid", "agentic"}


def test_score_returns_all_four_metrics() -> None:
    result = QueryResult(
        query_id="q",
        complexity="simple",
        mode="naive",
        source_paper_ids=[1],
        retrieved_paper_ids=[1],
        chunk_id_to_paper_id={10: 1},
        report=GroundingReport(claims=[_claim(Verdict.GROUNDED, supporting_chunk_id=10)]),
        retrieval_ms=0.0,
        rerank_ms=0.0,
        generation_ms=0.0,
    )
    result_scores = score(result)
    assert set(result_scores) == {
        "context_precision",
        "context_recall",
        "faithfulness",
        "citation_accuracy",
    }
