"""Grounding verifier tests — this module must never silently fail, so the
coverage here includes the adversarial cases from CLAUDE.md, most importantly
a claim stitched together from two unrelated chunks."""

from anchorag.grounding import Verdict, verify_answer
from anchorag.grounding.prompts import format_context
from anchorag.grounding.verifier import coverage, split_claims

CHUNKS = {
    1: "Transformer models use self-attention to weigh token relationships "
    "across the entire input sequence, enabling parallel processing.",
    2: "Zebrafish embryos are transparent, which makes them ideal for "
    "observing organ development in vivo under a light microscope.",
    3: "The study measured attention entropy across twelve transformer layers "
    "and found it decreases monotonically with depth.",
}


class TestGroundedClaims:
    def test_fully_supported_claim_is_grounded(self) -> None:
        answer = "Transformer models use self-attention to weigh token relationships. [chunk:1]"
        report = verify_answer(answer, CHUNKS)
        assert len(report.claims) == 1
        assert report.claims[0].verdict == Verdict.GROUNDED
        assert report.claims[0].supporting_chunk_id == 1
        assert report.all_grounded

    def test_multiple_grounded_claims(self) -> None:
        answer = (
            "Transformers process the input sequence in parallel using "
            "self-attention. [chunk:1] Attention entropy decreases "
            "monotonically with layer depth. [chunk:3]"
        )
        report = verify_answer(answer, CHUNKS)
        assert [c.verdict for c in report.claims] == [Verdict.GROUNDED, Verdict.GROUNDED]


class TestAdversarialCases:
    def test_claim_combining_two_unrelated_chunks_is_flagged(self) -> None:
        # The composite assertion (transformers ↔ zebrafish) exists in NEITHER
        # chunk — each half is real, the combination is a hallucination.
        answer = (
            "Transformer self-attention enables parallel processing of "
            "transparent zebrafish embryos during organ development. "
            "[chunk:1] [chunk:2]"
        )
        report = verify_answer(answer, CHUNKS)
        assert report.claims[0].verdict == Verdict.SYNTHESIZED
        assert not report.all_grounded

    def test_hallucinated_chunk_id_is_a_hard_failure(self) -> None:
        answer = "Attention entropy decreases with depth. [chunk:999]"
        report = verify_answer(answer, CHUNKS)
        assert report.claims[0].verdict == Verdict.UNKNOWN_CHUNK

    def test_claim_citing_real_but_irrelevant_chunk_is_unsupported(self) -> None:
        answer = "The moon is made of basaltic rock and anorthosite. [chunk:2]"
        report = verify_answer(answer, CHUNKS)
        assert report.claims[0].verdict == Verdict.UNSUPPORTED
        assert report.claims[0].support_score < 0.5

    def test_uncited_factual_sentence_is_flagged(self) -> None:
        answer = (
            "Transformers use self-attention across the input sequence. [chunk:1] "
            "They were invented in 2017 by researchers at Google."
        )
        report = verify_answer(answer, CHUNKS)
        assert report.claims[1].verdict == Verdict.UNCITED
        assert len(report.flagged) == 1


class TestEdgeCases:
    def test_empty_answer_has_no_grounded_guarantee(self) -> None:
        report = verify_answer("", CHUNKS)
        assert report.claims == []
        assert not report.all_grounded  # vacuous truth is not a guarantee

    def test_multi_citation_where_one_chunk_fully_supports_is_grounded(self) -> None:
        answer = (
            "Attention entropy decreases monotonically across transformer "
            "layers. [chunk:1] [chunk:3]"
        )
        report = verify_answer(answer, CHUNKS)
        assert report.claims[0].verdict == Verdict.GROUNDED
        assert report.claims[0].supporting_chunk_id == 3

    def test_split_claims_attaches_citations_to_their_sentence(self) -> None:
        answer = "First fact. [chunk:1] Second fact. [chunk:2] [chunk:3]"
        claims = split_claims(answer)
        assert claims[0][1] == (1,)
        assert claims[1][1] == (2, 3)

    def test_llm_citation_format_variants_are_parsed(self) -> None:
        # Observed in the wild (Gemini): comma-combined IDs in one bracket.
        assert split_claims("A fact. [chunk:4, chunk:5]")[0][1] == (4, 5)
        assert split_claims("A fact. [chunks: 1, 2]")[0][1] == (1, 2)
        assert split_claims("A fact. [chunk:7,8]")[0][1] == (7, 8)

    def test_coverage_is_stopword_insensitive(self) -> None:
        assert coverage("the of and to in", "anything") == 1.0

    def test_format_context_labels_chunks_with_ids(self) -> None:
        context = format_context({7: "seven text", 9: "nine text"})
        assert "[chunk:7]\nseven text" in context
        assert "[chunk:9]\nnine text" in context
