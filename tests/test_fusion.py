from anchorag.agentic.fusion import dedupe_chunks, mmr_select
from anchorag.retrieval.naive import RetrievedChunk


def _chunk(chunk_id: int, score: float = 0.0, text: str = "t") -> RetrievedChunk:
    return RetrievedChunk(chunk_id, paper_id=1, chunk_index=0, text=text, score=score)


class TestDedupeChunks:
    def test_unique_chunks_across_lists_are_all_kept(self) -> None:
        list_a = [_chunk(1, 0.9), _chunk(2, 0.8)]
        list_b = [_chunk(3, 0.7)]
        deduped = dedupe_chunks([list_a, list_b])
        assert {c.chunk_id for c in deduped} == {1, 2, 3}

    def test_duplicate_chunk_keeps_the_higher_score(self) -> None:
        list_a = [_chunk(1, score=0.3)]
        list_b = [_chunk(1, score=0.9)]
        deduped = dedupe_chunks([list_a, list_b])
        assert len(deduped) == 1
        assert deduped[0].score == 0.9

    def test_result_is_sorted_by_score_descending(self) -> None:
        deduped = dedupe_chunks([[_chunk(1, 0.2), _chunk(2, 0.9), _chunk(3, 0.5)]])
        assert [c.chunk_id for c in deduped] == [2, 3, 1]

    def test_empty_lists_dedupe_to_empty(self) -> None:
        assert dedupe_chunks([[], []]) == []


class TestMmrSelect:
    def test_prefers_diversity_over_a_near_duplicate(self) -> None:
        # Query is equally "relevant" to all three candidates by raw dot
        # product, but B is a near-duplicate of A (same direction) while C
        # points a different way. MMR must pick the diverse C over the
        # redundant B once A has already been selected.
        query = [1.0, 1.0]
        chunk_a, chunk_b, chunk_c = _chunk(1), _chunk(2), _chunk(3)
        embeddings = {1: [1.0, 0.0], 2: [1.0, 0.0], 3: [0.0, 1.0]}

        selected = mmr_select(query, [chunk_a, chunk_b, chunk_c], embeddings, k=2)

        assert [c.chunk_id for c in selected] == [1, 3]

    def test_returns_fewer_than_k_if_pool_is_smaller(self) -> None:
        query = [1.0, 0.0]
        candidates = [_chunk(1), _chunk(2)]
        embeddings = {1: [1.0, 0.0], 2: [0.0, 1.0]}
        selected = mmr_select(query, candidates, embeddings, k=5)
        assert len(selected) == 2

    def test_candidates_missing_embeddings_are_skipped(self) -> None:
        query = [1.0, 0.0]
        candidates = [_chunk(1), _chunk(2)]
        embeddings = {1: [1.0, 0.0]}  # chunk 2 has no embedding
        selected = mmr_select(query, candidates, embeddings, k=5)
        assert [c.chunk_id for c in selected] == [1]

    def test_empty_candidates_selects_nothing(self) -> None:
        assert mmr_select([1.0, 0.0], [], {}, k=3) == []
