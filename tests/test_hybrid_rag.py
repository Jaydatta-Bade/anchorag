"""Hybrid mode tests: RRF is pure-function tested; sparse retrieval and the
full pipeline run against the docker Postgres with fake embedder/reranker/LLM.
"""

import asyncio
import math
import uuid

import pytest

from anchorag.config import Settings
from anchorag.ingestion import db
from anchorag.ingestion.embedder import EMBEDDING_DIM
from anchorag.retrieval.hybrid import HybridRag, retrieve_sparse, rrf_fuse
from anchorag.retrieval.naive import RetrievedChunk


def _unit_vector(seed: int) -> list[float]:
    raw = [math.sin(seed * (i + 1)) for i in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


def _chunk(chunk_id: int, text: str = "t", score: float = 0.0) -> RetrievedChunk:
    return RetrievedChunk(chunk_id, paper_id=1, chunk_index=0, text=text, score=score)


class TestRrfFuse:
    def test_chunk_in_both_lists_wins(self) -> None:
        dense = [_chunk(1), _chunk(2), _chunk(3)]
        sparse = [_chunk(4), _chunk(2), _chunk(5)]
        fused = rrf_fuse([dense, sparse])
        assert fused[0].chunk_id == 2  # only id present in both lists

    def test_scores_are_rrf_sums(self) -> None:
        fused = rrf_fuse([[_chunk(1)], [_chunk(1)]], rrf_k=60)
        assert fused[0].score == pytest.approx(2 / 61)

    def test_empty_lists_fuse_to_empty(self) -> None:
        assert rrf_fuse([[], []]) == []

    def test_single_list_preserves_order(self) -> None:
        dense = [_chunk(7), _chunk(8), _chunk(9)]
        assert [c.chunk_id for c in rrf_fuse([dense, []])] == [7, 8, 9]


@pytest.fixture(scope="module")
def database_url() -> str:
    url = Settings(_env_file=None).database_url

    async def probe() -> None:
        conn = await db.connect(url)
        await conn.close()

    try:
        asyncio.run(probe())
    except OSError:
        pytest.skip("Postgres not reachable — run `docker compose up -d`")
    return url


class FakeEmbedder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._mapping[t] for t in texts]


class FakeReranker:
    """Scores by presence of a marker substring — deterministic and obvious."""

    def __init__(self, marker: str) -> None:
        self._marker = marker

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [1.0 if self._marker in text else 0.0 for text in texts]


class FakeLLM:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return "hybrid answer"


def test_sparse_retrieval_finds_keyword_match(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        paper_id: int | None = None
        try:
            await db.init_schema(conn)
            source_idx = uuid.uuid4().int % 10**12
            paper_id = await db.insert_paper(conn, source_idx, "", "")
            token = f"zyzzogeton{source_idx % 1000}"  # unique, stemming-proof keyword
            await db.insert_chunks(
                conn,
                paper_id,
                [
                    (0, f"the rare {token} appears here", 5, _unit_vector(1)),
                    (1, "completely unrelated text", 3, _unit_vector(2)),
                ],
            )
            results = await retrieve_sparse(conn, f"where does the {token} appear?", k=10)
            assert results, "sparse retrieval found nothing"
            assert results[0].text == f"the rare {token} appears here"
        finally:
            if paper_id is not None:
                await conn.execute("DELETE FROM papers WHERE id=$1", paper_id)
            await conn.close()

    asyncio.run(scenario())


def test_hybrid_pipeline_reranks_fused_candidates(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        paper_id: int | None = None
        try:
            await db.init_schema(conn)
            source_idx = uuid.uuid4().int % 10**12
            paper_id = await db.insert_paper(conn, source_idx, "", "")
            token = f"quokkastudy{source_idx % 1000}"
            # dense-favored decoy vs keyword chunk the reranker should promote
            dense_vec, keyword_vec = _unit_vector(11), _unit_vector(29)
            await db.insert_chunks(
                conn,
                paper_id,
                [
                    (0, "dense-similar but off-topic chunk", 5, dense_vec),
                    (1, f"the {token} MARKER result is 42", 6, keyword_vec),
                ],
            )

            # NB: plainto_tsquery ANDs every content word, so the question's
            # vocabulary must overlap the chunk ("result" appears in both).
            question = f"what is the {token} result?"
            rag = HybridRag(
                FakeEmbedder({question: dense_vec}),
                FakeReranker("MARKER"),
                FakeLLM(),
                candidates=10,
            )
            chunks, retrieval_ms, rerank_ms = await rag.retrieve(conn, question, k=1)
            assert len(chunks) == 1
            # dense alone would rank the decoy first; reranker must flip it
            assert "MARKER" in chunks[0].text
            assert retrieval_ms > 0 and rerank_ms > 0
        finally:
            if paper_id is not None:
                await conn.execute("DELETE FROM papers WHERE id=$1", paper_id)
            await conn.close()

    asyncio.run(scenario())


def test_hybrid_answer_carries_mode_and_prompt(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        try:
            await db.init_schema(conn)
            llm = FakeLLM()
            rag = HybridRag(
                FakeEmbedder({"any question": _unit_vector(3)}),
                FakeReranker("MARKER"),
                llm,
                candidates=5,
            )
            result = await rag.answer(conn, "any question", k=2)
            assert result.mode == "hybrid"
            assert result.answer == "hybrid answer"
            assert "any question" in llm.prompts[0]
        finally:
            await conn.close()

    asyncio.run(scenario())
