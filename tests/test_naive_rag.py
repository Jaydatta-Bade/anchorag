"""Naive RAG tests: fake embedder + fake LLM, real pgvector retrieval."""

import asyncio
import math
import uuid

import pytest

from anchorag.config import Settings
from anchorag.ingestion import db
from anchorag.ingestion.embedder import EMBEDDING_DIM
from anchorag.retrieval.naive import NaiveRag, retrieve_dense


def _unit_vector(seed: int) -> list[float]:
    raw = [math.sin(seed * (i + 1)) for i in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


class FakeEmbedder:
    """Maps known texts to fixed unit vectors."""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._mapping[t] for t in texts]


class FakeLLM:
    def __init__(self, reply: str = "a grounded answer") -> None:
        self.prompts: list[str] = []
        self._reply = reply

    async def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._reply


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


def test_naive_rag_retrieves_and_prompts_with_top_chunk(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        paper_id: int | None = None
        try:
            await db.init_schema(conn)
            source_idx = uuid.uuid4().int % 10**12
            paper_id = await db.insert_paper(conn, source_idx, "abstract", "")
            target, decoy = _unit_vector(13), _unit_vector(31)
            await db.insert_chunks(
                conn,
                paper_id,
                [
                    (0, "grasshoppers communicate with song", 5, target),
                    (1, "unrelated decoy content", 3, decoy),
                ],
            )

            question = "how do grasshoppers communicate?"
            embedder = FakeEmbedder({question: target})
            llm = FakeLLM()
            result = await NaiveRag(embedder, llm).answer(conn, question, k=2)

            assert result.mode == "naive"
            assert result.answer == "a grounded answer"
            assert result.chunks[0].text == "grasshoppers communicate with song"
            assert result.chunks[0].score == pytest.approx(1.0, abs=1e-4)
            # The prompt must carry the retrieved context and the question.
            assert "grasshoppers communicate with song" in llm.prompts[0]
            assert question in llm.prompts[0]
            assert result.retrieval_ms > 0 and result.generation_ms > 0
        finally:
            if paper_id is not None:
                await conn.execute("DELETE FROM papers WHERE id=$1", paper_id)
            await conn.close()

    asyncio.run(scenario())


def test_retrieve_dense_respects_k(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        try:
            await db.init_schema(conn)
            chunks = await retrieve_dense(conn, _unit_vector(5), k=3)
            assert len(chunks) <= 3
            # scores must be sorted best-first
            scores = [c.score for c in chunks]
            assert scores == sorted(scores, reverse=True)
        finally:
            await conn.close()

    asyncio.run(scenario())
