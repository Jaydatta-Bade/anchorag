"""Agentic pipeline integration tests: fake embedder/reranker/LLM, real
pgvector retrieval and real LangGraph execution end-to-end."""

import asyncio
import json
import math
import uuid

import pytest

from anchorag.agentic import AgenticRag
from anchorag.config import Settings
from anchorag.ingestion import db
from anchorag.ingestion.embedder import EMBEDDING_DIM


def _unit_vector(seed: int) -> list[float]:
    raw = [math.sin(seed * (i + 1)) for i in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


class FakeEmbedder:
    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self._mapping = mapping

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._mapping[t] for t in texts]


class FakeReranker:
    def __init__(self, marker: str) -> None:
        self._marker = marker

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [1.0 if self._marker in text else 0.0 for text in texts]


class DispatchLLM:
    """Routes planner prompts to a scripted decomposition, everything else
    (grounded synthesis) to a scripted cited answer."""

    def __init__(self, subquestions: list[str], grounded_reply: str) -> None:
        self.prompts: list[str] = []
        self._subquestions = subquestions
        self._grounded_reply = grounded_reply

    async def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if "Break the following question" in prompt:
            return json.dumps({"sub_questions": self._subquestions})
        return self._grounded_reply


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


def test_retrieve_runs_plan_retrieve_fuse_without_generating(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        paper_id: int | None = None
        try:
            await db.init_schema(conn)
            source_idx = uuid.uuid4().int % 10**12
            paper_id = await db.insert_paper(conn, source_idx, "", "")
            token = f"agentictoken{source_idx % 1000}"
            vec_kernel, vec_compare = _unit_vector(41), _unit_vector(43)
            await db.insert_chunks(
                conn,
                paper_id,
                [
                    (0, f"the {token} MARKER kernel is a convex loss function", 8, vec_kernel),
                    (1, f"the {token} MARKER method beats prior SVM baselines", 8, vec_compare),
                ],
            )

            sub_q1 = f"What {token} kernel is proposed?"
            sub_q2 = f"How does the {token} method compare to SVM?"
            embedder = FakeEmbedder(
                {
                    sub_q1: vec_kernel,
                    sub_q2: vec_compare,
                    f"compare the {token} kernel approach to SVM": vec_kernel,
                }
            )
            llm = DispatchLLM([sub_q1, sub_q2], grounded_reply="unused here")
            agentic = AgenticRag(embedder, FakeReranker("MARKER"), llm, sub_k=5)

            chunks, sub_questions, timings = await agentic.retrieve(
                conn, f"compare the {token} kernel approach to SVM", k=2
            )

            assert sub_questions == [sub_q1, sub_q2]
            assert 1 <= len(chunks) <= 2
            assert set(timings) >= {"planning_ms", "retrieval_ms", "fusion_ms"}
            assert all(v >= 0 for v in timings.values())
        finally:
            if paper_id is not None:
                await conn.execute("DELETE FROM papers WHERE id=$1", paper_id)
            await conn.close()

    asyncio.run(scenario())


def test_answer_runs_full_graph_and_grounds(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        paper_id: int | None = None
        try:
            await db.init_schema(conn)
            source_idx = uuid.uuid4().int % 10**12
            paper_id = await db.insert_paper(conn, source_idx, "", "")
            token = f"answertoken{source_idx % 1000}"
            vec = _unit_vector(51)
            await db.insert_chunks(
                conn, paper_id, [(0, f"the {token} MARKER result is conclusive", 5, vec)]
            )

            sub_q = f"What did the {token} study find?"
            query = f"summarize the {token} study"
            embedder = FakeEmbedder({sub_q: vec, query: vec})
            llm = DispatchLLM(
                [sub_q],
                grounded_reply=f"The {token} result is conclusive. [chunk:PLACEHOLDER]",
            )
            agentic = AgenticRag(embedder, FakeReranker("MARKER"), llm, sub_k=5)

            # Chunk IDs are DB-assigned, so patch the citation in after we
            # know the real ID retrieved — the synthesize node just needs
            # *some* answer text to verify against the actual chunk set.
            chunks, _, _ = await agentic.retrieve(conn, query, k=1)
            assert chunks, "setup failed: no chunk retrieved for the answer test"
            real_id = chunks[0].chunk_id
            llm._grounded_reply = f"The {token} result is conclusive. [chunk:{real_id}]"

            result = await agentic.answer(conn, query, k=1)
            assert result.mode == "agentic"
            assert result.sub_questions == [sub_q]
            assert result.report.all_grounded
            assert set(result.timings) >= {
                "planning_ms",
                "retrieval_ms",
                "fusion_ms",
                "generation_ms",
            }
        finally:
            if paper_id is not None:
                await conn.execute("DELETE FROM papers WHERE id=$1", paper_id)
            await conn.close()

    asyncio.run(scenario())
