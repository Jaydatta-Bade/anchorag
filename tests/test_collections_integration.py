"""Collections against the docker Postgres: idempotent schema upgrade and
collection-filtered dense, sparse and hybrid retrieval.

Each test writes into its own uniquely named collections and deletes them
afterwards, so it is safe to run against a database holding the real corpus.
"""

import asyncio
import math
import uuid

import pytest

from anchorag.ingestion import db
from anchorag.ingestion.embedder import EMBEDDING_DIM
from anchorag.retrieval.hybrid import HybridRag, retrieve_sparse
from anchorag.retrieval.naive import retrieve_dense


def _unit_vector(seed: int) -> list[float]:
    raw = [math.sin(seed * (i + 1)) for i in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


class FakeEmbedder:
    def __init__(self, vector: list[float]) -> None:
        self._vector = vector

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._vector for _ in texts]


class FakeReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(len(text)) for text in texts]


class FakeLLM:
    async def generate(self, prompt: str) -> str:
        raise AssertionError("retrieval must not generate")


def _collection() -> str:
    return f"test-{uuid.uuid4().hex[:12]}"


async def _seed(conn, token: str, vector: list[float]) -> tuple[str, str]:
    """Two collections holding an identical chunk; returns their names."""
    first, second = _collection(), _collection()
    for collection in (first, second):
        await db.upsert_document(
            conn,
            collection,
            f"file:///{collection}/doc.md",
            f"Doc in {collection}",
            [(0, f"the {token} rule lives in {collection}", 6, "1. Rules", vector)],
        )
    return first, second


async def _drop(conn, *collections: str) -> None:
    await conn.execute("DELETE FROM papers WHERE collection = ANY($1)", list(collections))


def test_init_schema_is_idempotent_and_keeps_existing_rows_in_arxiv(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        paper_id: int | None = None
        try:
            await db.init_schema(conn)
            paper_id = await db.insert_paper(conn, uuid.uuid4().int % 10**12, "", "")
            await db.insert_chunks(conn, paper_id, [(0, "legacy chunk", 2, _unit_vector(1))])

            await db.init_schema(conn)  # re-running on a populated database is a no-op

            row = await conn.fetchrow(
                """
                SELECT p.collection AS paper_collection, c.collection AS chunk_collection,
                       c.section
                FROM papers p JOIN chunks c ON c.paper_id = p.id WHERE p.id = $1
                """,
                paper_id,
            )
            assert row["paper_collection"] == db.ARXIV_COLLECTION
            assert row["chunk_collection"] == db.ARXIV_COLLECTION
            assert row["section"] is None
        finally:
            if paper_id is not None:
                await conn.execute("DELETE FROM papers WHERE id=$1", paper_id)
            await conn.close()

    asyncio.run(scenario())


def test_dense_retrieval_filters_by_collection(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        vector = _unit_vector(4242)
        first, second = await _seed(conn, "dense", vector)
        try:
            only_first = await retrieve_dense(conn, vector, k=5, collection=first)
            assert [c.text for c in only_first] == [f"the dense rule lives in {first}"]
            assert only_first[0].section == "1. Rules"

            # None searches everything: both identical chunks tie for the top.
            unfiltered = await retrieve_dense(conn, vector, k=2)
            assert {c.text for c in unfiltered} == {
                f"the dense rule lives in {first}",
                f"the dense rule lives in {second}",
            }
        finally:
            await _drop(conn, first, second)
            await conn.close()

    asyncio.run(scenario())


def test_sparse_retrieval_filters_by_collection(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        token = f"xylobrant{uuid.uuid4().hex[:6]}"
        first, second = await _seed(conn, token, _unit_vector(7))
        try:
            filtered = await retrieve_sparse(conn, f"{token} rule", k=10, collection=second)
            assert [c.text for c in filtered] == [f"the {token} rule lives in {second}"]

            unfiltered = await retrieve_sparse(conn, f"{token} rule", k=10)
            assert len(unfiltered) == 2
        finally:
            await _drop(conn, first, second)
            await conn.close()

    asyncio.run(scenario())


def test_hybrid_retrieval_filters_by_collection(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        vector = _unit_vector(9001)
        token = f"quillwort{uuid.uuid4().hex[:6]}"
        first, second = await _seed(conn, token, vector)
        empty = _collection()
        try:
            rag = HybridRag(FakeEmbedder(vector), FakeReranker(), FakeLLM(), candidates=10)
            chunks, _, _ = await rag.retrieve(conn, f"{token} rule", k=5, collection=first)
            assert [c.text for c in chunks] == [f"the {token} rule lives in {first}"]

            nothing, _, rerank_ms = await rag.retrieve(conn, "anything", k=5, collection=empty)
            assert nothing == [] and rerank_ms == 0.0
        finally:
            await _drop(conn, first, second)
            await conn.close()

    asyncio.run(scenario())


def test_upsert_document_rejects_empty_records(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        try:
            with pytest.raises(ValueError, match="no records"):
                await db.upsert_document(conn, _collection(), "file:///x.md", "X", [])
        finally:
            await conn.close()

    asyncio.run(scenario())
