"""The MCP `search` tool, through real MCP clients with a fake embedder and
reranker: in-process for the tool contract, over streamable HTTP for the
transport, /health and the forwarded-user header.

Guard tests (allowlist, bounds) need no database: a pool that fails on use
proves they refuse before any retrieval happens.
"""

import asyncio
import logging
import math
import uuid
from typing import Any

import httpx2
import pytest
from mcp import Client, ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent

from anchorag.ingestion import db
from anchorag.ingestion.embedder import EMBEDDING_DIM
from anchorag.mcp_server import MAX_K, MAX_QUERY_CHARS, build_server

COLLECTION = "test-policies"


def _unit_vector(seed: int) -> list[float]:
    raw = [math.sin(seed * (i + 1)) for i in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


class FakeEmbedder:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [self.vector for _ in texts]


class FakeReranker:
    def score(self, query: str, texts: list[str]) -> list[float]:
        return [1.0 if "EUR" in text else 0.1 for text in texts]


class UnusablePool:
    def acquire(self) -> Any:
        raise AssertionError("the tool must refuse before touching the database")

    async def close(self) -> None:
        pass


@pytest.fixture
def no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    async def create_pool(url: str) -> UnusablePool:
        return UnusablePool()

    async def check_embedding_dim(pool: Any, expected: int) -> None:
        pass

    monkeypatch.setattr(db, "create_pool", create_pool)
    monkeypatch.setattr(db, "check_embedding_dim", check_embedding_dim)


def _server(database_url: str = "postgresql://unused", collection: str = COLLECTION, **kw: Any):
    embedder = kw.pop("embedder", FakeEmbedder(_unit_vector(1)))
    return build_server(embedder, FakeReranker(), database_url, frozenset({collection}), **kw)


async def _call(server, **arguments: Any) -> CallToolResult:
    async with Client(server) as client:
        return await client.call_tool("search", arguments)


def _error_text(result: CallToolResult) -> str:
    assert result.is_error
    return "".join(b.text for b in result.content if isinstance(b, TextContent))


class TestGuards:
    def test_collection_off_the_allowlist_is_a_tool_error(self, no_database: None) -> None:
        result = asyncio.run(_call(_server(), query="spend limits", collection="arxiv"))
        assert "'arxiv' is not available" in _error_text(result)

    @pytest.mark.parametrize(
        "arguments",
        [
            {"query": ""},
            {"query": "x" * (MAX_QUERY_CHARS + 1)},
            {"query": "ok", "k": 0},
            {"query": "ok", "k": MAX_K + 1},
        ],
    )
    def test_out_of_bounds_arguments_are_rejected(
        self, no_database: None, arguments: dict[str, Any]
    ) -> None:
        result = asyncio.run(_call(_server(), collection=COLLECTION, **arguments))
        assert "validation error" in _error_text(result)

    def test_whitespace_only_query_is_rejected(self, no_database: None) -> None:
        result = asyncio.run(_call(_server(), query="   ", collection=COLLECTION))
        assert "non-whitespace" in _error_text(result)

    def test_models_are_warmed_at_startup(self, no_database: None) -> None:
        embedder = FakeEmbedder(_unit_vector(1))

        async def connect_only() -> None:
            async with Client(_server(embedder=embedder)) as client:
                await client.list_tools()

        asyncio.run(connect_only())
        assert embedder.calls == [["warmup"]]


@pytest.fixture
def seeded_collection(database_url: str):
    """A two-chunk policy document in a throwaway collection."""
    collection = f"test-{uuid.uuid4().hex[:12]}"
    vector = _unit_vector(77)

    async def seed() -> None:
        conn = await db.connect(database_url)
        try:
            await db.init_schema(conn)
            await db.upsert_document(
                conn,
                collection,
                f"file:///{collection}/procurement.md",
                "Acme Procurement Policy",
                [
                    (0, "## 1. Scope\n\nAll software.", 4, "1. Scope", vector),
                    (1, "## 3. Spend\n\nUp to EUR 10,000.", 6, "3. Spend", vector),
                ],
            )
        finally:
            await conn.close()

    async def drop() -> None:
        conn = await db.connect(database_url)
        try:
            await conn.execute("DELETE FROM papers WHERE collection=$1", collection)
        finally:
            await conn.close()

    asyncio.run(seed())
    yield collection, vector
    asyncio.run(drop())


def test_search_returns_reranked_cited_chunks(database_url: str, seeded_collection) -> None:
    collection, vector = seeded_collection
    server = _server(database_url, collection, embedder=FakeEmbedder(vector))
    result = asyncio.run(_call(server, query="spend approval", collection=collection, k=2))

    assert not result.is_error
    data = result.structured_content
    assert data is not None and data["collection"] == collection
    top, second = data["results"]
    assert set(top) == {"chunk_id", "document", "section", "text", "score"}
    assert (top["document"], top["section"]) == ("Acme Procurement Policy", "3. Spend")
    assert "EUR 10,000" in top["text"] and top["score"] > second["score"]
    assert isinstance(top["chunk_id"], int)


def test_search_with_no_matches_returns_an_empty_list(database_url: str) -> None:
    empty = f"test-{uuid.uuid4().hex[:12]}"
    result = asyncio.run(_call(_server(database_url, empty), query="anything", collection=empty))
    assert not result.is_error
    assert result.structured_content == {"collection": empty, "results": []}


def test_streamable_http_serves_health_search_and_logs_user(
    database_url: str, seeded_collection, caplog: pytest.LogCaptureFixture
) -> None:
    collection, vector = seeded_collection
    app = _server(database_url, collection, embedder=FakeEmbedder(vector)).streamable_http_app()

    async def scenario() -> tuple[int, CallToolResult]:
        async with app.router.lifespan_context(app):
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(
                transport=transport, base_url="http://127.0.0.1:8120"
            ) as plain:
                health = (await plain.get("/health")).status_code
            async with (
                httpx2.AsyncClient(
                    transport=transport, headers={"X-VendorGate-User": "alice@example.com"}
                ) as http,
                streamable_http_client("http://127.0.0.1:8120/mcp", http_client=http) as streams,
                ClientSession(*streams) as session,
            ):
                await session.initialize()
                result = await session.call_tool(
                    "search", {"query": "spend", "collection": collection}
                )
        return health, result

    with caplog.at_level(logging.INFO, logger="anchorag.mcp_server"):
        health, result = asyncio.run(scenario())

    assert health == 200
    assert not result.is_error and len(result.structured_content["results"]) == 2
    assert any("user=alice@example.com" in r.getMessage() for r in caplog.records)


def test_server_refuses_to_start_on_an_index_built_for_another_model(database_url: str) -> None:
    app = _server(database_url, embedding_dim=EMBEDDING_DIM // 2).streamable_http_app()

    async def start() -> None:
        async with app.router.lifespan_context(app):
            pass

    with pytest.raises(db.EmbeddingDimMismatch, match=f"holds {EMBEDDING_DIM}-dim"):
        asyncio.run(start())
