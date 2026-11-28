"""MCP retrieval server: one `search` tool over allowlisted collections.

    MCP_ALLOWED_COLLECTIONS=vendorgate-policies uv run python -m anchorag.mcp_server

Serves streamable HTTP at http://127.0.0.1:8120/mcp, plus GET /health.

Retrieval only (ADR-style note): `search` returns reranked chunks with stable
ids and never calls an LLM. The caller is itself an agent that writes its own
cited answer, so it needs the raw evidence, not AnchorAG's prose — and the
server needs no LLM API key. The "no uncited claims" rule moves to the caller,
which now has everything it needs to cite: chunk id, document and section.

Exposure: only collections on MCP_ALLOWED_COLLECTIONS are searchable (the
arXiv corpus is not, unless listed), and the server binds to localhost with
no auth of its own. The X-VendorGate-User header is logged for traceability
only; it is not an authorisation decision.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated

import asyncpg
import uvicorn
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel, Field
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse

from anchorag import __version__
from anchorag.config import Settings, get_settings
from anchorag.ingestion import db
from anchorag.ingestion.embedder import (
    EMBEDDING_DIM,
    CachingEmbedder,
    Embedder,
    SentenceEmbedder,
)
from anchorag.retrieval.hybrid import HybridRag
from anchorag.retrieval.reranker import CrossEncoderReranker, Reranker

log = logging.getLogger(__name__)

MAX_QUERY_CHARS = 1000
MAX_K = 20
USER_HEADER = "x-vendorgate-user"


class SearchHit(BaseModel):
    chunk_id: int
    document: str
    section: str | None
    text: str
    score: float  # cross-encoder relevance; higher is better, not a probability


class SearchResponse(BaseModel):
    collection: str
    results: list[SearchHit]


class _NoGeneration:
    """Stands in for HybridRag's LLM: `search` only calls retrieve(), never answer()."""

    async def generate(self, prompt: str) -> str:
        raise RuntimeError("The MCP search tool must not call an LLM")


@dataclass(frozen=True)
class SearchDeps:
    pool: asyncpg.Pool
    rag: HybridRag


def build_server(
    embedder: Embedder,
    reranker: Reranker,
    database_url: str,
    allowed_collections: frozenset[str],
    *,
    embedding_dim: int = EMBEDDING_DIM,
    warm_models: bool = True,
) -> MCPServer[SearchDeps]:
    """Build the MCP server; models and the DB pool are set up in its lifespan."""

    @asynccontextmanager
    async def lifespan(_: MCPServer[SearchDeps]) -> AsyncIterator[SearchDeps]:
        if not allowed_collections:
            log.warning("MCP_ALLOWED_COLLECTIONS is empty: every search will be refused")
        if warm_models:
            # Blocking on purpose: /health only answers once start-up is done,
            # so the first real search doesn't pay the ~10s model load.
            await asyncio.to_thread(embedder.embed_texts, ["warmup"])
            await asyncio.to_thread(reranker.score, "warmup", ["warmup"])
            log.info("Model warm-up complete")
        pool = await db.create_pool(database_url)
        try:
            # Before warm-up: a database built with another embedding model
            # should stop the server at once, not after a slow model load.
            await db.check_embedding_dim(pool, embedding_dim)
            yield SearchDeps(pool, HybridRag(embedder, reranker, _NoGeneration()))
        finally:
            await pool.close()

    server = MCPServer(
        "anchorag",
        version=__version__,
        instructions=(
            "Hybrid (dense + keyword) search with cross-encoder reranking over "
            "named document collections. Returns source chunks to cite, not answers."
        ),
        lifespan=lifespan,
    )

    @server.tool()
    async def search(
        query: Annotated[str, Field(min_length=1, max_length=MAX_QUERY_CHARS)],
        collection: str,
        ctx: Context[SearchDeps],
        k: Annotated[int, Field(ge=1, le=MAX_K)] = 5,
    ) -> SearchResponse:
        """Search one document collection and return the top-k chunks to cite.

        Each result carries a stable chunk_id, the document title, the nearest
        section heading and the chunk text. No results is an empty list.
        """
        if collection not in allowed_collections:
            raise ToolError(f"Collection {collection!r} is not available on this server")
        if not query.strip():
            raise ToolError("query must contain non-whitespace text")

        deps = ctx.request_context.lifespan_context
        async with deps.pool.acquire() as conn:
            chunks, retrieval_ms, rerank_ms = await deps.rag.retrieve(
                conn, query, k=k, collection=collection
            )
            titles = await db.document_titles(conn, sorted({c.paper_id for c in chunks}))

        headers = {name.lower(): value for name, value in (ctx.headers or {}).items()}
        # Query text is not logged: callers may send business-sensitive details.
        log.info(
            "search collection=%s k=%d results=%d retrieval_ms=%.0f rerank_ms=%.0f user=%s",
            collection,
            k,
            len(chunks),
            retrieval_ms,
            rerank_ms,
            headers.get(USER_HEADER, "-"),
        )
        return SearchResponse(
            collection=collection,
            results=[
                SearchHit(
                    chunk_id=c.chunk_id,
                    document=titles[c.paper_id],
                    section=c.section,
                    text=c.text,
                    score=c.score,
                )
                for c in chunks
            ],
        )

    @server.custom_route("/health", methods=["GET"])
    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "version": __version__})

    return server


def create_app(settings: Settings) -> Starlette:
    """The production ASGI app: models, database and allowlist from settings."""
    server = build_server(
        # Query-side cache, as in the API: agents often repeat a search.
        CachingEmbedder(SentenceEmbedder(settings.embedding_model, settings.embedding_dim)),
        CrossEncoderReranker(settings.reranker_model),
        settings.database_url,
        settings.mcp_allowed_collections,
        embedding_dim=settings.embedding_dim,
    )
    return server.streamable_http_app(host=settings.mcp_host)


def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    log.info(
        "Starting AnchorAG MCP server on %s:%d, collections=%s, embedder=%s, reranker=%s",
        settings.mcp_host,
        settings.mcp_port,
        sorted(settings.mcp_allowed_collections),
        settings.embedding_model,
        settings.reranker_model,
    )
    uvicorn.run(create_app(settings), host=settings.mcp_host, port=settings.mcp_port)


if __name__ == "__main__":
    main()
