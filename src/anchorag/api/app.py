import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google.genai.errors import APIError as GenaiAPIError
from openai import APIError as OpenAIAPIError
from pydantic import BaseModel, Field

from anchorag import __version__
from anchorag.agentic import AgenticRag
from anchorag.config import get_settings
from anchorag.grounding.service import generate_grounded
from anchorag.ingestion import db
from anchorag.ingestion.embedder import BgeM3Embedder
from anchorag.llm import build_llm
from anchorag.retrieval.hybrid import HybridRag
from anchorag.retrieval.naive import NaiveRag
from anchorag.retrieval.reranker import BgeReranker
from anchorag.retrieval.router import QueryRouter, RouterError

log = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    # None (default) = let the router decide. Explicit values bypass it —
    # useful for benchmarking modes head-to-head against the same query.
    mode: Literal["naive", "hybrid", "agentic"] | None = None


class ChunkResponse(BaseModel):
    chunk_id: int
    paper_id: int
    chunk_index: int
    text: str
    score: float


class ClaimResponse(BaseModel):
    text: str
    cited_ids: list[int]
    verdict: str
    support_score: float


class GroundingResponse(BaseModel):
    all_grounded: bool
    claims: list[ClaimResponse]


class QueryResponse(BaseModel):
    answer: str
    mode: str
    routed_mode: str | None = None
    routing_reasoning: str | None = None
    sub_questions: list[str] | None = None
    chunks: list[ChunkResponse]
    grounding: GroundingResponse
    retrieval_ms: float
    rerank_ms: float = 0.0
    generation_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.pool = await db.create_pool(settings.database_url)
    # Models are lazy — they load on first use, not at boot.
    app.state.embedder = BgeM3Embedder()
    app.state.reranker = BgeReranker()
    yield
    await app.state.pool.close()


def create_app() -> FastAPI:
    app = FastAPI(title="AnchorAG", version=__version__, lifespan=lifespan)

    # Permissive for local dev / the Phase 9 frontend calling this API
    # directly from the browser. Tighten to specific origins before any
    # real deployment (Phase 10).
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/query")
    async def query(request: QueryRequest) -> QueryResponse:
        settings = get_settings()
        try:
            llm = build_llm(
                settings.gemini_api_key,
                settings.generation_model,
                settings.moonshot_api_key,
                settings.moonshot_model,
                settings.openai_api_key,
                settings.openai_model,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        routed_mode: str | None = None
        routing_reasoning: str | None = None
        effective_mode = request.mode
        if effective_mode is None:
            try:
                decision = await QueryRouter(llm).route(request.query)
            except RouterError as exc:
                # Fail loud per project principle #4 — a broken router must
                # surface as an error, not silently pick a mode.
                raise HTTPException(status_code=502, detail=f"Routing failed: {exc}") from exc
            routed_mode = decision.mode
            routing_reasoning = decision.reasoning
            effective_mode = decision.mode

        sub_questions: list[str] | None = None
        try:
            async with app.state.pool.acquire() as conn:
                if effective_mode == "agentic":
                    agentic = AgenticRag(app.state.embedder, app.state.reranker, llm)
                    chunks, sub_questions, timings = await agentic.retrieve(
                        conn, request.query, k=request.k
                    )
                    retrieval_ms = timings.get("planning_ms", 0.0) + timings.get(
                        "retrieval_ms", 0.0
                    )
                    rerank_ms = timings.get("fusion_ms", 0.0)
                elif effective_mode == "hybrid":
                    rag = HybridRag(app.state.embedder, app.state.reranker, llm)
                    chunks, retrieval_ms, rerank_ms = await rag.retrieve(
                        conn, request.query, k=request.k
                    )
                else:
                    naive = NaiveRag(app.state.embedder, llm)
                    chunks, retrieval_ms = await naive.retrieve(conn, request.query, k=request.k)
                    rerank_ms = 0.0

            # All modes share the grounding layer: cited generation + verification.
            generation = await generate_grounded(
                llm, request.query, {c.chunk_id: c.text for c in chunks}
            )
        except (OpenAIAPIError, GenaiAPIError) as exc:
            # Fail loud (logged with full traceback), but the client gets a
            # clean error response instead of a raw 500 + stack trace —
            # consistent with the router's error handling above.
            log.exception("LLM provider call failed for query=%r", request.query)
            raise HTTPException(
                status_code=502, detail=f"LLM provider request failed: {exc}"
            ) from exc
        return QueryResponse(
            answer=generation.answer,
            mode=effective_mode,
            routed_mode=routed_mode,
            routing_reasoning=routing_reasoning,
            sub_questions=sub_questions,
            chunks=[
                ChunkResponse(
                    chunk_id=c.chunk_id,
                    paper_id=c.paper_id,
                    chunk_index=c.chunk_index,
                    text=c.text,
                    score=c.score,
                )
                for c in chunks
            ],
            grounding=GroundingResponse(
                all_grounded=generation.report.all_grounded,
                claims=[
                    ClaimResponse(
                        text=c.text,
                        cited_ids=list(c.cited_ids),
                        verdict=c.verdict.value,
                        support_score=c.support_score,
                    )
                    for c in generation.report.claims
                ],
            ),
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            generation_ms=generation.generation_ms,
        )

    return app


app = create_app()
