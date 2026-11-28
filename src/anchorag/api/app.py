import asyncio
import contextlib
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from google.genai.errors import APIError as GenaiAPIError
from openai import APIError as OpenAIAPIError
from pydantic import BaseModel, Field

from anchorag import __version__
from anchorag.agentic import AgenticRag
from anchorag.api.cache import ResponseCache
from anchorag.config import get_settings
from anchorag.grounding.service import generate_grounded, grounded_prompt, verify_and_log
from anchorag.ingestion import db
from anchorag.ingestion.db import ARXIV_COLLECTION
from anchorag.ingestion.embedder import CachingEmbedder, SentenceEmbedder
from anchorag.llm import build_llm
from anchorag.llm.client import stream_generate
from anchorag.retrieval.condense import ChatTurn, condense_query, format_history
from anchorag.retrieval.hybrid import HybridRag
from anchorag.retrieval.naive import NaiveRag
from anchorag.retrieval.reranker import CrossEncoderReranker
from anchorag.retrieval.router import QueryRouter, RouterError

log = logging.getLogger(__name__)


class ChatTurnRequest(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    # None (default) = let the router decide. Explicit values bypass it —
    # useful for benchmarking modes head-to-head against the same query.
    mode: Literal["naive", "hybrid", "agentic"] | None = None
    # Prior turns of this thread (client-held; the backend stays stateless).
    # Follow-ups are condensed into a standalone question before retrieval.
    history: list[ChatTurnRequest] = Field(default_factory=list, max_length=24)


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
    cached: bool = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.pool = await db.create_pool(settings.database_url)
    # Query embeddings go through an LRU cache; repeated questions skip
    # the encode. (Ingestion uses a bare embedder — see CachingEmbedder.)
    app.state.embedder = CachingEmbedder(
        SentenceEmbedder(settings.embedding_model, settings.embedding_dim)
    )
    app.state.reranker = CrossEncoderReranker(settings.reranker_model)
    app.state.response_cache = (
        ResponseCache(settings.response_cache_size, settings.response_cache_ttl_s)
        if settings.response_cache_size > 0
        else None
    )

    # Warm the models in the background so the first query doesn't pay the
    # ~10s load; startup itself stays fast and /health is green immediately.
    warmup_task = None
    if settings.warm_models_on_startup:

        def _warm() -> None:
            app.state.embedder.embed_texts(["warmup"])
            app.state.reranker.score("warmup", ["warmup"])
            log.info("Model warm-up complete")

        warmup_task = asyncio.create_task(asyncio.to_thread(_warm))

    yield
    if warmup_task is not None:
        warmup_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await warmup_task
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

    @app.get("/stats")
    async def stats() -> dict[str, int]:
        """Live corpus size — the frontend displays this instead of a
        hardcoded number that drifts out of date as ingestion grows."""
        async with app.state.pool.acquire() as conn:
            papers, chunks = await db.counts(conn, ARXIV_COLLECTION)
        return {"papers": papers, "chunks": chunks}

    def _build_llm_or_503():
        settings = get_settings()
        try:
            return build_llm(
                settings.gemini_api_key,
                settings.generation_model,
                settings.moonshot_api_key,
                settings.moonshot_model,
                settings.openai_api_key,
                settings.openai_model,
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    async def _retrieve(llm, mode: str, query: str, k: int):
        """Shared by /query and /query/stream.

        Pinned to the arXiv collection: this API answers over the paper corpus,
        and side collections (e.g. policies served over MCP) must not leak in.

        Returns (chunks, retrieval_ms, rerank_ms, sub_questions).
        """
        sub_questions: list[str] | None = None
        async with app.state.pool.acquire() as conn:
            if mode == "agentic":
                agentic = AgenticRag(
                    app.state.embedder, app.state.reranker, llm, collection=ARXIV_COLLECTION
                )
                chunks, sub_questions, timings = await agentic.retrieve(conn, query, k=k)
                retrieval_ms = timings.get("planning_ms", 0.0) + timings.get("retrieval_ms", 0.0)
                rerank_ms = timings.get("fusion_ms", 0.0)
            elif mode == "hybrid":
                rag = HybridRag(app.state.embedder, app.state.reranker, llm)
                chunks, retrieval_ms, rerank_ms = await rag.retrieve(
                    conn, query, k=k, collection=ARXIV_COLLECTION
                )
            else:
                naive = NaiveRag(app.state.embedder, llm)
                chunks, retrieval_ms = await naive.retrieve(
                    conn, query, k=k, collection=ARXIV_COLLECTION
                )
                rerank_ms = 0.0
        return chunks, retrieval_ms, rerank_ms, sub_questions

    def _build_response(
        *, answer, report, mode, routed_mode, routing_reasoning, sub_questions,
        chunks, retrieval_ms, rerank_ms, generation_ms,
    ) -> QueryResponse:  # fmt: skip
        return QueryResponse(
            answer=answer,
            mode=mode,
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
                all_grounded=report.all_grounded,
                claims=[
                    ClaimResponse(
                        text=c.text,
                        cited_ids=list(c.cited_ids),
                        verdict=c.verdict.value,
                        support_score=c.support_score,
                    )
                    for c in report.claims
                ],
            ),
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            generation_ms=generation_ms,
        )

    @app.post("/query")
    async def query(request: QueryRequest) -> QueryResponse:
        cache: ResponseCache | None = app.state.response_cache
        # Follow-ups depend on their thread — caching by query text alone
        # would cross-contaminate threads, so history requests skip the cache.
        use_cache = cache is not None and not request.history
        cache_key = (request.query, request.mode, request.k)
        if use_cache and (hit := cache.get(cache_key)) is not None:
            log.info("Response cache hit for query=%r mode=%s", request.query, request.mode)
            return hit.model_copy(update={"cached": True})

        llm = _build_llm_or_503()

        history = [ChatTurn(t.role, t.content) for t in request.history]
        try:
            effective_query = (
                await condense_query(llm, history, request.query) if history else request.query
            )
        except (OpenAIAPIError, GenaiAPIError) as exc:
            log.exception("Condensation failed for query=%r", request.query)
            raise HTTPException(
                status_code=502, detail=f"LLM provider request failed: {exc}"
            ) from exc

        routed_mode: str | None = None
        routing_reasoning: str | None = None
        effective_mode = request.mode
        if effective_mode is None:
            try:
                decision = await QueryRouter(llm).route(effective_query)
            except RouterError as exc:
                # Fail loud per project principle #4 — a broken router must
                # surface as an error, not silently pick a mode.
                raise HTTPException(status_code=502, detail=f"Routing failed: {exc}") from exc
            routed_mode = decision.mode
            routing_reasoning = decision.reasoning
            effective_mode = decision.mode

        try:
            chunks, retrieval_ms, rerank_ms, sub_questions = await _retrieve(
                llm, effective_mode, effective_query, request.k
            )
            # All modes share the grounding layer: cited generation + verification.
            generation = await generate_grounded(
                llm,
                effective_query,
                {c.chunk_id: c.text for c in chunks},
                history_text=format_history(history) if history else "",
            )
        except (OpenAIAPIError, GenaiAPIError) as exc:
            # Fail loud (logged with full traceback), but the client gets a
            # clean error response instead of a raw 500 + stack trace —
            # consistent with the router's error handling above.
            log.exception("LLM provider call failed for query=%r", request.query)
            raise HTTPException(
                status_code=502, detail=f"LLM provider request failed: {exc}"
            ) from exc
        response = _build_response(
            answer=generation.answer,
            report=generation.report,
            mode=effective_mode,
            routed_mode=routed_mode,
            routing_reasoning=routing_reasoning,
            sub_questions=sub_questions,
            chunks=chunks,
            retrieval_ms=retrieval_ms,
            rerank_ms=rerank_ms,
            generation_ms=generation.generation_ms,
        )
        if use_cache:
            cache.put(cache_key, response)
        return response

    def _sse(event: str, data: dict | str) -> str:
        payload = data if isinstance(data, str) else json.dumps(data)
        return f"event: {event}\ndata: {payload}\n\n"

    @app.post("/query/stream")
    async def query_stream(request: QueryRequest) -> StreamingResponse:
        """Server-sent events: pipeline stages, live tokens, then the final
        verified payload.

        Grounding still gates the result — tokens stream as provisional text
        and the `final` event carries the verified claims; the client swaps
        the raw stream for the cited view when it arrives. Nothing is
        presented as verified before verification ran (CLAUDE.md rule #1).
        """
        cache: ResponseCache | None = app.state.response_cache
        use_cache = cache is not None and not request.history
        cache_key = (request.query, request.mode, request.k)
        llm = _build_llm_or_503()

        async def events():
            if use_cache and (hit := cache.get(cache_key)) is not None:
                log.info("Response cache hit (stream) for query=%r", request.query)
                yield _sse("final", hit.model_copy(update={"cached": True}).model_dump_json())
                return
            try:
                history = [ChatTurn(t.role, t.content) for t in request.history]
                effective_query = request.query
                if history:
                    yield _sse("stage", {"stage": "condensing"})
                    effective_query = await condense_query(llm, history, request.query)
                    if effective_query != request.query:
                        yield _sse("condensed", {"query": effective_query})

                routed_mode: str | None = None
                routing_reasoning: str | None = None
                effective_mode = request.mode
                if effective_mode is None:
                    yield _sse("stage", {"stage": "routing"})
                    decision = await QueryRouter(llm).route(effective_query)
                    routed_mode = decision.mode
                    routing_reasoning = decision.reasoning
                    effective_mode = decision.mode
                    yield _sse("routed", {"mode": routed_mode, "reasoning": routing_reasoning})

                yield _sse("stage", {"stage": "retrieving", "mode": effective_mode})
                chunks, retrieval_ms, rerank_ms, sub_questions = await _retrieve(
                    llm, effective_mode, effective_query, request.k
                )
                yield _sse(
                    "retrieved",
                    {
                        "n_chunks": len(chunks),
                        "retrieval_ms": retrieval_ms,
                        "rerank_ms": rerank_ms,
                        "sub_questions": sub_questions,
                    },
                )

                yield _sse("stage", {"stage": "generating"})
                chunks_by_id = {c.chunk_id: c.text for c in chunks}
                prompt = grounded_prompt(
                    effective_query,
                    chunks_by_id,
                    history_text=format_history(history) if history else "",
                )
                t0 = time.perf_counter()
                parts: list[str] = []
                async for delta in stream_generate(llm, prompt):
                    parts.append(delta)
                    yield _sse("token", {"text": delta})
                generation_ms = (time.perf_counter() - t0) * 1000
                answer = "".join(parts)

                yield _sse("stage", {"stage": "verifying"})
                report = verify_and_log(answer, chunks_by_id)
                response = _build_response(
                    answer=answer,
                    report=report,
                    mode=effective_mode,
                    routed_mode=routed_mode,
                    routing_reasoning=routing_reasoning,
                    sub_questions=sub_questions,
                    chunks=chunks,
                    retrieval_ms=retrieval_ms,
                    rerank_ms=rerank_ms,
                    generation_ms=generation_ms,
                )
                if use_cache:
                    cache.put(cache_key, response)
                yield _sse("final", response.model_dump_json())
            except RouterError as exc:
                log.exception("Routing failed (stream) for query=%r", request.query)
                yield _sse("error", {"detail": f"Routing failed: {exc}"})
            except (OpenAIAPIError, GenaiAPIError) as exc:
                log.exception("LLM provider call failed (stream) for query=%r", request.query)
                yield _sse("error", {"detail": f"LLM provider request failed: {exc}"})

        return StreamingResponse(
            events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
