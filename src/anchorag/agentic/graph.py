"""Agentic multi-hop pipeline: planner → iterative retrieval → context fusion
→ synthesis, built with LangGraph. Uses the same grounding layer as the
other two modes (CLAUDE.md: "using the same grounding layer from Phase 4").

The graph has a conditional exit after fusion so `AgenticRag.retrieve()` can
reuse it without paying for a synthesis call — mirroring how naive/hybrid
expose a bare `.retrieve()` that the API layer follows with one shared
`generate_grounded()` call, instead of generating twice.
"""

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from anchorag.agentic.fusion import dedupe_chunks, mmr_select
from anchorag.agentic.planner import plan_subquestions
from anchorag.grounding.service import generate_grounded
from anchorag.grounding.verifier import GroundingReport
from anchorag.ingestion import db
from anchorag.ingestion.embedder import Embedder
from anchorag.llm.client import LLM
from anchorag.retrieval.hybrid import HybridRag
from anchorag.retrieval.naive import RetrievedChunk
from anchorag.retrieval.reranker import Reranker

log = logging.getLogger(__name__)

# Candidates fetched per sub-question before fusion narrows to the final k.
# Smaller than naive/hybrid's top-level k since fusion draws from several
# of these lists at once.
DEFAULT_SUB_K = 8


class AgenticState(TypedDict, total=False):
    query: str
    conn: Any
    k: int
    skip_synthesis: bool
    sub_questions: list[str]
    retrieved_by_subq: list[list[RetrievedChunk]]
    fused_chunks: list[RetrievedChunk]
    selected_chunks: list[RetrievedChunk]
    answer: str
    report: GroundingReport
    timings: dict[str, float]


@dataclass(frozen=True)
class AgenticAnswer:
    answer: str
    chunks: list[RetrievedChunk]
    mode: str
    sub_questions: list[str]
    report: GroundingReport
    timings: dict[str, float]


class AgenticRag:
    def __init__(
        self,
        embedder: Embedder,
        reranker: Reranker,
        llm: LLM,
        sub_k: int = DEFAULT_SUB_K,
        candidates_per_subq: int = 30,
        collection: str | None = None,
    ) -> None:
        self._embedder = embedder
        self._reranker = reranker
        self._llm = llm
        self._sub_k = sub_k
        self._candidates_per_subq = candidates_per_subq
        self._collection = collection
        self._graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(AgenticState)
        graph.add_node("plan", self._plan_node)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("fuse", self._fuse_node)
        graph.add_node("synthesize", self._synthesize_node)
        graph.set_entry_point("plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "fuse")
        graph.add_conditional_edges(
            "fuse",
            lambda state: "skip" if state.get("skip_synthesis") else "synthesize",
            {"skip": END, "synthesize": "synthesize"},
        )
        graph.add_edge("synthesize", END)
        return graph.compile()

    async def _plan_node(self, state: AgenticState) -> dict:
        t0 = time.perf_counter()
        plan = await plan_subquestions(self._llm, state["query"])
        elapsed = (time.perf_counter() - t0) * 1000
        return {
            "sub_questions": plan.sub_questions,
            "timings": {**state["timings"], "planning_ms": elapsed},
        }

    async def _retrieve_node(self, state: AgenticState) -> dict:
        conn = state["conn"]
        hybrid = HybridRag(
            self._embedder, self._reranker, self._llm, candidates=self._candidates_per_subq
        )
        t0 = time.perf_counter()
        # Sequential, not gathered: a single asyncpg Connection can't run
        # concurrent queries (raises "another operation is in progress"),
        # and this also matches "iterative retrieval" more literally than
        # firing every sub-question's queries at once.
        retrieved_by_subq = []
        for sub_q in state["sub_questions"]:
            chunks, _retrieval_ms, _rerank_ms = await hybrid.retrieve(
                conn, sub_q, k=self._sub_k, collection=self._collection
            )
            retrieved_by_subq.append(chunks)
        elapsed = (time.perf_counter() - t0) * 1000
        if not any(retrieved_by_subq):
            log.warning(
                "Agentic retrieval: zero candidates across all %d sub-questions for query=%r",
                len(state["sub_questions"]),
                state["query"],
            )
        return {
            "retrieved_by_subq": retrieved_by_subq,
            "timings": {**state["timings"], "retrieval_ms": elapsed},
        }

    async def _fuse_node(self, state: AgenticState) -> dict:
        t0 = time.perf_counter()
        deduped = dedupe_chunks(state["retrieved_by_subq"])
        if not deduped:
            return {
                "fused_chunks": [],
                "selected_chunks": [],
                "timings": {**state["timings"], "fusion_ms": (time.perf_counter() - t0) * 1000},
            }

        embeddings = await db.get_chunk_embeddings(state["conn"], [c.chunk_id for c in deduped])
        # to_thread: compute-bound encode off the event loop (see naive.py).
        query_embedding = (await asyncio.to_thread(self._embedder.embed_texts, [state["query"]]))[0]
        selected = mmr_select(query_embedding, deduped, embeddings, k=state["k"])
        elapsed = (time.perf_counter() - t0) * 1000
        return {
            "fused_chunks": deduped,
            "selected_chunks": selected,
            "timings": {**state["timings"], "fusion_ms": elapsed},
        }

    async def _synthesize_node(self, state: AgenticState) -> dict:
        chunks_by_id = {c.chunk_id: c.text for c in state["selected_chunks"]}
        generation = await generate_grounded(self._llm, state["query"], chunks_by_id)
        return {
            "answer": generation.answer,
            "report": generation.report,
            "timings": {**state["timings"], "generation_ms": generation.generation_ms},
        }

    async def retrieve(
        self, conn, query: str, k: int = 5
    ) -> tuple[list[RetrievedChunk], list[str], dict[str, float]]:
        """Plan + iterative retrieve + fuse only. Returns (chunks, sub_questions, timings)."""
        result = await self._graph.ainvoke(
            {"query": query, "conn": conn, "k": k, "skip_synthesis": True, "timings": {}}
        )
        return result["selected_chunks"], result["sub_questions"], result["timings"]

    async def answer(self, conn, query: str, k: int = 5) -> AgenticAnswer:
        """Full pipeline including grounded synthesis."""
        result = await self._graph.ainvoke(
            {"query": query, "conn": conn, "k": k, "skip_synthesis": False, "timings": {}}
        )
        return AgenticAnswer(
            answer=result["answer"],
            chunks=result["selected_chunks"],
            mode="agentic",
            sub_questions=result["sub_questions"],
            report=result["report"],
            timings=result["timings"],
        )
