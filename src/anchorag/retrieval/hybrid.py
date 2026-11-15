"""Hybrid+Rerank mode: dense + sparse retrieval fused with RRF, then
cross-encoder reranking. The production default for most queries.

Pipeline: bge-m3 dense top-N ∪ Postgres FTS top-N → Reciprocal Rank Fusion
→ cross-encoder scores the fused candidates → top-k to the LLM.
"""

import asyncio
import logging
import time
from dataclasses import dataclass, replace

import asyncpg

from anchorag.ingestion.embedder import Embedder
from anchorag.llm.client import LLM
from anchorag.retrieval.naive import PROMPT_TEMPLATE, RetrievedChunk, retrieve_dense
from anchorag.retrieval.reranker import Reranker

log = logging.getLogger(__name__)

# RRF constant — 60 is the value from the original Cormack et al. paper and
# remains the standard default; results are insensitive to it in practice.
RRF_K = 60


@dataclass(frozen=True)
class HybridAnswer:
    answer: str
    chunks: list[RetrievedChunk]
    mode: str
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float


async def retrieve_sparse(
    conn: asyncpg.Connection, query: str, k: int = 50, collection: str | None = None
) -> list[RetrievedChunk]:
    """Keyword retrieval over the GIN-indexed tsvector column.

    `collection=None` searches every chunk; otherwise only that collection.
    Two statements rather than `$3 IS NULL OR ...` so each gets its own plan.
    """
    if collection is None:
        rows = await conn.fetch(
            """
            SELECT id, paper_id, chunk_index, text, section,
                   ts_rank_cd(text_tsv, q) AS score
            FROM chunks, plainto_tsquery('english', $1) q
            WHERE text_tsv @@ q
            ORDER BY score DESC
            LIMIT $2
            """,
            query,
            k,
        )
    else:
        rows = await conn.fetch(
            """
            SELECT id, paper_id, chunk_index, text, section,
                   ts_rank_cd(text_tsv, q) AS score
            FROM chunks, plainto_tsquery('english', $1) q
            WHERE text_tsv @@ q AND collection = $3
            ORDER BY score DESC
            LIMIT $2
            """,
            query,
            k,
            collection,
        )
    return [RetrievedChunk.from_row(r) for r in rows]


def rrf_fuse(ranked_lists: list[list[RetrievedChunk]], rrf_k: int = RRF_K) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion: score(c) = Σ 1/(rrf_k + rank_i(c)).

    Returned chunks carry their RRF score (not the original per-list scores).
    """
    scores: dict[int, float] = {}
    by_id: dict[int, RetrievedChunk] = {}
    for ranked in ranked_lists:
        for rank, chunk in enumerate(ranked, start=1):
            scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            by_id.setdefault(chunk.chunk_id, chunk)
    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [replace(by_id[chunk_id], score=score) for chunk_id, score in fused]


class HybridRag:
    def __init__(
        self,
        embedder: Embedder,
        reranker: Reranker,
        llm: LLM,
        # 20, not 50: rerank cost is linear in the candidate pool and RRF's
        # top-20 already contains the eventual top-5 almost always — the
        # eval harness has always run at 20 with the best precision of the
        # three modes. 50 tripled latency for no measured quality gain.
        candidates: int = 20,
    ) -> None:
        self._embedder = embedder
        self._reranker = reranker
        self._llm = llm
        self._candidates = candidates

    async def retrieve(
        self,
        conn: asyncpg.Connection,
        question: str,
        k: int = 5,
        collection: str | None = None,
    ) -> tuple[list[RetrievedChunk], float, float]:
        """Fused + reranked top-k, optionally within one collection.

        Returns (chunks, retrieval_ms, rerank_ms).
        """
        t0 = time.perf_counter()
        # to_thread: keep compute-bound encode/rerank off the event loop —
        # see the note in naive.py's retrieve().
        query_embedding = (await asyncio.to_thread(self._embedder.embed_texts, [question]))[0]
        dense = await retrieve_dense(conn, query_embedding, self._candidates, collection)
        sparse = await retrieve_sparse(conn, question, self._candidates, collection)
        fused = rrf_fuse([dense, sparse])[: self._candidates]
        retrieval_ms = (time.perf_counter() - t0) * 1000

        if not fused:
            log.warning(
                "Hybrid retrieval returned zero candidates for query=%r collection=%s",
                question,
                collection,
            )
            return [], retrieval_ms, 0.0

        t1 = time.perf_counter()
        rerank_scores = await asyncio.to_thread(
            self._reranker.score, question, [c.text for c in fused]
        )
        reranked = sorted(
            (replace(c, score=s) for c, s in zip(fused, rerank_scores, strict=True)),
            key=lambda c: c.score,
            reverse=True,
        )[:k]
        rerank_ms = (time.perf_counter() - t1) * 1000
        return reranked, retrieval_ms, rerank_ms

    async def answer(self, conn: asyncpg.Connection, question: str, k: int = 5) -> HybridAnswer:
        chunks, retrieval_ms, rerank_ms = await self.retrieve(conn, question, k)
        context = "\n\n---\n\n".join(c.text for c in chunks)
        t0 = time.perf_counter()
        answer = await self._llm.generate(
            PROMPT_TEMPLATE.format(context=context, question=question)
        )
        generation_ms = (time.perf_counter() - t0) * 1000
        log.info(
            "hybrid mode: %d chunks, retrieval=%.0fms rerank=%.0fms generation=%.0fms",
            len(chunks),
            retrieval_ms,
            rerank_ms,
            generation_ms,
        )
        return HybridAnswer(answer, chunks, "hybrid", retrieval_ms, rerank_ms, generation_ms)
