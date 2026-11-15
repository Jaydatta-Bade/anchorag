"""Naive RAG mode: single-pass dense retrieval → LLM → answer.

This is the baseline every other mode is measured against (Phase 2 —
deliberately no citations yet; the grounding layer arrives in Phase 4).
"""

import asyncio
import logging
import time
from dataclasses import dataclass

import asyncpg

from anchorag.ingestion.embedder import Embedder
from anchorag.llm.client import LLM

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: int
    paper_id: int
    chunk_index: int
    text: str
    score: float  # cosine similarity in [−1, 1]
    section: str | None = None  # nearest heading; markdown collections only

    @classmethod
    def from_row(cls, row: asyncpg.Record) -> "RetrievedChunk":
        return cls(
            row["id"],
            row["paper_id"],
            row["chunk_index"],
            row["text"],
            row["score"],
            row["section"],
        )


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    chunks: list[RetrievedChunk]
    mode: str
    retrieval_ms: float
    generation_ms: float


PROMPT_TEMPLATE = """\
Answer the question using ONLY the context below. If the context does not
contain the answer, say you don't know — do not invent facts.

Context:
{context}

Question: {question}

Answer:"""


async def retrieve_dense(
    conn: asyncpg.Connection,
    query_embedding: list[float],
    k: int = 5,
    collection: str | None = None,
) -> list[RetrievedChunk]:
    """Dense top-k by cosine similarity, optionally within one collection.

    `collection=None` searches every chunk, exactly as before collections
    existed. With a collection, HNSW iterative scans (pgvector 0.8) keep
    walking the graph until k rows pass the filter — without them a plain
    HNSW scan returns its ef_search candidates first and filters afterwards,
    so a small collection inside a large index can come back nearly empty.
    `strict_order` keeps results exactly distance-ordered.
    """
    if collection is None:
        rows = await conn.fetch(
            """
            SELECT id, paper_id, chunk_index, text, section, 1 - (embedding <=> $1) AS score
            FROM chunks
            ORDER BY embedding <=> $1
            LIMIT $2
            """,
            query_embedding,
            k,
        )
    else:
        async with conn.transaction():
            await conn.execute("SET LOCAL hnsw.iterative_scan = strict_order")
            rows = await conn.fetch(
                """
                SELECT id, paper_id, chunk_index, text, section,
                       1 - (embedding <=> $1) AS score
                FROM chunks
                WHERE collection = $3
                ORDER BY embedding <=> $1
                LIMIT $2
                """,
                query_embedding,
                k,
                collection,
            )
    chunks = [RetrievedChunk.from_row(r) for r in rows]
    if not chunks:
        # Fail loud, not silent: empty retrieval is always worth seeing.
        log.warning("Dense retrieval returned zero chunks (collection=%s)", collection)
    return chunks


class NaiveRag:
    def __init__(self, embedder: Embedder, llm: LLM) -> None:
        self._embedder = embedder
        self._llm = llm

    async def retrieve(
        self,
        conn: asyncpg.Connection,
        question: str,
        k: int = 5,
        collection: str | None = None,
    ) -> tuple[list[RetrievedChunk], float]:
        """Dense top-k, optionally within one collection. Returns (chunks, retrieval_ms)."""
        t0 = time.perf_counter()
        # to_thread: encoding is compute-bound (MPS/CPU) — run it off the
        # event loop so one query's embedding doesn't stall every other
        # request the server is handling.
        query_embedding = (await asyncio.to_thread(self._embedder.embed_texts, [question]))[0]
        chunks = await retrieve_dense(conn, query_embedding, k, collection)
        return chunks, (time.perf_counter() - t0) * 1000

    async def answer(self, conn: asyncpg.Connection, question: str, k: int = 5) -> AnswerResult:
        chunks, retrieval_ms = await self.retrieve(conn, question, k)

        context = "\n\n---\n\n".join(c.text for c in chunks)
        t1 = time.perf_counter()
        answer = await self._llm.generate(
            PROMPT_TEMPLATE.format(context=context, question=question)
        )
        generation_ms = (time.perf_counter() - t1) * 1000

        log.info(
            "naive mode: %d chunks, retrieval=%.0fms generation=%.0fms",
            len(chunks),
            retrieval_ms,
            generation_ms,
        )
        return AnswerResult(answer, chunks, "naive", retrieval_ms, generation_ms)
