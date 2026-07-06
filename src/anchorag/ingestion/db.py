"""pgvector persistence for papers and chunks.

Schema notes:
- `chunks.embedding vector(1024)` matches bge-m3's dense dimension.
- HNSW index with cosine distance; vectors are normalized so cosine and
  inner product are equivalent — cosine ops chosen for readability.
- The HNSW index is created up front for Stage 1 (~50k chunks): build cost
  is negligible at this size and it keeps ingestion idempotent. Stage 2's
  bulk load (Phase 8) will drop and rebuild the index around the ~1M+ row
  insert instead, which is dramatically faster than incremental maintenance.
"""

import logging

import asyncpg
from pgvector.asyncpg import register_vector

from anchorag.ingestion.embedder import EMBEDDING_DIM

log = logging.getLogger(__name__)

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS papers (
    id          bigserial PRIMARY KEY,
    source_idx  bigint UNIQUE NOT NULL,
    abstract    text NOT NULL DEFAULT '',
    section_names text NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS chunks (
    id          bigserial PRIMARY KEY,
    paper_id    bigint NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    chunk_index int NOT NULL,
    text        text NOT NULL,
    word_count  int NOT NULL,
    embedding   vector({EMBEDDING_DIM}) NOT NULL,
    UNIQUE (paper_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Sparse/keyword search via Postgres FTS (ADR note: chosen over rank_bm25
-- because the GIN index lives beside the vectors — no per-process in-memory
-- corpus, and it scales to the Stage 2 ~1M chunk run. ts_rank_cd is not
-- textbook BM25 (different length normalization), which is acceptable for
-- generating fusion candidates; pg_search/ParadeDB would give true BM25 at
-- the cost of a non-standard Postgres image.)
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS text_tsv tsvector
    GENERATED ALWAYS AS (to_tsvector('english', text)) STORED;

CREATE INDEX IF NOT EXISTS chunks_text_tsv_gin ON chunks USING gin (text_tsv);
"""


async def connect(database_url: str) -> asyncpg.Connection:
    conn = await asyncpg.connect(database_url)
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    await register_vector(conn)
    return conn


async def create_pool(database_url: str) -> asyncpg.Pool:
    async def _init(conn: asyncpg.Connection) -> None:
        await register_vector(conn)

    return await asyncpg.create_pool(database_url, init=_init, min_size=1, max_size=10)


async def init_schema(conn: asyncpg.Connection) -> None:
    await conn.execute(SCHEMA_SQL)


async def insert_paper(
    conn: asyncpg.Connection, source_idx: int, abstract: str, section_names: str
) -> int:
    """Insert a paper (idempotent on source_idx) and return its id."""
    row = await conn.fetchrow(
        """
        INSERT INTO papers (source_idx, abstract, section_names)
        VALUES ($1, $2, $3)
        ON CONFLICT (source_idx) DO UPDATE SET abstract = EXCLUDED.abstract
        RETURNING id
        """,
        source_idx,
        abstract,
        section_names,
    )
    return row["id"]


async def paper_exists(conn: asyncpg.Connection, source_idx: int) -> bool:
    return await conn.fetchval(
        "SELECT EXISTS(SELECT 1 FROM papers WHERE source_idx=$1)", source_idx
    )


async def insert_chunks(
    conn: asyncpg.Connection,
    paper_id: int,
    records: list[tuple[int, str, int, list[float]]],
) -> None:
    """Batch-insert (chunk_index, text, word_count, embedding) rows for one paper."""
    if not records:
        # Fail loud: a paper that produced zero chunks is a pipeline bug.
        raise ValueError(f"insert_chunks called with no records for paper_id={paper_id}")
    await conn.executemany(
        """
        INSERT INTO chunks (paper_id, chunk_index, text, word_count, embedding)
        VALUES ($1, $2, $3, $4, $5)
        ON CONFLICT (paper_id, chunk_index) DO NOTHING
        """,
        [(paper_id, idx, text, wc, emb) for idx, text, wc, emb in records],
    )


async def get_chunk_embeddings(
    conn: asyncpg.Connection, chunk_ids: list[int]
) -> dict[int, list[float]]:
    """Fetch stored embeddings for a set of chunk IDs (for MMR diversity —
    reuses the vectors already computed at ingestion, no re-embedding)."""
    if not chunk_ids:
        return {}
    rows = await conn.fetch("SELECT id, embedding FROM chunks WHERE id = ANY($1)", chunk_ids)
    return {r["id"]: list(r["embedding"]) for r in rows}


async def counts(conn: asyncpg.Connection) -> tuple[int, int]:
    papers = await conn.fetchval("SELECT count(*) FROM papers")
    chunks = await conn.fetchval("SELECT count(*) FROM chunks")
    return papers, chunks
