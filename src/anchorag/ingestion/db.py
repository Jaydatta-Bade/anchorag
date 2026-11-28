"""pgvector persistence for papers and chunks.

Schema notes:
- `chunks.embedding vector(N)` uses the configured embedding dimension (1024
  for the default bge-m3). It is fixed when the table is created, so every
  entry point checks it against the configured model and refuses to run on a
  mismatch instead of failing on the first insert or search.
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

SCHEMA_SQL = """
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
    embedding   vector({embedding_dim}) NOT NULL,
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

-- Collections: one database serves the arXiv corpus and small side corpora
-- (e.g. company policies served over MCP). Every statement below is safe to
-- re-run on an existing database; the 'arxiv' default backfills existing rows
-- without a table rewrite (constant defaults are metadata-only since PG 11).
ALTER TABLE papers ADD COLUMN IF NOT EXISTS collection text NOT NULL DEFAULT 'arxiv';
-- Non-arXiv documents are keyed by source_uri instead of a dataset index.
ALTER TABLE papers ADD COLUMN IF NOT EXISTS source_uri text;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS title text;
ALTER TABLE papers ALTER COLUMN source_idx DROP NOT NULL;
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'papers_has_source') THEN
        ALTER TABLE papers ADD CONSTRAINT papers_has_source
            CHECK (source_idx IS NOT NULL OR source_uri IS NOT NULL);
    END IF;
END $$;
CREATE UNIQUE INDEX IF NOT EXISTS papers_collection_source_uri
    ON papers (collection, source_uri) WHERE source_uri IS NOT NULL;

-- Denormalised onto chunks so filtered retrieval needs no join. The btree
-- lets the planner scan a small collection exactly instead of walking the
-- HNSW graph; large collections use HNSW with iterative scans (naive.py).
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS collection text NOT NULL DEFAULT 'arxiv';
-- Nearest heading for structured (markdown) documents; NULL for arXiv text.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section text;
CREATE INDEX IF NOT EXISTS chunks_collection ON chunks (collection);
"""

ARXIV_COLLECTION = "arxiv"


async def connect(database_url: str) -> asyncpg.Connection:
    conn = await asyncpg.connect(database_url)
    await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    await register_vector(conn)
    return conn


async def create_pool(database_url: str) -> asyncpg.Pool:
    async def _init(conn: asyncpg.Connection) -> None:
        await register_vector(conn)

    return await asyncpg.create_pool(database_url, init=_init, min_size=1, max_size=10)


class EmbeddingDimMismatch(RuntimeError):
    """The index was built for a different embedding size than the configured model's."""


async def init_schema(conn: asyncpg.Connection, embedding_dim: int = EMBEDDING_DIM) -> None:
    """Create or upgrade the schema, then check the vector column's dimension."""
    await conn.execute(SCHEMA_SQL.replace("{embedding_dim}", str(int(embedding_dim))))
    await check_embedding_dim(conn, embedding_dim)


async def check_embedding_dim(db: asyncpg.Connection | asyncpg.Pool, expected: int) -> None:
    """Raise EmbeddingDimMismatch unless `chunks.embedding` has `expected` dimensions.

    Passes when the table does not exist yet: the first ingestion creates it
    with the configured dimension.
    """
    # For pgvector's vector(N), the column's type modifier is N.
    stored = await db.fetchval(
        """
        SELECT atttypmod FROM pg_attribute
        WHERE attrelid = to_regclass('chunks') AND attname = 'embedding'
        """
    )
    if stored is not None and stored != expected:
        raise EmbeddingDimMismatch(
            f"chunks.embedding holds {stored}-dim vectors but the configured embedding "
            f"model produces {expected}: use a database built with this model, or "
            "set EMBEDDING_MODEL and EMBEDDING_DIM back to the ones it was built with"
        )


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


async def upsert_document(
    conn: asyncpg.Connection,
    collection: str,
    source_uri: str,
    title: str,
    records: list[tuple[int, str, int, str | None, list[float]]],
) -> int:
    """Insert or replace a document and all its chunks; returns the paper id.

    `records` are (chunk_index, text, word_count, section, embedding). Old
    chunks are deleted and the new ones inserted in one transaction, so a
    re-ingest never leaves a document half old, half new — readers see either
    version, never a mix. Chunk ids change on replace; citations are only
    valid for the version they were retrieved from.
    """
    if not records:
        raise ValueError(f"upsert_document called with no records for {source_uri}")
    async with conn.transaction():
        paper_id = await conn.fetchval(
            """
            INSERT INTO papers (collection, source_uri, title)
            VALUES ($1, $2, $3)
            ON CONFLICT (collection, source_uri) WHERE source_uri IS NOT NULL
            DO UPDATE SET title = EXCLUDED.title
            RETURNING id
            """,
            collection,
            source_uri,
            title,
        )
        await conn.execute("DELETE FROM chunks WHERE paper_id = $1", paper_id)
        await conn.executemany(
            """
            INSERT INTO chunks
                (paper_id, collection, chunk_index, text, word_count, section, embedding)
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            """,
            [
                (paper_id, collection, idx, text, wc, section, emb)
                for idx, text, wc, section, emb in records
            ],
        )
    return paper_id


async def document_titles(conn: asyncpg.Connection, paper_ids: list[int]) -> dict[int, str]:
    """Display name per document: its title, else its source URI or arXiv index."""
    rows = await conn.fetch(
        """
        SELECT id, coalesce(title, source_uri, 'arXiv source_idx ' || source_idx) AS name
        FROM papers WHERE id = ANY($1)
        """,
        paper_ids,
    )
    return {r["id"]: r["name"] for r in rows}


async def counts(conn: asyncpg.Connection, collection: str | None = None) -> tuple[int, int]:
    """(papers, chunks) in one collection, or across all when None."""
    if collection is None:
        papers = await conn.fetchval("SELECT count(*) FROM papers")
        chunks = await conn.fetchval("SELECT count(*) FROM chunks")
    else:
        papers = await conn.fetchval("SELECT count(*) FROM papers WHERE collection=$1", collection)
        chunks = await conn.fetchval("SELECT count(*) FROM chunks WHERE collection=$1", collection)
    return papers, chunks
