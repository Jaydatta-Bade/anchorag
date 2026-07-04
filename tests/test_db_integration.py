"""Integration tests against the docker-compose Postgres.

Skipped automatically when the database is unreachable (e.g. in CI without
a service container) — locally, `docker compose up -d` makes them run.
"""

import asyncio
import math
import uuid

import pytest

from anchorag.config import Settings
from anchorag.ingestion import db
from anchorag.ingestion.embedder import EMBEDDING_DIM


def _unit_vector(seed: int) -> list[float]:
    raw = [math.sin(seed * (i + 1)) for i in range(EMBEDDING_DIM)]
    norm = math.sqrt(sum(x * x for x in raw))
    return [x / norm for x in raw]


@pytest.fixture(scope="module")
def database_url() -> str:
    url = Settings(_env_file=None).database_url

    async def probe() -> None:
        conn = await db.connect(url)
        await conn.close()

    try:
        asyncio.run(probe())
    except OSError:
        pytest.skip("Postgres not reachable — run `docker compose up -d`")
    return url


def test_schema_roundtrip_and_similarity_search(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        paper_id: int | None = None
        try:
            await db.init_schema(conn)
            # Unique source_idx per test run keeps the test idempotent.
            source_idx = uuid.uuid4().int % 10**12
            paper_id = await db.insert_paper(conn, source_idx, "an abstract", "intro,results")

            target, decoy = _unit_vector(3), _unit_vector(7)
            await db.insert_chunks(
                conn,
                paper_id,
                [(0, "the target chunk", 3, target), (1, "a decoy chunk", 3, decoy)],
            )

            row = await conn.fetchrow(
                """
                SELECT text, 1 - (embedding <=> $1) AS cosine_sim
                FROM chunks WHERE paper_id = $2
                ORDER BY embedding <=> $1 LIMIT 1
                """,
                target,
                paper_id,
            )
            assert row["text"] == "the target chunk"
            assert row["cosine_sim"] == pytest.approx(1.0, abs=1e-4)

            # idempotency: re-inserting the same chunk indexes is a no-op
            await db.insert_chunks(conn, paper_id, [(0, "changed", 1, decoy)])
            unchanged = await conn.fetchval(
                "SELECT text FROM chunks WHERE paper_id=$1 AND chunk_index=0", paper_id
            )
            assert unchanged == "the target chunk"
        finally:
            if paper_id is not None:
                await conn.execute("DELETE FROM papers WHERE id=$1", paper_id)
            await conn.close()

    asyncio.run(scenario())


def test_insert_chunks_rejects_empty_batch(database_url: str) -> None:
    async def scenario() -> None:
        conn = await db.connect(database_url)
        try:
            await db.init_schema(conn)
            with pytest.raises(ValueError, match="no records"):
                await db.insert_chunks(conn, paper_id=1, records=[])
        finally:
            await conn.close()

    asyncio.run(scenario())
