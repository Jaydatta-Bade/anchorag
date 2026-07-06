"""Ingestion pipeline tests: the per-paper chunk-count safety cap.

Regression coverage for a real incident: a malformed arXiv record produced
thousands of chunks and made a single embed_texts() call run for tens of
minutes with zero visible DB progress, effectively hanging ingestion.
"""

import asyncio
import uuid
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from anchorag.config import Settings
from anchorag.ingestion import db
from anchorag.ingestion.pipeline import MAX_CHUNKS_PER_PAPER, ingest

SCHEMA = pa.schema(
    [
        ("source_idx", pa.int64()),
        ("article", pa.string()),
        ("abstract", pa.string()),
        ("section_names", pa.string()),
    ]
)


class FakeEmbedder:
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 1024 for _ in texts]


def _write_shard(tmp_path: Path, records: list[dict]) -> Path:
    table = pa.Table.from_pylist(records, schema=SCHEMA)
    out_dir = tmp_path / "shard"
    out_dir.mkdir()
    pq.write_table(table, out_dir / "papers-0000.parquet")
    return out_dir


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


def test_oversized_paper_is_skipped_and_normal_paper_still_ingests(
    tmp_path: Path, database_url: str
) -> None:
    normal_source_idx = uuid.uuid4().int % 10**12
    huge_source_idx = normal_source_idx + 1

    normal_article = "A short paper about retrieval augmented generation."
    # Enough words to blow past MAX_CHUNKS_PER_PAPER at the default ~350
    # words/chunk target — this is the malformed-record shape that hung
    # ingestion in practice.
    huge_article = " ".join(f"word{i}" for i in range((MAX_CHUNKS_PER_PAPER + 50) * 350))

    shard_dir = _write_shard(
        tmp_path,
        [
            {
                "source_idx": normal_source_idx,
                "article": normal_article,
                "abstract": "",
                "section_names": "",
            },
            {
                "source_idx": huge_source_idx,
                "article": huge_article,
                "abstract": "",
                "section_names": "",
            },
        ],
    )

    async def scenario() -> None:
        papers_done, _chunks_done = await ingest(shard_dir, FakeEmbedder(), database_url)
        assert papers_done == 1  # only the normal paper counted

        conn = await db.connect(database_url)
        try:
            assert await db.paper_exists(conn, normal_source_idx)
            assert not await db.paper_exists(conn, huge_source_idx)
        finally:
            normal_paper_id = await conn.fetchval(
                "SELECT id FROM papers WHERE source_idx=$1", normal_source_idx
            )
            if normal_paper_id is not None:
                await conn.execute("DELETE FROM papers WHERE id=$1", normal_paper_id)
            await conn.close()

    asyncio.run(scenario())
