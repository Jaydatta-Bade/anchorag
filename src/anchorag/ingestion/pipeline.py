"""End-to-end ingestion: local Parquet corpus → chunks → embeddings → pgvector.

Run inside the project venv:
    uv run python -m anchorag.ingestion.pipeline --stage 1 --limit 50
"""

import argparse
import asyncio
import logging
import time
from pathlib import Path

import pyarrow.parquet as pq

from anchorag.config import get_settings
from anchorag.ingestion import db
from anchorag.ingestion.chunker import DEFAULT_PARAMS, ChunkParams, chunk_article
from anchorag.ingestion.embedder import EMBEDDING_DIM, Embedder, SentenceEmbedder

log = logging.getLogger(__name__)

# Safety cap: a small number of arXiv records have pathologically large
# "article" fields (malformed extraction — e.g. an appendix or reference
# dump absorbed into the body), which chunk into thousands of pieces and
# can make a single embed_texts() call run for tens of minutes with no
# incremental progress visible in the DB. Skipping these outliers (logged,
# not silent) keeps ingestion tractable; a genuine paper's chunk count is
# nowhere near this per the ~23 chunks/paper average measured in Phase 1.
MAX_CHUNKS_PER_PAPER = 300


async def ingest(
    input_dir: Path,
    embedder: Embedder,
    database_url: str,
    limit: int | None = None,
    params: ChunkParams = DEFAULT_PARAMS,
    embedding_dim: int = EMBEDDING_DIM,
) -> tuple[int, int]:
    """Ingest papers from Parquet shards. Returns (papers_ingested, chunks_ingested)."""
    shards = sorted(input_dir.glob("papers-*.parquet"))
    if not shards:
        raise FileNotFoundError(
            f"No parquet shards in {input_dir} — run `uv run scripts/fetch_corpus.py` first"
        )

    conn = await db.connect(database_url)
    papers_done = chunks_done = 0
    started = time.perf_counter()
    try:
        await db.init_schema(conn, embedding_dim)
        for shard in shards:
            table = pq.read_table(shard)
            for record in table.to_pylist():
                if limit is not None and papers_done >= limit:
                    break
                source_idx = record["source_idx"]
                if await db.paper_exists(conn, source_idx):
                    log.debug("Skipping already-ingested paper source_idx=%d", source_idx)
                    continue

                chunks = chunk_article(record["article"], params)
                if not chunks:
                    # Fail loud: fetch_corpus filters empty articles, so an
                    # unchunkable article here means a chunker regression.
                    log.error("Paper source_idx=%d produced zero chunks — skipping", source_idx)
                    continue
                if len(chunks) > MAX_CHUNKS_PER_PAPER:
                    log.warning(
                        "Paper source_idx=%d produced %d chunks (> %d cap) — likely a "
                        "malformed record, skipping",
                        source_idx,
                        len(chunks),
                        MAX_CHUNKS_PER_PAPER,
                    )
                    continue

                embeddings = embedder.embed_texts([c.text for c in chunks])
                paper_id = await db.insert_paper(
                    conn, source_idx, record["abstract"], record["section_names"]
                )
                paired = zip(chunks, embeddings, strict=True)
                await db.insert_chunks(
                    conn, paper_id, [(c.index, c.text, c.word_count, e) for c, e in paired]
                )
                papers_done += 1
                chunks_done += len(chunks)
                if papers_done % 25 == 0:
                    elapsed = time.perf_counter() - started
                    log.info(
                        "Ingested %d papers / %d chunks (%.1f papers/min)",
                        papers_done,
                        chunks_done,
                        papers_done / elapsed * 60,
                    )
            if limit is not None and papers_done >= limit:
                break
    finally:
        await conn.close()

    log.info(
        "Ingestion complete: %d papers, %d chunks in %.1fs",
        papers_done,
        chunks_done,
        time.perf_counter() - started,
    )
    return papers_done, chunks_done


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--input", type=Path, default=None, help="override input dir")
    parser.add_argument("--limit", type=int, default=None, help="max papers to ingest")
    parser.add_argument("--batch-size", type=int, default=32, help="embedding batch size")
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    input_dir = args.input or Path(f"data/stage{args.stage}")
    embedder = SentenceEmbedder(
        settings.embedding_model, settings.embedding_dim, batch_size=args.batch_size
    )
    asyncio.run(
        ingest(
            input_dir,
            embedder,
            settings.database_url,
            limit=args.limit,
            embedding_dim=settings.embedding_dim,
        )
    )


if __name__ == "__main__":
    main()
