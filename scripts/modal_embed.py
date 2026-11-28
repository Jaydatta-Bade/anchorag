"""Stage 2 bulk embedding on Modal (Phase 8).

Architecture (ADR-style note): chunking stays local (pure CPU string work —
shipping it to a GPU box buys nothing), only the embedding step runs on
Modal. An A10G is deliberately chosen over A100/H100: bge-m3 throughput at
this model size isn't compute-bound enough to justify the higher rate, and
the free credit tier covers an A10G run comfortably. The driver streams
chunk batches up via `.map()`, gets vectors back, and bulk-writes into the
local pgvector — so the DB never has to be reachable from Modal's side.

Weights are baked into the image at build time (no HF download at container
start), and the model runs fp16 — 2x throughput on Ampere for a ~1e-3
cosine deviation, well below retrieval-ranking noise.

Usage (from repo root, Modal CLI already authenticated):
    uv run modal run scripts/modal_embed.py --limit 100        # smoke test
    uv run modal run scripts/modal_embed.py                    # full stage 2
"""

import logging
import time
from pathlib import Path

import modal

log = logging.getLogger("modal_embed")

MODEL_NAME = "BAAI/bge-m3"
# Must mirror SentenceEmbedder with the default model: same model, seq cap and normalization —
# never mix embedding behavior within one index (CLAUDE.md).
MAX_SEQ_LENGTH = 1024
GPU_BATCH_SIZE = 128  # per-forward-pass batch on the A10G (24GB)
MAP_BATCH_SIZE = 2048  # chunks per .map() task — amortizes RPC overhead
MAX_CONTAINERS = 4

app = modal.App("anchorag-embed")


def _download_model() -> None:
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(MODEL_NAME)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("sentence-transformers>=3.0", "torch")
    .run_function(_download_model)
)


@app.cls(image=image, gpu="A10G", max_containers=MAX_CONTAINERS, timeout=600)
class RemoteEmbedder:
    @modal.enter()
    def load(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            MODEL_NAME, device="cuda", model_kwargs={"torch_dtype": torch.float16}
        )
        self.model.max_seq_length = MAX_SEQ_LENGTH

    @modal.method()
    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            texts,
            batch_size=GPU_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]


@app.local_entrypoint()
def main(
    input_dir: str = "data/stage2",
    limit: int = 0,
    max_papers_in_flight: int = 200,
    database_url: str = "",
) -> None:
    """Chunk locally, embed on Modal, write to local pgvector.

    Resumable: papers already in the DB are skipped, so a crashed or
    interrupted run just picks up where it left off. Stage 2 loads into its
    own database (pass --database-url) so the Stage 1 corpus — used by the
    committed benchmarks and the Phase 10 demo — stays untouched.
    """
    # Imports live inside the entrypoint: this module is also imported in
    # the Modal container (which has neither anchorag nor pyarrow), where
    # only RemoteEmbedder matters.
    import asyncio

    import pyarrow.parquet as pq_

    from anchorag.config import get_settings
    from anchorag.ingestion import db
    from anchorag.ingestion.chunker import chunk_article
    from anchorag.ingestion.pipeline import MAX_CHUNKS_PER_PAPER

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    shards = sorted(Path(input_dir).glob("papers-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards in {input_dir}")

    embedder = RemoteEmbedder()
    database_url = database_url or get_settings().database_url

    async def run() -> None:
        conn = await db.connect(database_url)
        papers_done = chunks_done = 0
        started = time.perf_counter()
        gpu_seconds = 0.0

        async def flush(pending: list[tuple[int, str, str, list]]) -> None:
            """Embed the pending papers' chunks in one .map() pass, then insert."""
            nonlocal papers_done, chunks_done, gpu_seconds
            if not pending:
                return
            texts = [c.text for _, _, _, chunks in pending for c in chunks]
            batches = [texts[i : i + MAP_BATCH_SIZE] for i in range(0, len(texts), MAP_BATCH_SIZE)]
            t0 = time.perf_counter()
            vectors: list[list[float]] = []
            async for result in embedder.embed.map.aio(batches, order_outputs=True):
                vectors.extend(result)
            gpu_seconds += time.perf_counter() - t0
            assert len(vectors) == len(texts)

            cursor = 0
            for source_idx, abstract, section_names, chunks in pending:
                paper_id = await db.insert_paper(conn, source_idx, abstract, section_names)
                paper_vectors = vectors[cursor : cursor + len(chunks)]
                cursor += len(chunks)
                await db.insert_chunks(
                    conn,
                    paper_id,
                    [
                        (c.index, c.text, c.word_count, v)
                        for c, v in zip(chunks, paper_vectors, strict=True)
                    ],
                )
                papers_done += 1
                chunks_done += len(chunks)
            elapsed = time.perf_counter() - started
            log.info(
                "%d papers / %d chunks (%.0f papers/min, embed-wall %.0fs)",
                papers_done,
                chunks_done,
                papers_done / elapsed * 60,
                gpu_seconds,
            )

        try:
            await db.init_schema(conn)
            pending: list[tuple[int, str, str, list]] = []
            for shard in shards:
                for record in pq_.read_table(shard).to_pylist():
                    if limit and papers_done + len(pending) >= limit:
                        break
                    source_idx = record["source_idx"]
                    if await db.paper_exists(conn, source_idx):
                        continue
                    chunks = chunk_article(record["article"])
                    if not chunks or len(chunks) > MAX_CHUNKS_PER_PAPER:
                        if chunks:
                            log.warning(
                                "Skipping source_idx=%d: %d chunks (> %d cap)",
                                source_idx,
                                len(chunks),
                                MAX_CHUNKS_PER_PAPER,
                            )
                        continue
                    pending.append(
                        (source_idx, record["abstract"], record["section_names"], chunks)
                    )
                    if len(pending) >= max_papers_in_flight:
                        await flush(pending)
                        pending = []
                if limit and papers_done + len(pending) >= limit:
                    break
            await flush(pending)
        finally:
            await conn.close()

        wall = time.perf_counter() - started
        log.info(
            "DONE: %d papers, %d chunks, wall=%.0fs, embed-wall=%.0fs (~$%.2f at A10G on-demand)",
            papers_done,
            chunks_done,
            wall,
            gpu_seconds,
            gpu_seconds / 3600 * 1.10 * MAX_CONTAINERS,
        )

    asyncio.run(run())
