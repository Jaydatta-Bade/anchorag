# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = [
#     "datasets>=2.19,<4.0",
#     "pyarrow>=15",
# ]
# ///
"""Fetch the demo corpus and convert it to local Parquet.

Why this script is quarantined: `armanc/scientific_papers` is a script-based
Hugging Face dataset, and `datasets >= 4.0` removed loading-script support
entirely (no Parquet conversion exists on the Hub). This script runs in its
own uv-managed environment with `datasets < 4.0` pinned via the inline
metadata above, loads the dataset once with trust_remote_code, and writes
plain Parquet shards. The main project environment never sees the old pin —
everything downstream reads only the local Parquet.

Usage:
    uv run scripts/fetch_corpus.py --stage 1            # ~4k papers
    uv run scripts/fetch_corpus.py --stage 2            # ~200k papers
    uv run scripts/fetch_corpus.py --stage 1 --limit 50 # smoke test
"""

import argparse
import itertools
import logging
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fetch_corpus")

STAGE_LIMITS = {1: 4_000, 2: 200_000}
SHARD_SIZE = 1_000


def fetch(stage: int, limit: int | None, out_dir: Path) -> None:
    from datasets import load_dataset

    n_papers = limit if limit is not None else STAGE_LIMITS[stage]
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading armanc/scientific_papers (arxiv) in streaming mode, n=%d", n_papers)
    dataset = load_dataset(
        "armanc/scientific_papers",
        "arxiv",
        split="train",
        streaming=True,
        trust_remote_code=True,
    )

    schema = pa.schema(
        [
            ("source_idx", pa.int64()),
            ("article", pa.string()),
            ("abstract", pa.string()),
            ("section_names", pa.string()),
        ]
    )

    rows: list[dict] = []
    shard = 0
    written = 0
    for idx, record in enumerate(itertools.islice(iter(dataset), n_papers)):
        article = (record.get("article") or "").strip()
        if not article:
            # Fail loud, not silent: an empty article is a data problem worth seeing.
            log.warning("Skipping empty article at source index %d", idx)
            continue
        rows.append(
            {
                "source_idx": idx,
                "article": article,
                "abstract": (record.get("abstract") or "").strip(),
                "section_names": record.get("section_names") or "",
            }
        )
        if len(rows) >= SHARD_SIZE:
            _write_shard(rows, schema, out_dir, shard)
            written += len(rows)
            rows, shard = [], shard + 1
            log.info("Progress: %d papers written", written)

    if rows:
        _write_shard(rows, schema, out_dir, shard)
        written += len(rows)

    if written == 0:
        log.error("No papers written — dataset fetch produced nothing.")
        sys.exit(1)
    log.info("Done: %d papers in %d shard(s) at %s", written, shard + 1, out_dir)


def _write_shard(rows: list[dict], schema: pa.Schema, out_dir: Path, shard: int) -> None:
    table = pa.Table.from_pylist(rows, schema=schema)
    pq.write_table(table, out_dir / f"papers-{shard:04d}.parquet")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--limit", type=int, default=None, help="override paper count")
    parser.add_argument("--out", type=Path, default=None, help="override output dir")
    args = parser.parse_args()

    out_dir = args.out or Path(f"data/stage{args.stage}")
    fetch(args.stage, args.limit, out_dir)


if __name__ == "__main__":
    main()
