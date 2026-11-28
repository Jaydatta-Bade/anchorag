"""Markdown ingestion into a named collection (e.g. company policy documents).

    uv run python -m anchorag.ingestion.markdown --collection vendorgate-policies a.md b.md

Chunking (ADR-style note): policy-style documents are organised by headings,
and a citation is only useful if it names the section it came from. So a
document is first split at its headings and each section is chunked on its
own with the arXiv chunker's parameters — no chunk ever spans two sections.
Every chunk starts with its heading line, which keeps continuation chunks of
a long section self-describing for both the embedder and a human reader, and
`section` records that heading for the caller to cite.

Re-running is idempotent: a document is keyed by its absolute file URI within
the collection, and its old chunks are replaced in one transaction.
"""

import argparse
import asyncio
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from anchorag.config import get_settings
from anchorag.ingestion import db
from anchorag.ingestion.chunker import DEFAULT_PARAMS, ChunkParams, chunk_article
from anchorag.ingestion.embedder import EMBEDDING_DIM, Embedder, SentenceEmbedder

log = logging.getLogger(__name__)

# Lower-case slugs only: collection names travel through MCP tool arguments
# and env-var allowlists, where case or whitespace mismatches fail confusingly.
COLLECTION_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Section:
    heading_line: str | None  # as written, e.g. "## 3. Spend approval"
    heading: str | None  # text only, e.g. "3. Spend approval"
    body: str


@dataclass(frozen=True)
class MarkdownChunk:
    index: int
    text: str
    word_count: int
    section: str | None


def split_sections(markdown: str) -> list[Section]:
    """Split at ATX headings (outside code fences); drop sections with no body."""
    sections: list[Section] = []
    heading_line: str | None = None
    heading: str | None = None
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        text = "\n".join(body).strip()
        if text:
            sections.append(Section(heading_line, heading, text))

    for line in markdown.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match:
            flush()
            heading_line, heading, body = line.strip(), match.group(2), []
        else:
            body.append(line)
    flush()
    return sections


def document_title(markdown: str, fallback: str) -> str:
    """The first level-1 heading, else `fallback` (typically the file stem)."""
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING.match(line)
        if match and len(match.group(1)) == 1:
            return match.group(2)
    return fallback


def chunk_markdown(markdown: str, params: ChunkParams = DEFAULT_PARAMS) -> list[MarkdownChunk]:
    """Chunk each section separately, prefixing every chunk with its heading line."""
    chunks: list[MarkdownChunk] = []
    for section in split_sections(markdown):
        for piece in chunk_article(section.body, params):
            text = f"{section.heading_line}\n\n{piece.text}" if section.heading_line else piece.text
            chunks.append(MarkdownChunk(len(chunks), text, len(text.split()), section.heading))
    return chunks


def validate_collection(collection: str) -> str:
    if not COLLECTION_PATTERN.match(collection):
        raise ValueError(f"Invalid collection name {collection!r}: use a lower-case slug")
    if collection == db.ARXIV_COLLECTION:
        # The arXiv collection backs the golden-set benchmarks; mixing other
        # documents into it would silently change every published number.
        raise ValueError("Markdown documents cannot be ingested into the 'arxiv' collection")
    return collection


async def ingest_markdown(
    paths: list[Path],
    collection: str,
    embedder: Embedder,
    database_url: str,
    params: ChunkParams = DEFAULT_PARAMS,
    embedding_dim: int = EMBEDDING_DIM,
) -> dict[str, int]:
    """Ingest (or re-ingest) markdown files. Returns chunk counts keyed by source URI."""
    validate_collection(collection)
    # Read and chunk everything before touching the database, so a missing or
    # empty file fails the run before any document is written.
    documents: list[tuple[str, str, list[MarkdownChunk]]] = []
    for path in paths:
        markdown = path.read_text(encoding="utf-8")
        chunks = chunk_markdown(markdown, params)
        if not chunks:
            raise ValueError(f"{path} produced no chunks — is it empty?")
        documents.append((path.resolve().as_uri(), document_title(markdown, path.stem), chunks))

    ingested: dict[str, int] = {}
    conn = await db.connect(database_url)
    try:
        await db.init_schema(conn, embedding_dim)
        for source_uri, title, chunks in documents:
            # to_thread: encoding is compute-bound; keep it off the event loop.
            embeddings = await asyncio.to_thread(embedder.embed_texts, [c.text for c in chunks])
            records = [
                (c.index, c.text, c.word_count, c.section, e)
                for c, e in zip(chunks, embeddings, strict=True)
            ]
            await db.upsert_document(conn, collection, source_uri, title, records)
            ingested[source_uri] = len(chunks)
            log.info("Ingested %s into %s: %d chunks", source_uri, collection, len(chunks))
    finally:
        await conn.close()
    return ingested


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest markdown files into a collection.")
    parser.add_argument("--collection", required=True, help="target collection, e.g. policies")
    parser.add_argument("files", nargs="+", type=Path, help="markdown files to ingest")
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    try:
        validate_collection(args.collection)
    except ValueError as exc:
        parser.error(str(exc))
    embedder = SentenceEmbedder(settings.embedding_model, settings.embedding_dim)
    asyncio.run(
        ingest_markdown(
            args.files,
            args.collection,
            embedder,
            settings.database_url,
            embedding_dim=settings.embedding_dim,
        )
    )


if __name__ == "__main__":
    main()
