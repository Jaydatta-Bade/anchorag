"""Markdown ingestion: section-aware chunking (pure) and idempotent
re-ingestion against the docker Postgres."""

import asyncio
import uuid
from pathlib import Path

import pytest

from anchorag.ingestion import db
from anchorag.ingestion.chunker import ChunkParams
from anchorag.ingestion.markdown import (
    chunk_markdown,
    document_title,
    ingest_markdown,
    split_sections,
    validate_collection,
)

POLICY = """\
# Acme Procurement Policy

Policy ID: POL-1 · Owner: Procurement

## 1. Scope

This policy applies to all software.

## 2. Spend approval

2.1 Up to EUR 10,000 needs manager approval.

2.2 Above that, the department head approves too.
"""


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[1.0] + [0.0] * 1023 for _ in texts]


class TestChunkMarkdown:
    def test_each_section_becomes_its_own_chunk_with_heading(self) -> None:
        chunks = chunk_markdown(POLICY)
        assert [c.section for c in chunks] == [
            "Acme Procurement Policy",
            "1. Scope",
            "2. Spend approval",
        ]
        assert chunks[2].text.startswith("## 2. Spend approval\n\n2.1 Up to EUR 10,000")
        assert "2.2 Above that" in chunks[2].text
        assert [c.index for c in chunks] == [0, 1, 2]

    def test_chunks_never_span_sections(self) -> None:
        for chunk in chunk_markdown(POLICY):
            assert chunk.text.count("## ") <= 1

    def test_long_section_repeats_heading_on_every_chunk(self) -> None:
        paragraphs = "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(6))
        chunks = chunk_markdown(
            f"## 7. Long\n\n{paragraphs}",
            ChunkParams(target_words=80, overlap_words=10, min_chunk_words=5),
        )
        assert len(chunks) > 1
        assert all(c.text.startswith("## 7. Long\n\n") and c.section == "7. Long" for c in chunks)

    def test_text_before_any_heading_has_no_section(self) -> None:
        chunks = chunk_markdown("Preamble text.\n\n## A\n\nBody.")
        assert (chunks[0].section, chunks[0].text) == (None, "Preamble text.")

    def test_heading_only_sections_are_dropped(self) -> None:
        assert [s.heading for s in split_sections("# Title\n\n## Empty\n\n## Full\n\nx")] == [
            "Full"
        ]

    def test_hashes_inside_code_fences_are_not_headings(self) -> None:
        sections = split_sections("## Real\n\n```\n# not a heading\n```\n")
        assert len(sections) == 1 and "# not a heading" in sections[0].body

    def test_empty_document_yields_no_chunks(self) -> None:
        assert chunk_markdown("\n\n") == []


def test_document_title_is_first_h1_else_fallback() -> None:
    assert document_title(POLICY, "fallback") == "Acme Procurement Policy"
    assert document_title("## Only h2\n\ntext", "procurement") == "procurement"


@pytest.mark.parametrize("name", ["arxiv", "Policies", "has space", "", "-leading"])
def test_validate_collection_rejects_bad_or_reserved_names(name: str) -> None:
    with pytest.raises(ValueError):
        validate_collection(name)


def test_ingest_rejects_empty_file_before_writing(tmp_path: Path) -> None:
    empty = tmp_path / "empty.md"
    empty.write_text("")
    # An unreachable database URL proves the check runs before connecting.
    with pytest.raises(ValueError, match="no chunks"):
        asyncio.run(ingest_markdown([empty], "policies", FakeEmbedder(), "postgresql://x@nowhere"))


def test_reingest_replaces_a_documents_chunks(database_url: str, tmp_path: Path) -> None:
    collection = f"test-{uuid.uuid4().hex[:12]}"
    path = tmp_path / "procurement.md"

    async def chunk_rows(conn) -> list:
        return await conn.fetch(
            "SELECT id, section, text FROM chunks WHERE collection=$1 ORDER BY chunk_index",
            collection,
        )

    async def scenario() -> None:
        conn = await db.connect(database_url)
        try:
            path.write_text(POLICY)
            first = await ingest_markdown([path], collection, FakeEmbedder(), database_url)
            assert first == {path.resolve().as_uri(): 3}
            before = await chunk_rows(conn)

            path.write_text(POLICY.replace("EUR 10,000", "EUR 25,000") + "\n## 3. New\n\nAdded.\n")
            await ingest_markdown([path], collection, FakeEmbedder(), database_url)
            after = await chunk_rows(conn)

            assert len(after) == 4
            assert not {r["id"] for r in before} & {r["id"] for r in after}
            assert "EUR 25,000" in after[2]["text"] and after[3]["section"] == "3. New"
            papers = await conn.fetch(
                "SELECT title, source_uri FROM papers WHERE collection=$1", collection
            )
            assert [(p["title"], p["source_uri"]) for p in papers] == [
                ("Acme Procurement Policy", path.resolve().as_uri())
            ]
        finally:
            await conn.execute("DELETE FROM papers WHERE collection=$1", collection)
            await conn.close()

    asyncio.run(scenario())
