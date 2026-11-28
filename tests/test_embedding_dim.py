"""The vector column's size is fixed at schema creation; a different model must not use it."""

import asyncio
import uuid

import pytest
import sentence_transformers

from anchorag.ingestion import db
from anchorag.ingestion.embedder import SentenceEmbedder


class _FakeSentenceTransformer:
    max_seq_length = 512

    def __init__(self, name: str, device: str) -> None:
        self.name = name

    def get_embedding_dimension(self) -> int:
        return 384


def test_embedder_refuses_a_model_of_another_dimension(monkeypatch) -> None:
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _FakeSentenceTransformer)
    embedder = SentenceEmbedder("small-model", dimension=1024)
    with pytest.raises(ValueError, match="small-model produces 384-dim vectors"):
        embedder.embed_texts(["anything"])


def test_embedder_keeps_a_lower_sequence_limit_of_the_model(monkeypatch) -> None:
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _FakeSentenceTransformer)
    model = SentenceEmbedder("small-model", dimension=384)._load()
    assert model.max_seq_length == 512


def test_check_embedding_dim_follows_the_existing_column(database_url: str) -> None:
    """Run in a throwaway schema so the shared `chunks` table is untouched."""
    schema = f"dimcheck_{uuid.uuid4().hex[:12]}"

    async def scenario() -> None:
        conn = await db.connect(database_url)
        try:
            await conn.execute(f"CREATE SCHEMA {schema}")
            await conn.execute(f"SET search_path TO {schema}")
            await db.check_embedding_dim(conn, 3)  # no table yet: nothing to contradict
            await conn.execute("CREATE TABLE chunks (embedding public.vector(3))")
            await db.check_embedding_dim(conn, 3)
            with pytest.raises(db.EmbeddingDimMismatch, match="holds 3-dim vectors"):
                await db.check_embedding_dim(conn, 4)
        finally:
            await conn.execute(f"DROP SCHEMA {schema} CASCADE")
            await conn.close()

    asyncio.run(scenario())
