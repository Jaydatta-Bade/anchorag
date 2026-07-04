"""Embedding generation with BAAI/bge-m3.

Model choice (ADR-style note): bge-m3 is free/self-hosted, multilingual, and
remains the default dense retriever in production RAG stacks as of 2026.
Vectors are L2-normalized at encode time so cosine similarity == inner
product downstream. Per project rule: documents and queries MUST both go
through this module — never mix embedding models within one index.

The `Embedder` protocol exists so tests and the pipeline can inject a fake
without loading the 2GB model.
"""

import logging
from typing import Protocol

log = logging.getLogger(__name__)

MODEL_NAME = "BAAI/bge-m3"
EMBEDDING_DIM = 1024


class Embedder(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class BgeM3Embedder:
    """Lazy-loading bge-m3 embedder. Uses MPS on Apple Silicon, else CPU."""

    def __init__(self, batch_size: int = 32) -> None:
        self._model = None
        self._batch_size = batch_size

    def _load(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            log.info("Loading %s on device=%s", MODEL_NAME, device)
            self._model = SentenceTransformer(MODEL_NAME, device=device)
            # bge-m3 accepts 8192 tokens, but our chunks are ~350 words
            # (~550 tokens). Capping sequence length bounds attention memory
            # on MPS — 8192-token padding head-room OOMs a 16GB machine.
            self._model.max_seq_length = 1024
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]
