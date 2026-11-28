"""Embedding generation with a sentence-transformers model (default BAAI/bge-m3).

Model choice (ADR-style note): bge-m3 is free/self-hosted, multilingual, and
remains the default dense retriever in production RAG stacks as of 2026; the
published benchmarks use it. The model is a setting so a CPU-only deployment
can run a small English model instead (e.g. BAAI/bge-small-en-v1.5, 384 dims,
~130MB): it must then have its own database, because the vector column's
dimension is fixed when the schema is created (db.check_embedding_dim).
Vectors are L2-normalized at encode time so cosine similarity == inner
product downstream. Per project rule: documents and queries MUST both go
through this module — never mix embedding models within one index.

The `Embedder` protocol exists so tests and the pipeline can inject a fake
without loading the model.
"""

import logging
import threading
from collections import OrderedDict
from typing import Protocol

log = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
# bge-m3's dense dimension: the schema default and what the tests' fake vectors use.
EMBEDDING_DIM = 1024
# Chunks are ~350 words (~550 tokens); see _load for why the cap matters.
MAX_SEQ_LENGTH = 1024


class Embedder(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class SentenceEmbedder:
    """Lazy-loading sentence-transformers embedder. Uses MPS on Apple Silicon, else CPU.

    `dimension` is what the database index expects; loading a model that
    produces anything else fails instead of writing unusable vectors.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        dimension: int = EMBEDDING_DIM,
        batch_size: int = 32,
    ) -> None:
        self._model = None
        self._model_name = model_name
        self._dimension = dimension
        self._batch_size = batch_size

    def _load(self):
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            log.info("Loading %s on device=%s", self._model_name, device)
            model = SentenceTransformer(self._model_name, device=device)
            produced = model.get_embedding_dimension()
            if produced != self._dimension:
                raise ValueError(
                    f"{self._model_name} produces {produced}-dim vectors but "
                    f"EMBEDDING_DIM is {self._dimension}; set both to match the model"
                )
            # bge-m3 accepts 8192 tokens, but our chunks are ~550 tokens.
            # Capping sequence length bounds attention memory on MPS —
            # 8192-token padding head-room OOMs a 16GB machine. Smaller models
            # have a lower limit of their own, which is kept.
            model.max_seq_length = min(model.max_seq_length, MAX_SEQ_LENGTH)
            self._model = model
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


class CachingEmbedder:
    """LRU cache over any Embedder, keyed by exact text.

    Query-time win only: repeated questions skip the encode entirely.
    Ingestion should NOT go through this — document texts are unique, so
    caching them just burns memory. Thread-safe because retrieval paths
    call embed_texts via asyncio.to_thread, so concurrent requests hit
    this from different worker threads.
    """

    def __init__(self, inner: Embedder, maxsize: int = 2048) -> None:
        self._inner = inner
        self._maxsize = maxsize
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            found = {t: self._cache[t] for t in texts if t in self._cache}
            for t in found:
                self._cache.move_to_end(t)
        misses = [t for t in dict.fromkeys(texts) if t not in found]
        if misses:
            for text, vector in zip(misses, self._inner.embed_texts(misses), strict=True):
                found[text] = vector
            with self._lock:
                self._cache.update((t, found[t]) for t in misses)
                while len(self._cache) > self._maxsize:
                    self._cache.popitem(last=False)
        return [found[t] for t in texts]
