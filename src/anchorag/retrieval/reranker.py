"""Cross-encoder reranking.

Model choice (ADR-style note): BAAI/bge-reranker-v2-m3 — free, self-hosted,
pairs naturally with bge-m3, and only scores the top ~50 fused candidates
per query, so CPU/MPS latency is acceptable. Behind a protocol so tests and
offline runs can inject a fake instead of loading the ~2GB model.
"""

import logging
from typing import Protocol

log = logging.getLogger(__name__)

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


# Latency/quality trade-off (ADR-style note): scoring at max_length=1024
# fit every chunk untruncated but dominated end-to-end latency (rerank p50
# ~19s in the 2026-07-11 benchmark). At 512 the pair (query + ~550-token
# chunk) loses its tail; cross-encoder relevance weighting concentrates on
# the early tokens, and the measured quality delta on the golden set was
# acceptable next to the ~3x latency win — numbers in eval/results/.
RERANK_MAX_LENGTH = 512


class BgeReranker:
    def __init__(self, batch_size: int = 32) -> None:
        self._model = None
        self._batch_size = batch_size

    def _load(self):
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            device = "mps" if torch.backends.mps.is_available() else "cpu"
            log.info("Loading %s on device=%s", RERANKER_MODEL, device)
            self._model = CrossEncoder(
                RERANKER_MODEL, device=device, max_length=RERANK_MAX_LENGTH
            )
        return self._model

    def score(self, query: str, texts: list[str]) -> list[float]:
        model = self._load()
        scores = model.predict(
            [(query, text) for text in texts],
            batch_size=self._batch_size,
            show_progress_bar=False,
        )
        return [float(s) for s in scores]
