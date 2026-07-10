"""Unit tests for the embedding LRU cache and the /query response cache."""

from anchorag.api.cache import ResponseCache
from anchorag.ingestion.embedder import CachingEmbedder


class CountingEmbedder:
    def __init__(self) -> None:
        self.encoded: list[str] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.encoded.extend(texts)
        return [[float(len(t)), 0.0] for t in texts]


def test_caching_embedder_skips_repeat_encodes() -> None:
    inner = CountingEmbedder()
    embedder = CachingEmbedder(inner)

    first = embedder.embed_texts(["alpha", "beta"])
    second = embedder.embed_texts(["alpha", "beta"])

    assert first == second
    assert inner.encoded == ["alpha", "beta"]  # each text encoded exactly once


def test_caching_embedder_handles_mixed_hits_and_duplicates() -> None:
    inner = CountingEmbedder()
    embedder = CachingEmbedder(inner)

    embedder.embed_texts(["alpha"])
    result = embedder.embed_texts(["alpha", "gamma", "gamma"])

    assert inner.encoded == ["alpha", "gamma"]  # gamma encoded once despite the dup
    assert result[1] == result[2]


def test_caching_embedder_evicts_least_recently_used() -> None:
    inner = CountingEmbedder()
    embedder = CachingEmbedder(inner, maxsize=2)

    embedder.embed_texts(["a", "b"])
    embedder.embed_texts(["a"])  # refresh a: b is now the LRU entry
    embedder.embed_texts(["c"])  # evicts b
    embedder.embed_texts(["b"])

    assert inner.encoded == ["a", "b", "c", "b"]  # b re-encoded after eviction


def test_response_cache_hit_and_lru_eviction() -> None:
    cache = ResponseCache(maxsize=2, ttl_s=60.0)
    cache.put("k1", "v1")
    cache.put("k2", "v2")
    assert cache.get("k1") == "v1"  # refresh k1: k2 is now the LRU entry
    cache.put("k3", "v3")

    assert cache.get("k2") is None
    assert cache.get("k1") == "v1"
    assert cache.get("k3") == "v3"


def test_response_cache_expires_entries_by_ttl() -> None:
    clock = {"t": 0.0}
    cache = ResponseCache(maxsize=8, ttl_s=10.0, time_fn=lambda: clock["t"])

    cache.put("k", "v")
    clock["t"] = 9.9
    assert cache.get("k") == "v"
    clock["t"] = 10.0
    assert cache.get("k") is None
