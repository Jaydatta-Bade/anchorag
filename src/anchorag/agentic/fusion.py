"""Context fusion: dedupe chunks retrieved across sub-questions, then apply
Maximal Marginal Relevance (MMR) to pick a diverse final set.

Why MMR here specifically: naive/hybrid modes answer one question, so their
top-k is already what the LLM should see. Agentic mode retrieves per
sub-question, so the same passage often gets pulled by multiple
sub-questions (near-duplicate signal) while a genuinely different angle
gets crowded out. MMR trades a little top-1 relevance for coverage across
the sub-questions — exactly the shape multi-hop synthesis needs.

Embeddings for MMR reuse the vectors already stored at ingestion (see
db.get_chunk_embeddings) rather than re-embedding chunk text — no extra
model calls.
"""

from anchorag.retrieval.naive import RetrievedChunk

DEFAULT_LAMBDA = 0.6  # weight on query relevance vs. diversity from picks


def dedupe_chunks(ranked_lists: list[list[RetrievedChunk]]) -> list[RetrievedChunk]:
    """Flatten retrieval results from multiple sub-questions, keeping each
    chunk's best (highest) score across all the lists it appeared in."""
    best: dict[int, RetrievedChunk] = {}
    for ranked in ranked_lists:
        for chunk in ranked:
            existing = best.get(chunk.chunk_id)
            if existing is None or chunk.score > existing.score:
                best[chunk.chunk_id] = chunk
    return sorted(best.values(), key=lambda c: c.score, reverse=True)


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def mmr_select(
    query_embedding: list[float],
    candidates: list[RetrievedChunk],
    embeddings: dict[int, list[float]],
    k: int,
    lambda_mult: float = DEFAULT_LAMBDA,
) -> list[RetrievedChunk]:
    """Greedily select k chunks maximizing λ·relevance − (1−λ)·max-similarity-to-selected.

    Vectors are the normalized bge-m3 embeddings, so dot product == cosine
    similarity. Candidates missing an embedding (shouldn't happen — every
    chunk has one from ingestion) are skipped rather than crashing MMR.
    """
    pool = [c for c in candidates if c.chunk_id in embeddings]
    selected: list[RetrievedChunk] = []
    while pool and len(selected) < k:
        if not selected:
            best = max(pool, key=lambda c: _dot(query_embedding, embeddings[c.chunk_id]))
        else:

            def mmr_score(c: RetrievedChunk) -> float:
                relevance = _dot(query_embedding, embeddings[c.chunk_id])
                redundancy = max(
                    _dot(embeddings[c.chunk_id], embeddings[s.chunk_id]) for s in selected
                )
                return lambda_mult * relevance - (1 - lambda_mult) * redundancy

            best = max(pool, key=mmr_score)
        selected.append(best)
        pool.remove(best)
    return selected
