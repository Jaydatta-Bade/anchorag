"""Paragraph-aware word-window chunking.

Chunking rationale (ADR-style, per project principle #3):

- Target ~350 words per chunk (~450-550 bge-m3 tokens for scientific English).
  Retrieval granularity degrades in both directions: much smaller and a chunk
  loses the surrounding argument (hurting answerability), much larger and
  dense vectors blur multiple topics together (hurting precision). 350 words
  sits in the well-established 256-512 token sweet spot for passage retrieval.
- ~60 words of overlap so a fact straddling a chunk boundary is fully
  contained in at least one chunk.
- Paragraph-aware greedy packing: paragraphs are the dataset's natural
  semantic unit (the arXiv corpus uses blank-line-separated paragraphs), so
  chunks never split mid-paragraph unless a single paragraph alone exceeds
  the window, in which case it is split on sentence-ish boundaries.
- Word-based sizing instead of running the bge-m3 tokenizer over the whole
  corpus: tokenizing 200k papers twice (once to size, once to embed) is pure
  overhead, and the embed step truncates safely at the model limit anyway.

Deterministic: same input always yields the same chunks, which keeps chunk
IDs stable across re-runs — a requirement for the citation-grounding layer.
"""

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ChunkParams:
    target_words: int = 350
    overlap_words: int = 60
    min_chunk_words: int = 40


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    word_count: int = field(default=0)


DEFAULT_PARAMS = ChunkParams()

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def chunk_article(article: str, params: ChunkParams = DEFAULT_PARAMS) -> list[Chunk]:
    """Split an article into overlapping chunks of ~target_words words."""
    paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT.split(article) if p.strip()]
    if not paragraphs:
        return []

    # Break oversized paragraphs on sentence boundaries first so the packer
    # below only ever deals with units <= target_words.
    units: list[str] = []
    for paragraph in paragraphs:
        if _word_count(paragraph) <= params.target_words:
            units.append(paragraph)
        else:
            units.extend(_split_oversized(paragraph, params.target_words))

    chunks: list[Chunk] = []
    current: list[str] = []
    current_words = 0
    for unit in units:
        unit_words = _word_count(unit)
        if current and current_words + unit_words > params.target_words:
            chunks.append(_make_chunk(len(chunks), current))
            overlap = _tail_words(" ".join(current), params.overlap_words)
            current = [overlap] if overlap else []
            current_words = _word_count(overlap)
        current.append(unit)
        current_words += unit_words

    if current:
        last = _make_chunk(len(chunks), current)
        if last.word_count >= params.min_chunk_words or not chunks:
            chunks.append(last)
        else:
            # Too small to stand alone: merge into the previous chunk rather
            # than emitting a fragment that would retrieve poorly.
            prev = chunks[-1]
            merged_text = prev.text + "\n\n" + last.text
            chunks[-1] = Chunk(prev.index, merged_text, _word_count(merged_text))
    return chunks


def _split_oversized(paragraph: str, target_words: int) -> list[str]:
    sentences = _SENTENCE_SPLIT.split(paragraph)
    pieces: list[str] = []
    buf: list[str] = []
    buf_words = 0
    for sentence in sentences:
        # A single "sentence" longer than the target happens in arXiv text
        # (formula-heavy passages with no punctuation). Hard-split it on raw
        # word windows — without this, one chunk can reach thousands of words
        # and OOM the embedder.
        for piece in _word_windows(sentence, target_words):
            piece_words = _word_count(piece)
            if buf and buf_words + piece_words > target_words:
                pieces.append(" ".join(buf))
                buf, buf_words = [], 0
            buf.append(piece)
            buf_words += piece_words
    if buf:
        pieces.append(" ".join(buf))
    return pieces


def _word_windows(text: str, target_words: int) -> list[str]:
    words = text.split()
    if len(words) <= target_words:
        return [text] if words else []
    return [" ".join(words[i : i + target_words]) for i in range(0, len(words), target_words)]


def _make_chunk(index: int, parts: list[str]) -> Chunk:
    text = "\n\n".join(parts)
    return Chunk(index=index, text=text, word_count=_word_count(text))


def _word_count(text: str) -> int:
    return len(text.split())


def _tail_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[-n:]) if n > 0 else ""
