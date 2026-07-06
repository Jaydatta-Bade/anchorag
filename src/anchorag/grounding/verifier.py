"""Claim-level citation verification — the core guarantee.

Every factual claim in a generated answer must map to a real chunk ID from
the retrieved context. Claims that can't be grounded are flagged, never
silently presented as fact.

Verification design (ADR-style note):

Answers cite chunks inline as ``[chunk:ID]``. The verifier splits the answer
into sentence-level claims and checks each one's content-word coverage
against the chunk(s) it cites:

- **GROUNDED** — some single cited chunk covers the claim's content words
  (coverage ≥ threshold). The strong case.
- **SYNTHESIZED** — no single cited chunk covers the claim, but the union of
  cited chunks does. This is exactly the adversarial failure mode where an
  answer stitches two unrelated chunks into one composite assertion, so it
  is flagged rather than accepted. Legitimate multi-chunk syntheses get
  flagged too — deliberately conservative, per the fail-loud principle.
- **UNSUPPORTED** — cites real chunks, but even their union doesn't cover
  the claim's content.
- **UNCITED** — a factual-looking sentence with no citation at all.
- **UNKNOWN_CHUNK** — cites a chunk ID that was never retrieved
  (a hallucinated citation; always a hard failure).

Lexical coverage is intentionally simple and inspectable: no model call, no
hidden judgment. Its known limitation — a paraphrase with low word overlap
can be wrongly flagged — errs toward false alarms, never toward silently
passing an ungrounded claim. An NLI/LLM entailment upgrade can slot in
behind the same report format later.
"""

import re
from dataclasses import dataclass
from enum import StrEnum


class Verdict(StrEnum):
    GROUNDED = "grounded"
    SYNTHESIZED = "synthesized"
    UNSUPPORTED = "unsupported"
    UNCITED = "uncited"
    UNKNOWN_CHUNK = "unknown_chunk"


@dataclass(frozen=True)
class ClaimCheck:
    text: str
    cited_ids: tuple[int, ...]
    verdict: Verdict
    support_score: float  # best single-chunk coverage in [0, 1]
    supporting_chunk_id: int | None


@dataclass(frozen=True)
class GroundingReport:
    claims: list[ClaimCheck]

    @property
    def all_grounded(self) -> bool:
        return bool(self.claims) and all(c.verdict == Verdict.GROUNDED for c in self.claims)

    @property
    def flagged(self) -> list[ClaimCheck]:
        return [c for c in self.claims if c.verdict != Verdict.GROUNDED]


# Matches one citation block. LLMs vary the format in practice — observed:
# "[chunk:4]", "[chunk:4, chunk:5]", "[chunks: 1, 2]" — so a block is any
# bracketed chunk marker, and every integer inside it is a cited ID.
CITATION_RE = re.compile(r"\[chunks?:\s*\d+(?:\s*,\s*(?:chunks?:\s*)?\d+)*\]")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_LEADING_CITATIONS = re.compile(rf"^((?:{CITATION_RE.pattern}\s*)+)(.*)$", re.S)
_INT_RE = re.compile(r"\d+")


def _extract_cited_ids(sentence: str) -> tuple[int, ...]:
    ids: list[int] = []
    for block in CITATION_RE.findall(sentence):
        ids.extend(int(m) for m in _INT_RE.findall(block))
    return tuple(ids)


# Minimal stopword list — enough to keep coverage scores about content words.
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "so",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "there",
        "their",
        "they",
        "he",
        "she",
        "we",
        "you",
        "i",
        "not",
        "no",
        "nor",
        "do",
        "does",
        "did",
        "done",
        "can",
        "could",
        "will",
        "would",
        "shall",
        "should",
        "may",
        "might",
        "must",
        "have",
        "has",
        "had",
        "about",
        "into",
        "over",
        "under",
        "between",
        "during",
        "according",
        "also",
        "which",
        "who",
        "whom",
        "whose",
        "what",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "only",
        "own",
        "same",
        "very",
        "s",
        "t",
        "just",
        "don",
        "now",
    ]
)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")

# 0.6, not 0.5: a claim stitched half-and-half from two unrelated chunks
# scores exactly 0.5 against each — the threshold must sit strictly above
# that signature or the canonical adversarial case slips through as grounded.
DEFAULT_THRESHOLD = 0.6

_SUFFIXES = ("ing", "ed", "es", "ly", "s", "e")


def _stem(word: str) -> str:
    """Poor-man's stemmer: iteratively strip common suffixes.

    Deliberately crude — it only needs to make inflection pairs like
    enables/enabling or process/processing collide. Over-stemming errs
    toward matching, and the coverage threshold guards against that.
    """
    changed = True
    while changed and len(word) > 4:
        changed = False
        for suffix in _SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                word = word[: -len(suffix)]
                changed = True
                break
    return word


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS}


def coverage(claim_text: str, chunk_text: str) -> float:
    """Fraction of the claim's content words present in the chunk."""
    claim_words = content_words(claim_text)
    if not claim_words:
        return 1.0  # nothing factual to support
    return len(claim_words & content_words(chunk_text)) / len(claim_words)


def split_claims(answer: str) -> list[tuple[str, tuple[int, ...]]]:
    """Split an answer into (sentence, cited_ids) pairs.

    Citations may appear before the period ("fact [chunk:1].") or after it
    ("fact. [chunk:1]") — markers at the start of a split segment belong to
    the sentence they follow, so they are re-attached to the previous claim.
    """
    sentences: list[str] = []
    for raw in _SENTENCE_SPLIT.split(answer.strip()):
        part = raw.strip()
        if not part:
            continue
        match = _LEADING_CITATIONS.match(part)
        if match and sentences:
            sentences[-1] += " " + match.group(1).strip()
            part = match.group(2).strip()
            if not part:
                continue
        sentences.append(part)
    return [(sentence, _extract_cited_ids(sentence)) for sentence in sentences]


def verify_answer(
    answer: str,
    chunks: dict[int, str],
    threshold: float = DEFAULT_THRESHOLD,
) -> GroundingReport:
    """Verify every claim in `answer` against the retrieved `chunks` (id → text)."""
    checks: list[ClaimCheck] = []
    for sentence, cited_ids in split_claims(answer):
        claim_text = CITATION_RE.sub("", sentence).strip()
        if not content_words(claim_text):
            continue  # citation-only fragments, pure punctuation

        if not cited_ids:
            checks.append(ClaimCheck(claim_text, (), Verdict.UNCITED, 0.0, None))
            continue

        unknown = [cid for cid in cited_ids if cid not in chunks]
        if unknown:
            checks.append(ClaimCheck(claim_text, cited_ids, Verdict.UNKNOWN_CHUNK, 0.0, None))
            continue

        per_chunk = {cid: coverage(claim_text, chunks[cid]) for cid in cited_ids}
        best_id, best_score = max(per_chunk.items(), key=lambda item: item[1])
        if best_score >= threshold:
            checks.append(ClaimCheck(claim_text, cited_ids, Verdict.GROUNDED, best_score, best_id))
            continue

        union_text = " ".join(chunks[cid] for cid in cited_ids)
        if len(cited_ids) > 1 and coverage(claim_text, union_text) >= threshold:
            checks.append(ClaimCheck(claim_text, cited_ids, Verdict.SYNTHESIZED, best_score, None))
        else:
            checks.append(ClaimCheck(claim_text, cited_ids, Verdict.UNSUPPORTED, best_score, None))
    return GroundingReport(claims=checks)
