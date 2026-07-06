# /// script
# ///
"""Generate the golden eval dataset from the ingested corpus.

Design (ADR-style note): rather than hand-writing 50 queries, questions are
synthesized from real ingested chunks with an LLM, which gives each query a
*known ground-truth source* (the chunk(s)/paper(s) it was generated from) —
without that, context precision/recall can't be measured against anything.
This is the same idea RAGAS's test-set generation uses.

Three complexity tiers (CLAUDE.md: "spanning simple/complex/multi-hop"):
- simple:    one question from one chunk, answerable standalone.
- complex:   one question spanning two chunks from the SAME paper, needing
             synthesis but no cross-document reasoning.
- multi_hop: one question spanning two chunks from DIFFERENT papers,
             needing comparison/synthesis across documents.

Run:
    uv run python -m eval.golden_dataset.generate_dataset --n-simple 25 \
        --n-complex 15 --n-multi-hop 10
"""

import argparse
import asyncio
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

from anchorag.config import get_settings
from anchorag.ingestion import db
from anchorag.llm import build_llm
from anchorag.llm.client import LLM
from eval.llm_retry import RETRYABLE_ERRORS, RetryingLLM

log = logging.getLogger(__name__)

OUTPUT_PATH = Path(__file__).parent / "queries.json"

SIMPLE_PROMPT = """\
Read this passage from a scientific paper and write ONE factual question
that is fully answered by it. The question must be self-contained (would
make sense to someone who hasn't seen the passage) and answerable using
ONLY this passage.

Respond with ONLY a JSON object, no markdown fences:
{{"question": "<question>"}}

Passage:
{text}"""

COMPLEX_PROMPT = """\
Read these two passages from the SAME scientific paper and write ONE
question that requires information from BOTH passages together to answer
(not answerable from either one alone). Self-contained question.

Respond with ONLY a JSON object, no markdown fences:
{{"question": "<question>"}}

Passage A:
{text_a}

Passage B:
{text_b}"""

MULTIHOP_PROMPT = """\
Read these two passages from TWO DIFFERENT scientific papers and write ONE
comparison or synthesis question that requires information from BOTH
passages together (not answerable from either one alone). Self-contained
question.

Respond with ONLY a JSON object, no markdown fences:
{{"question": "<question>"}}

Passage A:
{text_a}

Passage B:
{text_b}"""


@dataclass(frozen=True)
class GoldenQuery:
    id: str
    question: str
    complexity: str  # simple | complex | multi_hop
    source_chunk_ids: list[int]
    source_paper_ids: list[int]


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    return text


async def _ask_question(llm: LLM, prompt: str) -> str | None:
    try:
        raw = await llm.generate(prompt)
    except RETRYABLE_ERRORS as exc:
        # RetryingLLM already retried; this means it's genuinely exhausted.
        # One stubborn chunk shouldn't abort a 50-query batch — skip it
        # loudly (logged) and let the caller move to the next candidate.
        log.warning("Golden-set generation: LLM call failed after retries: %r", exc)
        return None
    try:
        payload = json.loads(_strip_fences(raw))
    except json.JSONDecodeError:
        log.warning("Golden-set generation: bad JSON from LLM: %r", raw)
        return None
    question = str(payload.get("question", "")).strip()
    return question or None


async def _sample_single_chunks(conn, n: int) -> list[dict]:
    rows = await conn.fetch("SELECT id, paper_id, text FROM chunks ORDER BY random() LIMIT $1", n)
    return [dict(r) for r in rows]


async def _sample_same_paper_pairs(conn, n: int) -> list[tuple[dict, dict]]:
    rows = await conn.fetch(
        """
        SELECT paper_id FROM chunks
        GROUP BY paper_id HAVING count(*) >= 2
        ORDER BY random() LIMIT $1
        """,
        n,
    )
    pairs = []
    for row in rows:
        chunk_rows = await conn.fetch(
            "SELECT id, paper_id, text FROM chunks WHERE paper_id=$1 ORDER BY random() LIMIT 2",
            row["paper_id"],
        )
        if len(chunk_rows) == 2:
            pairs.append((dict(chunk_rows[0]), dict(chunk_rows[1])))
    return pairs


async def _sample_cross_paper_pairs(conn, n: int) -> list[tuple[dict, dict]]:
    pairs = []
    for _ in range(n):
        paper_rows = await conn.fetch(
            "SELECT paper_id FROM (SELECT DISTINCT paper_id FROM chunks) p "
            "ORDER BY random() LIMIT 2"
        )
        if len(paper_rows) < 2:
            break
        chunk_a = await conn.fetchrow(
            "SELECT id, paper_id, text FROM chunks WHERE paper_id=$1 ORDER BY random() LIMIT 1",
            paper_rows[0]["paper_id"],
        )
        chunk_b = await conn.fetchrow(
            "SELECT id, paper_id, text FROM chunks WHERE paper_id=$1 ORDER BY random() LIMIT 1",
            paper_rows[1]["paper_id"],
        )
        if chunk_a and chunk_b:
            pairs.append((dict(chunk_a), dict(chunk_b)))
    return pairs


DEFAULT_CONCURRENCY = 1


async def _ask_bounded(llm: LLM, prompt: str, semaphore: asyncio.Semaphore) -> str | None:
    async with semaphore:
        return await _ask_question(llm, prompt)


async def generate(
    n_simple: int,
    n_complex: int,
    n_multi_hop: int,
    database_url: str,
    llm: LLM,
    concurrency: int = DEFAULT_CONCURRENCY,
) -> list[GoldenQuery]:
    """Sample candidates for all three tiers, then fire the LLM calls
    concurrently (bounded by `concurrency`) rather than one at a time.

    Sequential calls made total wall time the SUM of every call's latency —
    with Kimi occasionally taking 30-150s per call (retries included) that
    made a 50-query run take hours. Concurrency makes wall time scale with
    the slowest *batch*, not the sum of every individual call.
    """
    conn = await db.connect(database_url)
    try:
        simple_chunks = await _sample_single_chunks(conn, n_simple * 2)  # oversample for skips
        complex_pairs = await _sample_same_paper_pairs(conn, n_complex * 2)
        multihop_pairs = await _sample_cross_paper_pairs(conn, n_multi_hop * 2)
    finally:
        await conn.close()

    semaphore = asyncio.Semaphore(concurrency)

    simple_questions = await asyncio.gather(
        *(
            _ask_bounded(llm, SIMPLE_PROMPT.format(text=chunk["text"]), semaphore)
            for chunk in simple_chunks
        )
    )
    complex_questions = await asyncio.gather(
        *(
            _ask_bounded(
                llm,
                COMPLEX_PROMPT.format(text_a=a["text"], text_b=b["text"]),
                semaphore,
            )
            for a, b in complex_pairs
        )
    )
    multihop_questions = await asyncio.gather(
        *(
            _ask_bounded(
                llm,
                MULTIHOP_PROMPT.format(text_a=a["text"], text_b=b["text"]),
                semaphore,
            )
            for a, b in multihop_pairs
        )
    )

    queries: list[GoldenQuery] = []
    for i, (chunk, question) in enumerate(zip(simple_chunks, simple_questions, strict=True)):
        if question is None or len([q for q in queries if q.complexity == "simple"]) >= n_simple:
            continue
        queries.append(
            GoldenQuery(
                id=f"simple-{i}",
                question=question,
                complexity="simple",
                source_chunk_ids=[chunk["id"]],
                source_paper_ids=[chunk["paper_id"]],
            )
        )

    for i, ((chunk_a, chunk_b), question) in enumerate(
        zip(complex_pairs, complex_questions, strict=True)
    ):
        if question is None or len([q for q in queries if q.complexity == "complex"]) >= n_complex:
            continue
        queries.append(
            GoldenQuery(
                id=f"complex-{i}",
                question=question,
                complexity="complex",
                source_chunk_ids=[chunk_a["id"], chunk_b["id"]],
                source_paper_ids=[chunk_a["paper_id"]],
            )
        )

    for i, ((chunk_a, chunk_b), question) in enumerate(
        zip(multihop_pairs, multihop_questions, strict=True)
    ):
        if (
            question is None
            or len([q for q in queries if q.complexity == "multi_hop"]) >= n_multi_hop
        ):
            continue
        queries.append(
            GoldenQuery(
                id=f"multihop-{i}",
                question=question,
                complexity="multi_hop",
                source_chunk_ids=[chunk_a["id"], chunk_b["id"]],
                source_paper_ids=[chunk_a["paper_id"], chunk_b["paper_id"]],
            )
        )
    return queries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-simple", type=int, default=25)
    parser.add_argument("--n-complex", type=int, default=15)
    parser.add_argument("--n-multi-hop", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    llm = RetryingLLM(
        build_llm(
            settings.gemini_api_key,
            settings.generation_model,
            settings.moonshot_api_key,
            settings.moonshot_model,
            settings.openai_api_key,
            settings.openai_model,
        )
    )

    queries = asyncio.run(
        generate(
            args.n_simple,
            args.n_complex,
            args.n_multi_hop,
            settings.database_url,
            llm,
            concurrency=args.concurrency,
        )
    )

    total_wanted = args.n_simple + args.n_complex + args.n_multi_hop
    if len(queries) < total_wanted:
        log.warning(
            "Generated only %d/%d requested queries (some LLM outputs were skipped)",
            len(queries),
            total_wanted,
        )
    if len(queries) < 50:
        raise RuntimeError(
            f"Golden dataset has only {len(queries)} queries — CLAUDE.md requires at least 50"
        )

    OUTPUT_PATH.write_text(json.dumps([asdict(q) for q in queries], indent=2))
    log.info("Wrote %d golden queries to %s", len(queries), OUTPUT_PATH)


if __name__ == "__main__":
    main()
