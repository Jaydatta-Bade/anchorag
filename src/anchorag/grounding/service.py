"""Grounded generation: cited prompt → LLM → claim verification.

Shared by all retrieval modes (naive, hybrid, agentic) — retrieval decides
WHICH chunks reach the LLM; this module guarantees the answer's claims map
back to them.
"""

import logging
import time
from dataclasses import dataclass

from anchorag.grounding.prompts import (
    GROUNDED_PROMPT_TEMPLATE,
    HISTORY_SECTION_TEMPLATE,
    format_context,
)
from anchorag.grounding.verifier import GroundingReport, verify_answer
from anchorag.llm.client import LLM

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GroundedGeneration:
    answer: str
    report: GroundingReport
    generation_ms: float


def grounded_prompt(question: str, chunks_by_id: dict[int, str], history_text: str = "") -> str:
    history_section = HISTORY_SECTION_TEMPLATE.format(history=history_text) if history_text else ""
    return GROUNDED_PROMPT_TEMPLATE.format(
        history_section=history_section,
        context=format_context(chunks_by_id),
        question=question,
    )


def verify_and_log(answer: str, chunks_by_id: dict[int, str]) -> GroundingReport:
    report = verify_answer(answer, chunks_by_id)
    if not report.all_grounded:
        # Fail loud, not silent — flagged claims are surfaced to the caller
        # AND the logs; they must never pass as verified fact.
        log.warning(
            "Grounding flagged %d/%d claims: %s",
            len(report.flagged),
            len(report.claims),
            [(c.verdict.value, c.text[:80]) for c in report.flagged],
        )
    return report


async def generate_grounded(
    llm: LLM, question: str, chunks_by_id: dict[int, str], history_text: str = ""
) -> GroundedGeneration:
    prompt = grounded_prompt(question, chunks_by_id, history_text)
    t0 = time.perf_counter()
    answer = await llm.generate(prompt)
    generation_ms = (time.perf_counter() - t0) * 1000
    report = verify_and_log(answer, chunks_by_id)
    return GroundedGeneration(answer=answer, report=report, generation_ms=generation_ms)
