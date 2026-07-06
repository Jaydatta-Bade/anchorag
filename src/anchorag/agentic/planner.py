"""Query decomposition: break a multi-hop query into independent sub-questions.

Design note: like the router (Phase 5), this is a single prompted LLM call
with structured JSON output — no separate planner model or fine-tuning.
Fail loud on bad output, per project principle #4: a planner that silently
falls back to treating the query as single-hop would defeat the point of
routing it here in the first place.
"""

import json
import logging
from dataclasses import dataclass
from typing import Protocol

log = logging.getLogger(__name__)

MAX_SUBQUESTIONS = 4

PLANNER_PROMPT = """\
Break the following question into 2-{max_subq} independent, self-contained
sub-questions whose answers together would let someone answer the original
question. Each sub-question must be answerable on its own (repeat any
necessary context — do not use pronouns that refer to another sub-question).

Respond with ONLY a JSON object, no markdown fences, no other text:
{{"sub_questions": ["<sub-question 1>", "<sub-question 2>", ...]}}

Question: {query}"""


class LLM(Protocol):
    async def generate(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class Plan:
    query: str
    sub_questions: list[str]


class PlannerError(RuntimeError):
    """Raised when the LLM's decomposition can't be parsed or is empty."""


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    return text


async def plan_subquestions(llm: LLM, query: str, max_subquestions: int = MAX_SUBQUESTIONS) -> Plan:
    raw = await llm.generate(PLANNER_PROMPT.format(query=query, max_subq=max_subquestions))
    text = _strip_fences(raw)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PlannerError(f"Planner response was not valid JSON: {raw!r}") from exc

    sub_questions = payload.get("sub_questions")
    if not isinstance(sub_questions, list) or not sub_questions:
        raise PlannerError(f"Planner returned no sub_questions: {payload!r}")
    sub_questions = [str(q).strip() for q in sub_questions if str(q).strip()]
    if not sub_questions:
        raise PlannerError("Planner returned only empty sub-questions")

    plan = Plan(query=query, sub_questions=sub_questions[:max_subquestions])
    log.info(
        "planner decomposed query into %d sub-questions: %s",
        len(plan.sub_questions),
        plan.sub_questions,
    )
    return plan
