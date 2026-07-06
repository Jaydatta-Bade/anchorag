"""Query router: classifies each query into naive / hybrid / agentic.

Design (ADR-style note): a single prompted LLM call with structured JSON
output, per CLAUDE.md's "start as a prompted LLM call" guidance — a trained
classifier is a stretch goal, not a Phase 5 requirement, and would need a
labeled dataset this project doesn't have yet.

The classifier reasons about query *shape*, not topic:
- naive:    single fact, answerable from one passage, speed/cost matters
- hybrid:   needs precise terminology matching or moderate synthesis within
            a single source — the production default
- agentic:  requires decomposition into sub-questions, comparison across
            multiple papers/sections, or multi-hop reasoning

Every decision is returned with the model's stated reasoning and logged —
per the project's "log routing decisions with reasoning for traceability"
requirement — so a wrong route is debuggable after the fact, not a mystery.

Fail loud: if classification fails (bad JSON, LLM error), the router does
NOT silently default to naive — it raises, since silently downgrading a
complex query to the cheapest path is exactly the kind of hidden failure
this project's principles forbid. Callers decide the fallback policy.
"""

import json
import logging
from dataclasses import dataclass
from typing import Literal, Protocol

log = logging.getLogger(__name__)

Mode = Literal["naive", "hybrid", "agentic"]

ROUTER_PROMPT = """\
Classify the following user query into exactly one retrieval mode:

- "naive": a single, simple factual question answerable from one passage
  of a single document. E.g. "What dataset did the paper use?"
- "hybrid": needs precise terminology/keyword matching or moderate
  synthesis within one document, but not decomposition into sub-questions.
  E.g. "What regularization method does the paper propose and why?"
- "agentic": requires multi-hop reasoning, decomposition into sub-questions,
  or comparison/synthesis across multiple documents.
  E.g. "How does this paper's approach compare to prior kernel methods,
  and what tradeoff does it make?"

Respond with ONLY a JSON object, no markdown fences, no other text:
{{"mode": "naive" | "hybrid" | "agentic", "reasoning": "<one sentence>"}}

Query: {query}"""


class LLM(Protocol):
    async def generate(self, prompt: str) -> str: ...


@dataclass(frozen=True)
class RoutingDecision:
    mode: Mode
    reasoning: str
    query: str


class RouterError(RuntimeError):
    """Raised when the LLM's classification can't be parsed or is invalid."""


def _parse(raw: str, query: str) -> RoutingDecision:
    text = raw.strip()
    # Models sometimes wrap JSON in ```json fences despite instructions —
    # strip them rather than fail loud on a purely cosmetic deviation.
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RouterError(f"Router response was not valid JSON: {raw!r}") from exc

    mode = payload.get("mode")
    if mode not in ("naive", "hybrid", "agentic"):
        raise RouterError(f"Router returned an invalid mode: {payload.get('mode')!r}")

    reasoning = payload.get("reasoning", "")
    return RoutingDecision(mode=mode, reasoning=reasoning, query=query)


class QueryRouter:
    def __init__(self, llm: LLM) -> None:
        self._llm = llm

    async def route(self, query: str) -> RoutingDecision:
        raw = await self._llm.generate(ROUTER_PROMPT.format(query=query))
        decision = _parse(raw, query)
        log.info(
            "router decision: mode=%s query=%r reasoning=%r",
            decision.mode,
            query,
            decision.reasoning,
        )
        return decision
