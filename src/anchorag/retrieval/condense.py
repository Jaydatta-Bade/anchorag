"""Follow-up condensation: rewrite a conversational follow-up into a
standalone question before routing/retrieval.

Design note (ADR-style): this is the standard "condense question" pattern
for conversational RAG. Retrieval quality collapses on follow-ups like
"and for mixed states?" because the query alone carries no topic; one
cheap LLM call restores it. Everything downstream — router, retrieval,
reranking — operates on the rewritten question. Grounding is unaffected:
claims are still verified against retrieved chunks only, never against
chat history (history is context for generation, not a source).
"""

import logging
from dataclasses import dataclass

from anchorag.llm.client import LLM

log = logging.getLogger(__name__)

# Server-side caps — the client sends the visible thread; we bound what an
# arbitrarily long thread can cost in prompt tokens.
MAX_HISTORY_TURNS = 8
MAX_TURN_CHARS = 1500

CONDENSE_PROMPT = """\
Rewrite the user's follow-up question as a single standalone question that
can be understood without the conversation. Resolve pronouns and implicit
references using the conversation. Preserve the user's intent exactly — do
not answer the question, do not add new constraints.

Conversation so far:
{history}

Follow-up question: {question}

Standalone question:"""


@dataclass(frozen=True)
class ChatTurn:
    role: str  # "user" | "assistant"
    content: str


def format_history(history: list[ChatTurn]) -> str:
    recent = history[-MAX_HISTORY_TURNS:]
    return "\n".join(f"{t.role.upper()}: {t.content[:MAX_TURN_CHARS]}" for t in recent)


async def condense_query(llm: LLM, history: list[ChatTurn], question: str) -> str:
    """Rewrite `question` as standalone, given the conversation.

    LLM provider errors propagate — the same call would fail moments later
    at generation anyway, and the API layer already maps them to clean 502s.
    """
    prompt = CONDENSE_PROMPT.format(history=format_history(history), question=question)
    rewritten = (await llm.generate(prompt)).strip().strip('"')
    if not rewritten:
        # Degrade visibly, not silently: worse retrieval beats no answer.
        log.warning("Condensation returned empty text for %r — using the raw question", question)
        return question
    log.info("Condensed follow-up %r -> %r", question, rewritten)
    return rewritten
