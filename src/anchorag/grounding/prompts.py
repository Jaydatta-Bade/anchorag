"""Prompt template for citation-grounded generation (shared by all modes)."""

# Conversation history is context for phrasing continuity ONLY. It is
# deliberately fenced off from the evidence: the verifier checks claims
# against retrieved chunks, so an answer that "cites" the conversation
# would be flagged — a prior answer must never become a source.
HISTORY_SECTION_TEMPLATE = """\
Earlier conversation (for continuity only — NOT a source; every factual
sentence still needs a [chunk:ID] citation from the context below):
{history}

"""

GROUNDED_PROMPT_TEMPLATE = """\
{history_section}Answer the question using ONLY the numbered context chunks below.

Citation rules — follow them exactly:
- After EVERY sentence that states a fact, cite the chunk(s) it comes from
  using the marker [chunk:ID], e.g. "Entropy increases over time. [chunk:42]"
- Only cite chunk IDs that appear in the context below. Never invent IDs.
- Each sentence should be supported by the chunk(s) it cites on its own —
  do not combine facts from unrelated chunks into a single sentence.
- If the context does not contain the answer, say you don't know. Do not
  invent facts.

Context:
{context}

Question: {question}

Answer (with [chunk:ID] citations):"""


def format_context(chunks: dict[int, str]) -> str:
    return "\n\n".join(f"[chunk:{cid}]\n{text}" for cid, text in chunks.items())
