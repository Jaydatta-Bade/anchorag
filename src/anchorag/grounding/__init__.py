"""Citation grounding & verification — the core guarantee (Phase 4).

Every factual claim in a generated answer must map to a real chunk ID
from the retrieved context. Unverifiable claims are flagged or dropped,
never silently presented as fact.
"""

from anchorag.grounding.prompts import GROUNDED_PROMPT_TEMPLATE, format_context
from anchorag.grounding.verifier import (
    ClaimCheck,
    GroundingReport,
    Verdict,
    verify_answer,
)

__all__ = [
    "GROUNDED_PROMPT_TEMPLATE",
    "ClaimCheck",
    "GroundingReport",
    "Verdict",
    "format_context",
    "verify_answer",
]
