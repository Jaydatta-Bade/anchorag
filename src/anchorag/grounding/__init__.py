"""Citation grounding & verification — the core guarantee (Phase 4).

Every factual claim in a generated answer must map to a real chunk ID
from the retrieved context. Unverifiable claims are flagged or dropped,
never silently presented as fact.
"""
