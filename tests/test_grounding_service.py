import asyncio

from anchorag.grounding import Verdict
from anchorag.grounding.service import generate_grounded


class ScriptedLLM:
    def __init__(self, reply: str) -> None:
        self.prompts: list[str] = []
        self._reply = reply

    async def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._reply


CHUNKS = {
    10: "The reciprocal rank fusion constant is set to sixty in the original paper.",
    11: "HNSW graph indexes trade build time for fast approximate search.",
}


def test_grounded_generation_prompts_with_ids_and_verifies() -> None:
    llm = ScriptedLLM("The fusion constant is sixty in the original paper. [chunk:10]")
    result = asyncio.run(generate_grounded(llm, "what is the RRF constant?", CHUNKS))
    # prompt must expose chunk IDs so the model can cite them
    assert "[chunk:10]" in llm.prompts[0]
    assert "[chunk:11]" in llm.prompts[0]
    assert "what is the RRF constant?" in llm.prompts[0]
    assert result.report.all_grounded
    assert result.report.claims[0].supporting_chunk_id == 10
    assert result.generation_ms > 0


def test_ungrounded_generation_is_flagged_not_dropped_silently() -> None:
    llm = ScriptedLLM("Vector databases were invented on the moon. [chunk:11]")
    result = asyncio.run(generate_grounded(llm, "history of vector dbs?", CHUNKS))
    assert not result.report.all_grounded
    assert result.report.claims[0].verdict == Verdict.UNSUPPORTED
    # the answer text is preserved — flagging, not censoring
    assert "moon" in result.answer
