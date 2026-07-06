import asyncio

import pytest

from anchorag.retrieval.router import QueryRouter, RouterError


class ScriptedLLM:
    def __init__(self, reply: str) -> None:
        self.prompts: list[str] = []
        self._reply = reply

    async def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._reply


def test_naive_query_routes_to_naive() -> None:
    llm = ScriptedLLM('{"mode": "naive", "reasoning": "single fact lookup"}')
    decision = asyncio.run(QueryRouter(llm).route("What year was the paper published?"))
    assert decision.mode == "naive"
    assert decision.reasoning == "single fact lookup"
    assert decision.query == "What year was the paper published?"
    assert "What year was the paper published?" in llm.prompts[0]


def test_complex_query_routes_to_agentic() -> None:
    llm = ScriptedLLM(
        '{"mode": "agentic", "reasoning": "requires comparing two papers across sub-questions"}'
    )
    decision = asyncio.run(
        QueryRouter(llm).route(
            "How does this paper's kernel method compare to the prior SVM approach, "
            "and what tradeoff does each make?"
        )
    )
    assert decision.mode == "agentic"


def test_markdown_fenced_json_is_stripped() -> None:
    llm = ScriptedLLM('```json\n{"mode": "hybrid", "reasoning": "needs precise terms"}\n```')
    decision = asyncio.run(QueryRouter(llm).route("what regularizer is used and why?"))
    assert decision.mode == "hybrid"


class TestFailLoud:
    def test_invalid_json_raises_router_error(self) -> None:
        llm = ScriptedLLM("this is not json at all")
        with pytest.raises(RouterError, match="not valid JSON"):
            asyncio.run(QueryRouter(llm).route("anything"))

    def test_invalid_mode_value_raises_router_error(self) -> None:
        llm = ScriptedLLM('{"mode": "banana", "reasoning": "nonsense"}')
        with pytest.raises(RouterError, match="invalid mode"):
            asyncio.run(QueryRouter(llm).route("anything"))

    def test_missing_mode_key_raises_router_error(self) -> None:
        llm = ScriptedLLM('{"reasoning": "forgot the mode field"}')
        with pytest.raises(RouterError):
            asyncio.run(QueryRouter(llm).route("anything"))
