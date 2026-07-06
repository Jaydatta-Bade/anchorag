import asyncio

import pytest

from anchorag.agentic.planner import PlannerError, plan_subquestions


class ScriptedLLM:
    def __init__(self, reply: str) -> None:
        self.prompts: list[str] = []
        self._reply = reply

    async def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self._reply


def test_decomposes_into_subquestions() -> None:
    llm = ScriptedLLM(
        '{"sub_questions": ["What kernel does the paper propose?", '
        '"How does it compare to prior SVM methods?"]}'
    )
    plan = asyncio.run(plan_subquestions(llm, "Compare the proposed kernel to prior SVM methods"))
    assert plan.sub_questions == [
        "What kernel does the paper propose?",
        "How does it compare to prior SVM methods?",
    ]
    assert "Compare the proposed kernel" in llm.prompts[0]


def test_markdown_fenced_json_is_stripped() -> None:
    llm = ScriptedLLM('```json\n{"sub_questions": ["a?", "b?"]}\n```')
    plan = asyncio.run(plan_subquestions(llm, "anything"))
    assert plan.sub_questions == ["a?", "b?"]


def test_truncates_to_max_subquestions() -> None:
    llm = ScriptedLLM('{"sub_questions": ["a?", "b?", "c?", "d?", "e?", "f?"]}')
    plan = asyncio.run(plan_subquestions(llm, "anything", max_subquestions=3))
    assert len(plan.sub_questions) == 3


def test_blank_subquestions_are_dropped() -> None:
    llm = ScriptedLLM('{"sub_questions": ["real question?", "  ", ""]}')
    plan = asyncio.run(plan_subquestions(llm, "anything"))
    assert plan.sub_questions == ["real question?"]


class TestFailLoud:
    def test_invalid_json_raises(self) -> None:
        llm = ScriptedLLM("not json")
        with pytest.raises(PlannerError, match="not valid JSON"):
            asyncio.run(plan_subquestions(llm, "anything"))

    def test_missing_key_raises(self) -> None:
        llm = ScriptedLLM('{"other_field": []}')
        with pytest.raises(PlannerError, match="no sub_questions"):
            asyncio.run(plan_subquestions(llm, "anything"))

    def test_empty_list_raises(self) -> None:
        llm = ScriptedLLM('{"sub_questions": []}')
        with pytest.raises(PlannerError, match="no sub_questions"):
            asyncio.run(plan_subquestions(llm, "anything"))

    def test_all_blank_subquestions_raises(self) -> None:
        llm = ScriptedLLM('{"sub_questions": ["", "   "]}')
        with pytest.raises(PlannerError, match="only empty"):
            asyncio.run(plan_subquestions(llm, "anything"))
