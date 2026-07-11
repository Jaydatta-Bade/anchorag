"""Unit tests for follow-up condensation."""

import asyncio

from anchorag.retrieval.condense import (
    MAX_HISTORY_TURNS,
    ChatTurn,
    condense_query,
    format_history,
)


class FakeLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


HISTORY = [
    ChatTurn("user", "What is entanglement entropy?"),
    ChatTurn("assistant", "It measures entanglement for pure states."),
]


def test_condense_returns_rewritten_question_and_prompts_with_history() -> None:
    llm = FakeLLM('"How is entanglement entropy defined for mixed states?"')
    result = asyncio.run(condense_query(llm, HISTORY, "and for mixed states?"))
    assert result == "How is entanglement entropy defined for mixed states?"  # quotes stripped
    assert "USER: What is entanglement entropy?" in llm.prompts[0]
    assert "and for mixed states?" in llm.prompts[0]


def test_condense_empty_output_degrades_to_raw_question() -> None:
    llm = FakeLLM("   ")
    result = asyncio.run(condense_query(llm, HISTORY, "and for mixed states?"))
    assert result == "and for mixed states?"


def test_format_history_caps_turns_and_length() -> None:
    long_history = [ChatTurn("user", "x" * 5000)] + [
        ChatTurn("user", f"turn {i}") for i in range(20)
    ]
    text = format_history(long_history)
    lines = text.split("\n")
    assert len(lines) == MAX_HISTORY_TURNS
    assert "x" * 5000 not in text  # oversized turn truncated (and evicted by window)
    assert lines[-1] == "USER: turn 19"
