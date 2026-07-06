import asyncio

from eval.golden_dataset.generate_dataset import _ask_question
from google.genai.errors import ServerError


class ScriptedLLM:
    def __init__(self, reply: str | None = None, raises: Exception | None = None) -> None:
        self._reply = reply
        self._raises = raises

    async def generate(self, prompt: str) -> str:
        if self._raises is not None:
            raise self._raises
        return self._reply


def test_valid_json_returns_question() -> None:
    llm = ScriptedLLM(reply='{"question": "What is entropy?"}')
    question = asyncio.run(_ask_question(llm, "prompt"))
    assert question == "What is entropy?"


def test_bad_json_returns_none_not_raises() -> None:
    llm = ScriptedLLM(reply="not json at all")
    assert asyncio.run(_ask_question(llm, "prompt")) is None


def test_retries_exhausted_returns_none_not_raises() -> None:
    # Regression: one chunk that never got a response used to crash the
    # entire 50-query batch generation instead of being skipped.
    llm = ScriptedLLM(raises=ServerError(503, {"error": {"message": "high demand"}}))
    assert asyncio.run(_ask_question(llm, "prompt")) is None
