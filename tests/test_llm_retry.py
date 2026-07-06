import asyncio

import pytest
from eval.llm_retry import RetryingLLM
from google.genai.errors import ServerError


class FlakyLLM:
    def __init__(self, fail_times: int, reply: str = "ok") -> None:
        self.calls = 0
        self._fail_times = fail_times
        self._reply = reply

    async def generate(self, prompt: str) -> str:
        self.calls += 1
        if self.calls <= self._fail_times:
            raise ServerError(503, {"error": {"message": "high demand"}})
        return self._reply


def test_succeeds_after_transient_failures() -> None:
    inner = FlakyLLM(fail_times=2)
    retrying = RetryingLLM(inner, delays=(0, 0, 0))
    result = asyncio.run(retrying.generate("hi"))
    assert result == "ok"
    assert inner.calls == 3


def test_first_try_succeeds_without_retry() -> None:
    inner = FlakyLLM(fail_times=0)
    retrying = RetryingLLM(inner, delays=(0, 0, 0))
    asyncio.run(retrying.generate("hi"))
    assert inner.calls == 1


def test_exhausting_all_retries_raises() -> None:
    inner = FlakyLLM(fail_times=10)
    retrying = RetryingLLM(inner, delays=(0, 0))
    with pytest.raises(ServerError):
        asyncio.run(retrying.generate("hi"))
    assert inner.calls == 3  # initial attempt + 2 retries
