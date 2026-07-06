import asyncio

import httpx
import pytest
from eval.llm_retry import RetryingLLM
from google.genai.errors import ServerError
from openai import APITimeoutError, RateLimitError


class FlakyLLM:
    def __init__(self, fail_times: int, reply: str = "ok", error: str = "server") -> None:
        self.calls = 0
        self._fail_times = fail_times
        self._reply = reply
        self._error = error

    async def generate(self, prompt: str) -> str:
        self.calls += 1
        if self.calls <= self._fail_times:
            if self._error == "timeout":
                raise APITimeoutError(httpx.Request("POST", "https://api.moonshot.ai/v1"))
            if self._error == "rate_limit":
                response = httpx.Response(
                    429, request=httpx.Request("POST", "https://api.moonshot.ai/v1")
                )
                raise RateLimitError("max organization concurrency", response=response, body=None)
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


def test_timeout_errors_are_also_retried() -> None:
    inner = FlakyLLM(fail_times=2, error="timeout")
    retrying = RetryingLLM(inner, delays=(0, 0, 0))
    result = asyncio.run(retrying.generate("hi"))
    assert result == "ok"
    assert inner.calls == 3


def test_rate_limit_errors_are_also_retried() -> None:
    inner = FlakyLLM(fail_times=2, error="rate_limit")
    retrying = RetryingLLM(inner, delays=(0, 0, 0))
    result = asyncio.run(retrying.generate("hi"))
    assert result == "ok"
    assert inner.calls == 3
