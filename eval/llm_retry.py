"""Retry wrapper for LLM calls in eval/batch scripts.

Batch jobs (golden dataset generation, benchmark runs) make dozens to
hundreds of sequential LLM calls, so a transient provider error shouldn't
abort the whole run. Deliberately NOT applied to the shared
anchorag.llm.client used by the live query API — a live query should fail
loud immediately, not retry silently while a user waits.

Root cause behind the "hangs" observed in practice (ADR-style note):
Moonshot's API caps concurrency at 3 requests per organization. Calls
killed mid-flight during earlier debugging (via kill -9, which doesn't
cleanly close the TCP connection) appear to have counted against that
budget until the server-side connection timed out on its own, making
later, unrelated calls hang or 429 with "max organization concurrency"
for no apparent reason. The batch scripts now bound their own concurrency
(see DEFAULT_CONCURRENCY in generate_dataset.py / run_benchmarks.py) below
that limit; RateLimitError is retried here as a safety net for the rare
race, not as the primary fix.

Delays kept short (not exponential-to-minutes): Kimi calls that succeed
typically resolve in 5-30s, and calls that hang do so indefinitely rather
than merely slowly, so a short per-attempt timeout (see KimiLLM) plus quick
retries clears a bad connection faster than a long backoff would.
"""

import asyncio
import logging

from google.genai.errors import ServerError
from openai import APITimeoutError, RateLimitError

from anchorag.llm.client import LLM

log = logging.getLogger(__name__)

RETRY_DELAYS_S = (3, 8, 15)
RETRYABLE_ERRORS = (ServerError, APITimeoutError, RateLimitError)


class RetryingLLM:
    def __init__(self, inner: LLM, delays: tuple[int, ...] = RETRY_DELAYS_S) -> None:
        self._inner = inner
        self._delays = delays

    async def generate(self, prompt: str) -> str:
        for attempt, delay in enumerate((*self._delays, None)):
            try:
                return await self._inner.generate(prompt)
            except RETRYABLE_ERRORS:
                if delay is None:
                    raise
                log.warning("LLM call failed (attempt %d), retrying in %ds", attempt + 1, delay)
                await asyncio.sleep(delay)
        raise AssertionError("unreachable")  # loop always returns or raises
