"""Provider clients behind one minimal protocol.

Provider choice (ADR-style note): generation cost is trivial here — the LLM
only runs at query time over already-retrieved chunks. Gemini's free tier is
the zero-config default for iteration/debugging; OpenAI (GPT) is used for the
final benchmark run and demo since citation-following behavior matters for
the grounding layer (Phase 4+) and is what `build_llm` prefers when
configured. In practice, Gemini's free tier caps at a very low per-day
request quota (as low as 20/day on some models), which made the Phase 7 eval
harness attempt switch to Moonshot's Kimi models (OpenAI-compatible API,
api.moonshot.ai) — same rationale, a different provider filling the same
role, kept as a fallback below OpenAI.
"""

import logging
from collections.abc import AsyncIterator
from typing import Protocol

log = logging.getLogger(__name__)

KIMI_BASE_URL = "https://api.moonshot.ai/v1"


class LLM(Protocol):
    async def generate(self, prompt: str) -> str: ...


async def stream_generate(llm: LLM, prompt: str) -> AsyncIterator[str]:
    """Yield answer text incrementally, falling back to one whole-answer
    chunk for providers without a generate_stream implementation."""
    inner = getattr(llm, "generate_stream", None)
    if inner is None:
        yield await llm.generate(prompt)
        return
    async for delta in inner(prompt):
        yield delta


class GeminiLLM:
    def __init__(self, api_key: str, model: str = "gemini-2.5-flash") -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model = model

    async def generate(self, prompt: str) -> str:
        response = await self._client.aio.models.generate_content(
            model=self._model, contents=prompt
        )
        text = response.text
        if not text:
            # Fail loud: an empty generation should never pass silently.
            raise RuntimeError(f"{self._model} returned an empty response")
        return text


class OpenAILLM:
    """OpenAI's Chat Completions API — the preferred provider when configured,
    since citation-following behavior matters most for the grounding layer."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-5.4-mini",
        timeout: float = 30.0,
    ) -> None:
        from openai import AsyncOpenAI

        self._client = AsyncOpenAI(api_key=api_key, timeout=timeout, max_retries=0)
        self._model = model

    async def generate(self, prompt: str) -> str:
        response = await self._client.chat.completions.create(
            model=self._model, messages=[{"role": "user", "content": prompt}]
        )
        text = response.choices[0].message.content
        if not text:
            raise RuntimeError(f"{self._model} returned an empty response")
        return text

    async def generate_stream(self, prompt: str) -> AsyncIterator[str]:
        stream = await self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        got_text = False
        async for event in stream:
            delta = event.choices[0].delta.content if event.choices else None
            if delta:
                got_text = True
                yield delta
        if not got_text:
            raise RuntimeError(f"{self._model} streamed an empty response")


class KimiLLM:
    """Moonshot's Kimi models via their OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        api_key: str,
        model: str = "kimi-k2.6",
        base_url: str = KIMI_BASE_URL,
        timeout: float = 30.0,
    ) -> None:
        from openai import AsyncOpenAI

        # Explicit timeout + max_retries=0: a hung request should surface
        # as a catchable error quickly (retryable in batch scripts,
        # fail-loud in the live API), not block for minutes — observed a
        # single call hang well past any configured timeout in practice,
        # which max_retries>0 (the SDK's own default) can compound by
        # retrying internally before ever raising to our code.
        self._client = AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0
        )
        self._model = model

    async def generate(self, prompt: str) -> str:
        response = await self._client.chat.completions.create(
            model=self._model, messages=[{"role": "user", "content": prompt}]
        )
        text = response.choices[0].message.content
        if not text:
            raise RuntimeError(f"{self._model} returned an empty response")
        return text


def build_llm(
    gemini_api_key: str | None,
    model: str,
    moonshot_api_key: str | None = None,
    moonshot_model: str = "kimi-k2.6",
    openai_api_key: str | None = None,
    openai_model: str = "gpt-5.4-mini",
) -> LLM:
    # OpenAI takes precedence when configured — most reliable citation-following
    # of the three providers tested in this repo. Moonshot/Kimi is next (used
    # for the Phase 7 eval harness attempt); Gemini remains the zero-config
    # free-tier default.
    if openai_api_key:
        return OpenAILLM(openai_api_key, openai_model)
    if moonshot_api_key:
        return KimiLLM(moonshot_api_key, moonshot_model)
    if gemini_api_key:
        return GeminiLLM(gemini_api_key, model)
    raise RuntimeError(
        "No LLM configured — set OPENAI_API_KEY, GEMINI_API_KEY, or "
        "MOONSHOT_API_KEY in .env (Gemini free tier is fine for development)"
    )
