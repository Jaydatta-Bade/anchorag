"""Provider clients behind one minimal protocol.

Provider choice (ADR-style note): generation cost is trivial here — the LLM
only runs at query time over already-retrieved chunks. Gemini's free tier is
the default for iteration/debugging; the final benchmark run and demo should
use Claude or GPT (set via settings) since citation-following behavior
matters for the grounding layer (Phase 4+). In practice, Gemini's free tier
caps at a very low per-day request quota (as low as 20/day on some models),
which made the Phase 7 eval harness switch to Moonshot's Kimi models
(OpenAI-compatible API, api.moonshot.ai) for that run — same rationale as
the Claude/GPT note, a different provider filling the same role.
"""

import logging
from typing import Protocol

log = logging.getLogger(__name__)

KIMI_BASE_URL = "https://api.moonshot.ai/v1"


class LLM(Protocol):
    async def generate(self, prompt: str) -> str: ...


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


class KimiLLM:
    """Moonshot's Kimi models via their OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        api_key: str,
        model: str = "kimi-k2.6",
        base_url: str = KIMI_BASE_URL,
        timeout: float = 60.0,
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
) -> LLM:
    # Moonshot/Kimi takes precedence when configured — it's what the
    # Phase 7 eval harness runs against; Gemini remains the zero-config default.
    if moonshot_api_key:
        return KimiLLM(moonshot_api_key, moonshot_model)
    if gemini_api_key:
        return GeminiLLM(gemini_api_key, model)
    raise RuntimeError(
        "No LLM configured — set GEMINI_API_KEY or MOONSHOT_API_KEY in .env "
        "(Gemini free tier is fine for development)"
    )
