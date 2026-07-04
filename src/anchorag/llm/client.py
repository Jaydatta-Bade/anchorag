"""Provider clients behind one minimal protocol.

Provider choice (ADR-style note): generation cost is trivial here — the LLM
only runs at query time over already-retrieved chunks. Gemini's free tier is
the default for iteration/debugging; the final benchmark run and demo should
use Claude or GPT (set via settings) since citation-following behavior
matters for the grounding layer (Phase 4+).
"""

import logging
from typing import Protocol

log = logging.getLogger(__name__)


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


def build_llm(gemini_api_key: str | None, model: str) -> LLM:
    if gemini_api_key:
        return GeminiLLM(gemini_api_key, model)
    raise RuntimeError(
        "No LLM configured — set GEMINI_API_KEY in .env (free tier is fine for development)"
    )
