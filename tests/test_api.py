"""API tests. /query needs the DB pool from lifespan, so these skip without Postgres."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from anchorag.api.app import create_app
from anchorag.config import Settings
from anchorag.config.settings import get_settings
from anchorag.ingestion import db


@pytest.fixture(scope="module")
def client():
    url = Settings(_env_file=None).database_url

    async def probe() -> None:
        conn = await db.connect(url)
        await conn.close()

    try:
        asyncio.run(probe())
    except OSError:
        pytest.skip("Postgres not reachable — run `docker compose up -d`")

    # Warm-up would pull the real 2GB models into the test suite.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("WARM_MODELS_ON_STARTUP", "false")
        get_settings.cache_clear()
        try:
            with TestClient(create_app()) as test_client:
                yield test_client
        finally:
            get_settings.cache_clear()


def test_query_without_llm_key_fails_loud(client: TestClient, monkeypatch) -> None:
    # Force keyless settings regardless of the developer's .env
    import anchorag.api.app as app_module

    monkeypatch.setattr(
        app_module, "get_settings", lambda: Settings(_env_file=None, gemini_api_key=None)
    )
    response = client.post("/query", json={"query": "what is entropy?"})
    assert response.status_code == 503
    assert "No LLM configured" in response.json()["detail"]


def test_stats_reports_live_corpus_counts(client: TestClient) -> None:
    response = client.get("/stats")
    assert response.status_code == 200
    body = response.json()
    assert body["papers"] >= 0 and body["chunks"] >= 0


def test_query_validates_input(client: TestClient) -> None:
    assert client.post("/query", json={"query": ""}).status_code == 422
    assert client.post("/query", json={"query": "x", "k": 0}).status_code == 422


def test_llm_provider_failure_returns_clean_502_not_raw_500(
    client: TestClient, monkeypatch
) -> None:
    # Regression: an LLM timeout used to bubble up as an unhandled 500 with
    # a raw Python traceback instead of a clean, client-readable error.
    import httpx
    from openai import APITimeoutError

    import anchorag.api.app as app_module

    class FailingLLM:
        async def generate(self, prompt: str) -> str:
            raise APITimeoutError(httpx.Request("POST", "https://api.moonshot.ai/v1"))

    monkeypatch.setattr(app_module, "build_llm", lambda *a, **kw: FailingLLM())
    response = client.post("/query", json={"query": "what is entropy?", "mode": "naive"})
    assert response.status_code == 502
    assert "LLM provider request failed" in response.json()["detail"]


def test_stream_endpoint_emits_stages_tokens_and_verified_final(
    client: TestClient, monkeypatch
) -> None:
    import anchorag.api.app as app_module

    class StreamingLLM:
        async def generate(self, prompt: str) -> str:
            raise AssertionError("streaming path must use generate_stream")

        async def generate_stream(self, prompt: str):
            for piece in ("A test ", "answer. ", "[chunk:1]"):
                yield piece

    monkeypatch.setattr(app_module, "build_llm", lambda *a, **kw: StreamingLLM())
    with client.stream(
        "POST", "/query/stream", json={"query": "stream probe query", "mode": "naive", "k": 2}
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        body = "".join(response.iter_text())

    events = [
        (lines[0].removeprefix("event: "), lines[1].removeprefix("data: "))
        for block in body.strip().split("\n\n")
        if (lines := block.split("\n"))
    ]
    names = [name for name, _ in events]
    # Explicit mode: no routing stage; retrieval → generation → verification.
    assert names[0] == "stage" and '"retrieving"' in events[0][1]
    assert "retrieved" in names
    assert names.count("token") == 3
    assert names[-1] == "final"

    import json as json_

    final = json_.loads(events[-1][1])
    assert final["answer"] == "A test answer. [chunk:1]"
    assert final["mode"] == "naive"
    assert final["grounding"]["claims"]  # verification ran on the streamed text


def test_follow_up_with_history_is_condensed_before_retrieval(
    client: TestClient, monkeypatch
) -> None:
    import anchorag.api.app as app_module

    class RecordingLLM:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def generate(self, prompt: str) -> str:
            self.prompts.append(prompt)
            if "Standalone question:" in prompt:
                return "How is entanglement entropy defined for mixed states?"
            return "A grounded answer. [chunk:1]"

    llm = RecordingLLM()
    monkeypatch.setattr(app_module, "build_llm", lambda *a, **kw: llm)
    response = client.post(
        "/query",
        json={
            "query": "and for mixed states?",
            "mode": "naive",
            "k": 2,
            "history": [
                {"role": "user", "content": "What is entanglement entropy?"},
                {"role": "assistant", "content": "It measures entanglement for pure states."},
            ],
        },
    )
    assert response.status_code == 200
    # First LLM call condensed; the generation prompt then carries the
    # standalone question AND the fenced-off history section.
    assert "Standalone question:" in llm.prompts[0]
    generation_prompt = llm.prompts[-1]
    assert "How is entanglement entropy defined for mixed states?" in generation_prompt
    assert "for continuity only" in generation_prompt
    assert response.json()["cached"] is False


def test_repeated_query_is_served_from_response_cache(client: TestClient, monkeypatch) -> None:
    import anchorag.api.app as app_module

    calls = {"n": 0}

    class CountingLLM:
        async def generate(self, prompt: str) -> str:
            calls["n"] += 1
            return "A test answer. [chunk:1]"

    monkeypatch.setattr(app_module, "build_llm", lambda *a, **kw: CountingLLM())
    body = {"query": "response cache probe query", "mode": "naive", "k": 2}

    first = client.post("/query", json=body)
    assert first.status_code == 200
    assert first.json()["cached"] is False
    llm_calls_after_first = calls["n"]

    second = client.post("/query", json=body)
    assert second.status_code == 200
    assert second.json()["cached"] is True
    assert calls["n"] == llm_calls_after_first  # no new LLM work
    assert second.json()["answer"] == first.json()["answer"]
