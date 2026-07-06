"""API tests. /query needs the DB pool from lifespan, so these skip without Postgres."""

import asyncio

import pytest
from fastapi.testclient import TestClient

from anchorag.api.app import create_app
from anchorag.config import Settings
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

    with TestClient(create_app()) as test_client:
        yield test_client


def test_query_without_llm_key_fails_loud(client: TestClient, monkeypatch) -> None:
    # Force keyless settings regardless of the developer's .env
    import anchorag.api.app as app_module

    monkeypatch.setattr(
        app_module, "get_settings", lambda: Settings(_env_file=None, gemini_api_key=None)
    )
    response = client.post("/query", json={"query": "what is entropy?"})
    assert response.status_code == 503
    assert "No LLM configured" in response.json()["detail"]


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
