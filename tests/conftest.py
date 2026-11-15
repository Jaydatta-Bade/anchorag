import asyncio

import pytest

from anchorag.config import Settings
from anchorag.ingestion import db


@pytest.fixture(scope="module")
def database_url() -> str:
    """The docker-compose Postgres, or skip when it isn't running.

    Modules that predate this fixture define their own copy, which wins.
    """
    url = Settings(_env_file=None).database_url

    async def probe() -> None:
        conn = await db.connect(url)
        await conn.close()

    try:
        asyncio.run(probe())
    except OSError:
        pytest.skip("Postgres not reachable — run `docker compose up -d`")
    return url
