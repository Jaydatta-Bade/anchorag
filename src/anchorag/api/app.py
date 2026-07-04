import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from anchorag import __version__
from anchorag.config import get_settings
from anchorag.ingestion import db
from anchorag.ingestion.embedder import BgeM3Embedder
from anchorag.llm import build_llm
from anchorag.retrieval.naive import NaiveRag

log = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)


class ChunkResponse(BaseModel):
    chunk_id: int
    paper_id: int
    chunk_index: int
    text: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    mode: str
    chunks: list[ChunkResponse]
    retrieval_ms: float
    generation_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    app.state.pool = await db.create_pool(settings.database_url)
    # Embedder is lazy — the 2GB model loads on the first query, not at boot.
    app.state.embedder = BgeM3Embedder()
    yield
    await app.state.pool.close()


def create_app() -> FastAPI:
    app = FastAPI(title="AnchorAG", version=__version__, lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.post("/query")
    async def query(request: QueryRequest) -> QueryResponse:
        settings = get_settings()
        try:
            llm = build_llm(settings.gemini_api_key, settings.generation_model)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        rag = NaiveRag(app.state.embedder, llm)
        async with app.state.pool.acquire() as conn:
            result = await rag.answer(conn, request.query, k=request.k)
        return QueryResponse(
            answer=result.answer,
            mode=result.mode,
            chunks=[
                ChunkResponse(
                    chunk_id=c.chunk_id,
                    paper_id=c.paper_id,
                    chunk_index=c.chunk_index,
                    text=c.text,
                    score=c.score,
                )
                for c in result.chunks
            ],
            retrieval_ms=result.retrieval_ms,
            generation_ms=result.generation_ms,
        )

    return app


app = create_app()
