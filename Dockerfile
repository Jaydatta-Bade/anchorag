# syntax=docker/dockerfile:1
# AnchorAG's MCP retrieval server, CPU-only, with its models baked in.
#
# The defaults are the benchmarked models (~4.5GB). For a small CPU image:
#   docker build \
#     --build-arg EMBEDDING_MODEL=BAAI/bge-small-en-v1.5 --build-arg EMBEDDING_DIM=384 \
#     --build-arg RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L6-v2 -t anchorag-mcp .

FROM ghcr.io/astral-sh/uv:0.12.5 AS uv

FROM python:3.12.13-slim-trixie AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app
# Dependencies first, so code changes reuse this layer. On Linux the lockfile
# resolves torch from the CPU-only index (pyproject.toml).
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-editable

FROM python:3.12.13-slim-trixie AS runtime
ARG EMBEDDING_MODEL=BAAI/bge-m3
ARG EMBEDDING_DIM=1024
ARG RERANKER_MODEL=BAAI/bge-reranker-v2-m3
RUN apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip uninstall -y pip \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin anchorag
WORKDIR /app
COPY --from=build /app/.venv ./.venv
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/models \
    EMBEDDING_MODEL=${EMBEDDING_MODEL} \
    EMBEDDING_DIM=${EMBEDDING_DIM} \
    RERANKER_MODEL=${RERANKER_MODEL}
# Download at build time, and load both once so a model that does not match
# EMBEDDING_DIM fails the build rather than the first search.
RUN mkdir -p "$HF_HOME" && chown anchorag "$HF_HOME"
USER anchorag
RUN python -c "from anchorag.config import get_settings as g; \
from anchorag.ingestion.embedder import SentenceEmbedder; \
from anchorag.retrieval.reranker import CrossEncoderReranker; s = g(); \
SentenceEmbedder(s.embedding_model, s.embedding_dim).embed_texts(['warmup']); \
CrossEncoderReranker(s.reranker_model).score('warmup', ['warmup'])"
# No network at run time: the models are in the image. Inside the container
# the server listens on all interfaces; publish the port on 127.0.0.1 only,
# since the MCP server has no authentication of its own.
ENV HF_HUB_OFFLINE=1 \
    MCP_HOST=0.0.0.0
EXPOSE 8120
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8120/health', timeout=2)"]
CMD ["python", "-m", "anchorag.mcp_server"]
