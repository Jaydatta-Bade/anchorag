from anchorag.config import Settings


def test_settings_defaults_match_docker_compose() -> None:
    settings = Settings(_env_file=None)
    assert settings.database_url == "postgresql://anchorag:anchorag@localhost:5432/anchorag"


def test_settings_read_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://other:pw@db:5432/other")
    settings = Settings(_env_file=None)
    assert settings.database_url == "postgresql://other:pw@db:5432/other"


def test_mcp_allowed_collections_parse_from_comma_list(monkeypatch) -> None:
    monkeypatch.setenv("MCP_ALLOWED_COLLECTIONS", " vendorgate-policies, handbook ,")
    settings = Settings(_env_file=None)
    assert settings.mcp_allowed_collections == {"vendorgate-policies", "handbook"}


def test_mcp_exposes_no_collection_by_default() -> None:
    assert Settings(_env_file=None).mcp_allowed_collections == frozenset()


def test_retrieval_models_default_to_the_benchmarked_pair() -> None:
    settings = Settings(_env_file=None)
    assert (settings.embedding_model, settings.embedding_dim) == ("BAAI/bge-m3", 1024)
    assert settings.reranker_model == "BAAI/bge-reranker-v2-m3"


def test_retrieval_models_read_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setenv("EMBEDDING_DIM", "384")
    monkeypatch.setenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")
    settings = Settings(_env_file=None)
    assert (settings.embedding_model, settings.embedding_dim) == ("BAAI/bge-small-en-v1.5", 384)
    assert settings.reranker_model == "cross-encoder/ms-marco-MiniLM-L6-v2"
