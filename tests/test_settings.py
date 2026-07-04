from anchorag.config import Settings


def test_settings_defaults_match_docker_compose() -> None:
    settings = Settings(_env_file=None)
    assert settings.database_url == "postgresql://anchorag:anchorag@localhost:5432/anchorag"


def test_settings_read_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://other:pw@db:5432/other")
    settings = Settings(_env_file=None)
    assert settings.database_url == "postgresql://other:pw@db:5432/other"
