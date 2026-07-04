from fastapi import FastAPI

from anchorag import __version__


def create_app() -> FastAPI:
    app = FastAPI(title="AnchorAG", version=__version__)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    return app


app = create_app()
