"""FastAPI surface: /ingest, /ask, /graph/neighbors, /eval/run.

The engine is created once per process from environment config and shared via
``app.state``. ``create_app`` accepts an engine override so tests can inject
an engine built on fakes in a temp directory.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request

from graphrag_knowledge_engine import __version__
from graphrag_knowledge_engine.config import config_from_env
from graphrag_knowledge_engine.engine import Engine, create_engine
from graphrag_knowledge_engine.evals.runner import run_eval
from graphrag_knowledge_engine.models import (
    AskResponse,
    EvalReport,
    EvalRunRequest,
    IngestRequest,
    IngestResponse,
    NeighborsResponse,
    RetrievalMode,
)


def create_app(engine: Engine | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.engine = engine or create_engine(config_from_env())
        yield
        app.state.engine.close()

    app = FastAPI(
        title="GraphRAG Knowledge Engine",
        version=__version__,
        description="Hybrid RAG: dense + BM25 + knowledge graph, fused with RRF.",
        lifespan=lifespan,
    )

    def get_engine(request: Request) -> Engine:
        eng: Engine = request.app.state.engine
        return eng

    EngineDep = Annotated[Engine, Depends(get_engine)]

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(payload: IngestRequest, eng: EngineDep) -> IngestResponse:
        path = Path(payload.path)
        try:
            return eng.ingest_path(path, strategy=payload.strategy)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/ask", response_model=AskResponse)
    def ask(
        eng: EngineDep,
        q: Annotated[str, Query(min_length=1, description="The question to answer")],
        mode: Annotated[RetrievalMode, Query(description="Retrieval mode")] = "hybrid_graph",
    ) -> AskResponse:
        return eng.ask(q, mode=mode)

    @app.get("/graph/neighbors", response_model=NeighborsResponse)
    def neighbors(
        eng: EngineDep,
        entity: Annotated[str, Query(min_length=1)],
        depth: Annotated[int, Query(ge=1, le=3)] = 1,
    ) -> NeighborsResponse:
        return eng.neighbors(entity, depth=depth)

    @app.post("/eval/run", response_model=EvalReport)
    def eval_run(payload: EvalRunRequest, eng: EngineDep) -> EvalReport:
        corpus_dir = Path(payload.corpus_dir)
        gold_path = Path(payload.gold_path)
        if not corpus_dir.is_dir() or not gold_path.is_file():
            raise HTTPException(status_code=404, detail="corpus_dir or gold_path not found")
        return run_eval(corpus_dir, gold_path, k=payload.k, base_config=eng.config)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    return app


app = create_app()
