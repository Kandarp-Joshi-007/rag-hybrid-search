"""FastAPI application.

Routers stay thin: validate input, call RAGService, shape output. Heavy objects
(models, Qdrant client) are built once in the lifespan and injected with Depends.
The pipeline is synchronous CPU/IO work (ONNX models, Qdrant client), so async
routes push it to a worker thread instead of blocking the event loop.
"""

# NOTE: no `from __future__ import annotations` here: FastAPI resolves the
# Annotated[...] dependency aliases defined inside create_app() at runtime.

import json
import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from rag.api.schemas import (
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SearchRequest,
    SourceOut,
    sources_out,
)
from rag.config import Settings, get_settings
from rag.factory import Components, build_components, build_service
from rag.ingest.chunking import make_chunker
from rag.ingest.loaders import iter_documents
from rag.ingest.pipeline import ingest, load_acl
from rag.llm.base import LLMError
from rag.service import QueryOptions, RAGService
from rag.store import SearchFilter

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"


def create_app(
    settings: Settings | None = None,
    components: Components | None = None,
    service: RAGService | None = None,
) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        comps = components or await run_in_threadpool(build_components, settings)
        comps.store.ensure_collection(comps.dense.dim)
        app.state.components = comps
        app.state.service = service or await run_in_threadpool(build_service, settings, comps)
        yield
        app.state.service.tracer.flush()

    app = FastAPI(title="RAG Hybrid Search", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", "X-User-Groups"],
    )

    # ---- dependencies ------------------------------------------------------------------
    def get_service(request: Request) -> RAGService:
        return request.app.state.service

    def require_api_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        expected = settings.api_key
        if expected and not (x_api_key and secrets.compare_digest(x_api_key, expected)):
            raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")

    def user_groups(
        x_user_groups: Annotated[str | None, Header()] = None,
    ) -> tuple[str, ...] | None:
        # Demo only: in production these come from a verified JWT, never a raw header.
        if x_user_groups is None:
            return None
        return tuple(g.strip() for g in x_user_groups.split(",") if g.strip())

    Svc = Annotated[RAGService, Depends(get_service)]
    Groups = Annotated[tuple[str, ...] | None, Depends(user_groups)]

    def make_filter(sections: list[str], groups: tuple[str, ...] | None) -> SearchFilter | None:
        if not sections and groups is None:
            return None
        return SearchFilter(sections=tuple(sections), user_groups=groups)

    # ---- routes --------------------------------------------------------------------------
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/health", response_model=HealthResponse)
    async def health(svc: Svc) -> HealthResponse:
        points = await run_in_threadpool(svc.retriever.store.count)
        return HealthResponse(
            status="ok",
            collection=settings.collection,
            points=points,
            llm_provider=svc.llm.provider,
            llm_model=svc.llm.model,
            retrieval_mode=settings.retrieval_mode,
            verifier=settings.verifier,
        )

    @app.post("/search", response_model=list[SourceOut], dependencies=[Depends(require_api_key)])
    async def search(req: SearchRequest, svc: Svc, groups: Groups) -> list[SourceOut]:
        opts = QueryOptions(mode=req.mode, top_k=req.top_k, flt=make_filter(req.sections, groups))
        chunks, _ = await run_in_threadpool(svc.retrieve, req.query, opts)
        return sources_out(chunks)

    @app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_api_key)])
    async def query(req: QueryRequest, svc: Svc, groups: Groups) -> QueryResponse:
        opts = QueryOptions(
            mode=req.mode, top_k=req.top_k, flt=make_filter(req.sections, groups), verify=req.verify
        )
        try:
            answer = await run_in_threadpool(svc.answer, req.question, opts)
        except LLMError as e:
            raise HTTPException(status_code=502, detail=str(e)) from e
        return QueryResponse.from_answer(answer)

    @app.post("/query/stream", dependencies=[Depends(require_api_key)])
    async def query_stream(req: QueryRequest, svc: Svc, groups: Groups) -> EventSourceResponse:
        opts = QueryOptions(
            mode=req.mode, top_k=req.top_k, flt=make_filter(req.sections, groups), verify=req.verify
        )

        async def events() -> AsyncIterator[dict]:
            try:
                async for ev in iterate_in_threadpool(svc.stream(req.question, opts)):
                    if ev["type"] == "final":
                        payload = QueryResponse.from_answer(ev["answer"], include_text=False)
                        yield {"event": "final", "data": payload.model_dump_json()}
                    else:
                        yield {"event": ev["type"], "data": json.dumps(ev)}
            except LLMError as e:
                yield {"event": "error", "data": json.dumps({"detail": str(e)})}

        return EventSourceResponse(events())

    @app.post("/ingest", response_model=IngestResponse, dependencies=[Depends(require_api_key)])
    async def run_ingest(request: Request, svc: Svc) -> IngestResponse:
        comps: Components = request.app.state.components

        def _run() -> IngestResponse:
            report = ingest(
                iter_documents(settings.corpus_dir, settings.url_prefix),
                make_chunker(
                    settings.chunker, settings.chunk_max_words, settings.chunk_overlap_words
                ),
                comps.dense,
                comps.sparse,
                comps.store,
                acl=load_acl(settings.acl_rules_file),
            )
            svc.cache.clear()
            return IngestResponse(**report.__dict__)

        return await run_in_threadpool(_run)

    return app


def app_factory() -> FastAPI:  # for `uvicorn rag.api.app:app_factory --factory`
    logging.basicConfig(level=logging.INFO)
    return create_app()
