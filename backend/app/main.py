from __future__ import annotations

"""FastAPI entrypoint for the HR semantic-cache demo.

Route groups in this module:
- Chat runtime: ``/chat`` and ``/chat/stream``
- Metrics/exports: ``/metrics/*`` and ``/export``
- Admin controls: ``/admin/*`` for cache, RAG, and workshop operations
- React host: ``/ui`` static SPA serving
"""

from contextlib import asynccontextmanager
import html
import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse

from .config import settings
from .logging_utils import configure_logging
from .models import (
    CacheAddEntryRequest,
    CacheAddEntryResult,
    CacheEntriesResponse,
    CacheOrigin,
    CacheSeedResult,
    CacheInitRequest,
    CacheStatusView,
    CacheThresholdUpdate,
    CacheThresholdView,
    ChatResponse,
    DemoRequest,
    ExportFormat,
    LiveWritebackPolicyView,
    RagConfigUpdate,
    RagReindexResult,
    RagStatusView,
    SimilarityModelsResponse,
    SimilarityRequest,
    SimilarityResult,
    SessionCreateResponse,
    WorkshopResetResult,
)
from .service import DemoService

configure_logging(settings.log_level)
logger = logging.getLogger(__name__)

service = DemoService()

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
FRONTEND_INDEX = FRONTEND_DIST / "index.html"
WORKSHOP_DOCS: dict[str, tuple[str, Path]] = {
    "index": ("Workshop Index", REPO_ROOT / "WORKSHOP.md"),
    "part-1": ("Part 1: Introduction", REPO_ROOT / "hands-on-lab" / "part-1-introduction.md"),
    "part-2": ("Part 2: Understanding the Problem", REPO_ROOT / "hands-on-lab" / "part-2-understanding-the-problem.md"),
    "part-3": ("Part 3: The Solution", REPO_ROOT / "hands-on-lab" / "part-3-the-solution.md"),
    "part-4": ("Part 4: Testing the Demo", REPO_ROOT / "hands-on-lab" / "part-4-testing-the-demo.md"),
    "demo-queries": ("Demo Queries", REPO_ROOT / "hands-on-lab" / "demo-queries.md"),
}


@asynccontextmanager
async def lifespan(_: FastAPI):
    seed = service.ensure_curated_cache_seeded()
    logger.info(
        "startup_curated_seed inserted=%s attempted=%s skipped=%s",
        seed.inserted,
        seed.prompts_seeded,
        seed.skipped,
    )
    rag = service.get_rag_status()
    if rag.enabled:
        reindex = service.reindex_rag()
        logger.info(
            "startup_rag_enabled enabled=%s backend=%s indexed_chunks=%s source_path=%s",
            rag.enabled,
            reindex.backend,
            reindex.indexed_chunks,
            reindex.source_path,
        )
    yield


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    # Student-first workshop flow: launch the live app first.
    return RedirectResponse(url="/ui", status_code=307)


@app.get("/ui", include_in_schema=False, response_model=None)
def ui_index() -> Response:
    if FRONTEND_INDEX.exists():
        return FileResponse(FRONTEND_INDEX)
    raise HTTPException(status_code=503, detail="Frontend build not found. Build frontend/dist before serving /ui.")


@app.get("/ui/{asset_path:path}", include_in_schema=False, response_model=None)
def ui_assets(asset_path: str) -> Response:
    if not FRONTEND_INDEX.exists():
        raise HTTPException(status_code=503, detail="Frontend build not found. Build frontend/dist before serving /ui.")

    target = (FRONTEND_DIST / asset_path).resolve()
    try:
        target.relative_to(FRONTEND_DIST.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Not found") from exc

    if target.exists() and target.is_file():
        return FileResponse(target)

    # SPA fallback for client-side routes under /ui/*
    if "." not in asset_path:
        return FileResponse(FRONTEND_INDEX)
    raise HTTPException(status_code=404, detail="Not found")


@app.get("/health")
def health() -> dict[str, str]:
    logger.debug("health_check")
    return {"status": "ok"}


@app.get("/workshop", include_in_schema=False, response_model=None)
def workshop_home() -> HTMLResponse:
    items = []
    for doc_id, (title, _) in WORKSHOP_DOCS.items():
        # Use relative links so this works both standalone and behind the Hub proxy.
        items.append(f"<li><a href='./workshop/{doc_id}' style='color:#c7ddff'>{html.escape(title)}</a></li>")
    return HTMLResponse(
        content=(
            "<html><head><title>Workshop Guide</title></head>"
            "<body style='font-family: ui-sans-serif, system-ui; background:#0b1630; color:#e9f1ff; margin:0;'>"
            "<div style='padding:24px; max-width:960px; margin:0 auto;'>"
            "<h2 style='margin-top:0'>HR Semantic Cache Workshop Guide</h2>"
            "<p style='opacity:0.9'>Step 1: run the app and observe baseline behavior. Step 2: implement cache TODOs and retest.</p>"
            "<p><a href='./ui' style='display:inline-block; background:#19407a; color:#e9f1ff; text-decoration:none; padding:10px 14px; border-radius:8px; margin-right:8px;'>Open Running App (Step 1)</a>"
            "<a href='./workshop/part-3' style='display:inline-block; background:#235b31; color:#e9f1ff; text-decoration:none; padding:10px 14px; border-radius:8px;'>Go To Build Tasks (Step 2)</a></p>"
            f"<ul style='line-height:1.9'>{''.join(items)}</ul>"
            "</div></body></html>"
        )
    )


@app.get("/workshop/{doc_id}", include_in_schema=False, response_model=None)
def workshop_doc(doc_id: str) -> HTMLResponse:
    entry = WORKSHOP_DOCS.get(doc_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Workshop doc not found")
    title, path = entry
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Workshop doc missing: {path.name}")
    content = html.escape(path.read_text(encoding="utf-8"))
    return HTMLResponse(
        content=(
            "<html><head>"
            f"<title>{html.escape(title)}</title>"
            "</head><body style='font-family: ui-monospace, Menlo, monospace; background:#0b1630; color:#e9f1ff; margin:0;'>"
            "<div style='padding:20px; max-width:1100px; margin:0 auto;'>"
            "<a href='../workshop' style='color:#c7ddff; text-decoration:none'>&larr; Workshop Home</a>"
            "<span style='opacity:0.6; margin:0 8px;'>|</span>"
            "<a href='../ui' style='color:#c7ddff; text-decoration:none'>Open Demo App</a>"
            f"<h2 style='margin:12px 0'>{html.escape(title)}</h2>"
            "<pre style='white-space:pre-wrap; line-height:1.45; background:#0f2246; border:1px solid #2a4d80; border-radius:10px; padding:16px;'>"
            f"{content}"
            "</pre></div></body></html>"
        )
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: DemoRequest) -> ChatResponse:
    logger.info(
        "chat_request user_id=%s session_id=%s cache_enabled=%s cache_scope=%s",
        req.user_id,
        req.session_id,
        req.cache_enabled,
        req.cache_scope.value,
    )
    try:
        return service.chat(req)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/chat/stream", response_model=None)
async def chat_stream(req: DemoRequest) -> StreamingResponse:
    logger.info(
        "chat_stream_request user_id=%s session_id=%s cache_enabled=%s cache_scope=%s",
        req.user_id,
        req.session_id,
        req.cache_enabled,
        req.cache_scope.value,
    )

    async def event_generator():
        async for event in service.astream(req):
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/session/new", response_model=SessionCreateResponse)
def new_session() -> SessionCreateResponse:
    session = service.new_session()
    logger.info("session_created user_id=%s session_id=%s", session.user_id, session.session_id)
    return session


@app.get("/metrics/session/{session_id}")
def session_metrics(session_id: str) -> dict:
    logger.debug("session_metrics session_id=%s", session_id)
    return service.telemetry.session_metrics(session_id).model_dump()


@app.get("/metrics/cumulative")
def cumulative_metrics() -> dict:
    logger.debug("cumulative_metrics")
    return service.telemetry.cumulative_metrics().model_dump()


@app.get("/export")
def export(format: ExportFormat = Query(default=ExportFormat.JSON)):
    logger.debug("export format=%s", format.value)
    if format == ExportFormat.CSV:
        return PlainTextResponse(service.telemetry.export_csv_text(), media_type="text/csv")
    return service.telemetry.export_json()


@app.post("/admin/cache/seed-faq", response_model=CacheSeedResult)
def seed_cache_from_faq() -> CacheSeedResult:
    result = service.seed_cache_from_faq()
    logger.info("seed_cache_from_faq inserted=%s total_faq_entries=%s", result.inserted, result.total_faq_entries)
    return result


@app.get("/admin/faqs")
def list_faqs(limit: int = Query(default=200, ge=1, le=1000)) -> list[dict]:
    rows = service.faq.list_entries()
    return rows[:limit]


@app.get("/admin/cache/status", response_model=CacheStatusView)
def cache_status() -> CacheStatusView:
    return service.cache_status()


@app.post("/admin/cache/init", response_model=CacheStatusView)
def cache_init(req: CacheInitRequest) -> CacheStatusView:
    try:
        return service.init_cache(
            similarity_threshold=req.similarity_threshold,
            enable_live_writeback=req.enable_live_writeback,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/admin/cache/add-entry", response_model=CacheAddEntryResult)
def cache_add_entry(req: CacheAddEntryRequest) -> CacheAddEntryResult:
    try:
        return service.add_programmatic_cache_entry(
            query=req.query,
            response=req.response,
            ttl_seconds=req.ttl_seconds,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/admin/cache-threshold", response_model=CacheThresholdView)
def get_cache_threshold() -> CacheThresholdView:
    return CacheThresholdView(similarity_threshold=service.get_cache_threshold())


@app.post("/admin/cache-threshold", response_model=CacheThresholdView)
def set_cache_threshold(req: CacheThresholdUpdate) -> CacheThresholdView:
    value = service.set_cache_threshold(req.similarity_threshold)
    return CacheThresholdView(similarity_threshold=value)


@app.post("/admin/cache/similarity", response_model=SimilarityResult)
def cache_similarity(req: SimilarityRequest) -> SimilarityResult:
    return service.semantic_similarity(
        phrase_a=req.phrase_a,
        phrase_b=req.phrase_b,
        embedding_model=req.embedding_model,
    )


@app.get("/admin/cache/similarity/models", response_model=SimilarityModelsResponse)
def cache_similarity_models() -> SimilarityModelsResponse:
    return service.similarity_models()


@app.get("/admin/cache/live-writeback", response_model=LiveWritebackPolicyView)
def get_live_writeback_policy() -> LiveWritebackPolicyView:
    return service.get_live_writeback_policy()


@app.post("/admin/cache/live-writeback", response_model=LiveWritebackPolicyView)
def set_live_writeback_policy(req: LiveWritebackPolicyView) -> LiveWritebackPolicyView:
    return service.set_live_writeback_policy(req.enabled)


@app.get("/admin/cache/entries", response_model=CacheEntriesResponse)
def list_cache_entries(
    limit: int = Query(default=100, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    origin: CacheOrigin | None = Query(default=None),
    user_id: str | None = Query(default=None),
) -> CacheEntriesResponse:
    return service.get_cache_entries(
        limit=limit,
        offset=offset,
        origin=origin.value if origin else None,
        user_id=user_id,
    )


@app.get("/admin/rag/status", response_model=RagStatusView)
def rag_status() -> RagStatusView:
    return service.get_rag_status()


@app.post("/admin/rag/reindex", response_model=RagReindexResult)
def rag_reindex() -> RagReindexResult:
    return service.reindex_rag()


@app.post("/admin/rag/config", response_model=RagStatusView)
def rag_config(req: RagConfigUpdate) -> RagStatusView:
    return service.set_rag_enabled(req.enabled)


@app.post("/admin/workshop/reset", response_model=WorkshopResetResult)
def workshop_reset(reseed: bool = Query(default=False)) -> WorkshopResetResult:
    return service.reset_workshop_state(reseed=reseed)


@app.get("/admin/hr-policies", response_model=None)
def admin_hr_policies() -> Response:
    source = Path(settings.hr_policies_path)
    if not source.exists():
        raise HTTPException(status_code=404, detail=f"HR policy file not found: {source}")
    content = source.read_text(encoding="utf-8")
    escaped = html.escape(content)
    return HTMLResponse(
        content=(
            "<html><head><title>HR Policies</title></head>"
            "<body style='font-family: ui-monospace, Menlo, monospace; background:#0b1630; color:#e9f1ff; margin:0;'>"
            "<div style='padding:20px; max-width:1100px; margin:0 auto;'>"
            "<h2 style='margin-top:0'>HR Policies (Markdown Source)</h2>"
            "<pre style='white-space:pre-wrap; line-height:1.45; background:#0f2246; border:1px solid #2a4d80; border-radius:10px; padding:16px;'>"
            f"{escaped}"
            "</pre></div></body></html>"
        )
    )
