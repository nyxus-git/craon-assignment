"""FastAPI application: ingest, chat, approvals, media serving."""

from __future__ import annotations

import re
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .agent import AgentState, build_graph, resume_approval, run_turn, to_citations
from .config import Settings, get_settings
from .db import Store
from .ingest import AUDIO_EXT, IMAGE_EXT, VIDEO_EXT, Ingestor
from .models import (
    ApprovalDecision,
    ChatRequest,
    ChatResponse,
    Citation,
    MediaItem,
    PendingApproval,
)
from .providers import build_provider, embedder_name


class Runtime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = Store(settings)
        self.provider = build_provider(settings)
        self.ingestor = Ingestor(settings, self.store, self.provider)
        self.graph = build_graph(self.store, self.provider, settings)
        self.ingest_job: str | None = None

    def start_ingest(
        self,
        *,
        targets: list[tuple[Path, str]] | None = None,
        force: bool = False,
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        self.ingest_job = job_id

        def worker() -> None:
            try:
                self.ingestor.run(job_id, force=force, targets=targets)
            except Exception as exc:  # noqa: BLE001 - surface worker failure in job status
                self.store.set_job(job_id, {"job_id": job_id, "status": "error", "error": str(exc)})

        threading.Thread(target=worker, daemon=True, name="ingest").start()
        return job_id


runtime: Runtime | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global runtime
    settings = get_settings()
    runtime = Runtime(settings)
    mount_static(settings)
    try:
        runtime.store.ensure_indexes()
    except Exception as exc:  # noqa: BLE001 - keep API up if Mongo is temporarily unreachable
        print(f"[startup] mongo not ready: {exc}", flush=True)
    if settings.ingest_on_startup:
        runtime.start_ingest()
    yield


app = FastAPI(title="Multimedia analysis assistant", version="1.0.0", lifespan=lifespan)
app.state.static_mounted = False
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


def rt() -> Runtime:
    if runtime is None:
        raise HTTPException(status_code=503, detail="runtime not ready")
    return runtime


def mount_static(settings: Settings) -> None:
    """Serve the media files, local uploads, and extracted frames for playback and thumbnails."""
    if app.state.static_mounted:
        return
    media_root = Path(settings.ingest_dir)
    uploads_root = Path(settings.data_dir) / "uploads"
    frames_root = Path(settings.data_dir) / "frames"
    uploads_root.mkdir(parents=True, exist_ok=True)
    frames_root.mkdir(parents=True, exist_ok=True)
    app.mount("/media/uploads", StaticFiles(directory=str(uploads_root)), name="uploads")
    if media_root.exists():
        app.mount("/media", StaticFiles(directory=str(media_root)), name="media")
    app.mount("/frames", StaticFiles(directory=str(frames_root)), name="frames")
    app.state.static_mounted = True


@app.get("/health")
def health() -> dict[str, Any]:
    r = rt()
    ping = r.store.ping()
    return {
        "status": "ok" if ping["mongo"] and ping["redis"] else "degraded",
        **ping,
        "provider": r.provider.name,
        "model": r.settings.llm_model if r.provider.name != "fake" else "fake",
        "embedder": embedder_name(r.provider),
        "ingest_job": r.ingest_job,
    }


@app.get("/api/config")
def config() -> dict[str, Any]:
    r = rt()
    return {
        "provider": r.provider.name,
        "vision": bool(r.settings.vision_model),
        "top_k": r.settings.top_k,
        "min_score": r.settings.min_score,
        "frame_interval_s": r.settings.frame_interval_s,
    }


@app.get("/api/media", response_model=list[MediaItem])
def list_media() -> list[MediaItem]:
    return [MediaItem(**doc) for doc in rt().store.list_media()]


@app.delete("/api/media/{media_id}")
def delete_media_item(media_id: str) -> dict[str, Any]:
    """Remove a media item from MongoDB, its extracted frames, and (for uploads) its local file."""
    r = rt()
    doc = r.store.get_media(media_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="unknown media")

    deleted_chunks = r.store.delete_media(media_id)
    shutil.rmtree(Path(r.settings.data_dir) / "frames" / media_id, ignore_errors=True)

    file_removed = False
    rel_path = doc.get("rel_path") or ""
    if rel_path.startswith("uploads/"):
        uploads_root = (Path(r.settings.data_dir) / "uploads").resolve()
        target = (uploads_root / rel_path.removeprefix("uploads/")).resolve()
        if target.is_relative_to(uploads_root) and target.is_file():
            target.unlink()
            file_removed = True

    return {
        "deleted": True,
        "media_id": media_id,
        "rel_path": rel_path,
        "deleted_chunks": deleted_chunks,
        "file_removed": file_removed,
    }


@app.post("/api/ingest")
def trigger_ingest() -> dict[str, Any]:
    return {"job_id": rt().start_ingest()}


def _safe_filename(raw_name: str) -> tuple[str, str]:
    base = Path(raw_name or "").name
    ext = Path(base).suffix.lower()
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(base).stem).strip("_") or "upload"
    return f"{stem}{ext}", ext


@app.post("/api/upload")
def upload_media(files: Annotated[list[UploadFile], File()]) -> dict[str, Any]:
    """Save user-selected local files into DATA_DIR/uploads (never cloud storage) and ingest them."""
    if not files:
        raise HTTPException(status_code=400, detail="no files provided")
    r = rt()
    allowed = IMAGE_EXT | VIDEO_EXT | AUDIO_EXT
    uploads_root = Path(r.settings.data_dir) / "uploads"
    uploads_root.mkdir(parents=True, exist_ok=True)

    # Validate every file before writing anything to disk, and disambiguate colliding names in one batch.
    planned: list[tuple[UploadFile, Path, str]] = []
    used_names: set[str] = set()
    for upload in files:
        clean_name, ext = _safe_filename(upload.filename or "")
        if ext not in allowed:
            raise HTTPException(
                status_code=400,
                detail=f"unsupported file type for '{upload.filename}': {ext or 'none'}",
            )
        stem = Path(clean_name).stem
        candidate = clean_name
        suffix_idx = 2
        while candidate in used_names:
            candidate = f"{stem}_{suffix_idx}{ext}"
            suffix_idx += 1
        used_names.add(candidate)
        planned.append((upload, uploads_root / candidate, f"uploads/{candidate}"))

    targets: list[tuple[Path, str]] = []
    for upload, dest, rel in planned:
        with dest.open("wb") as out:
            shutil.copyfileobj(upload.file, out)
        targets.append((dest, rel))

    job_id = r.start_ingest(targets=targets, force=True)
    return {"job_id": job_id, "uploaded": [rel for _, rel in targets]}


@app.get("/api/ingest/{job_id}")
def ingest_status(job_id: str) -> dict[str, Any]:
    job = rt().store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job")
    return job


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    r = rt()
    started = time.time()
    thread_id = request.thread_id or uuid.uuid4().hex[:12]
    r.store.ensure_thread(thread_id, title=request.message[:60])
    r.store.add_message(thread_id, "user", request.message)
    state = run_turn(r.graph, r.store, r.settings, thread_id, request.message, request.media_ids)
    return _finish_turn(r, thread_id, state, started)


@app.post("/api/chat/{thread_id}/approval", response_model=ChatResponse)
def approval(thread_id: str, decision: ApprovalDecision) -> ChatResponse:
    r = rt()
    started = time.time()
    record = r.store.get_approval(decision.approval_id)
    if record is None:
        raise HTTPException(status_code=404, detail="unknown approval")
    if record.get("status") != "pending":
        raise HTTPException(status_code=409, detail=f"approval already {record.get('status')}")
    if record.get("thread_id") != thread_id:
        raise HTTPException(status_code=400, detail="approval belongs to another thread")

    state = resume_approval(r.graph, r.store, r.settings, thread_id, record, decision.approved)
    r.store.close_approval(decision.approval_id, "approved" if decision.approved else "rejected")
    r.store.add_message(
        thread_id, "user", "Approved." if decision.approved else "Rejected.", kind="approval"
    )
    return _finish_turn(r, thread_id, state, started)


def _finish_turn(r: Runtime, thread_id: str, state: AgentState, started: float) -> ChatResponse:
    retrieved = {c["chunk_id"]: c for c in (state.get("retrieved") or [])}
    cited = [retrieved[cid] for cid in (state.get("citation_ids") or []) if cid in retrieved]
    raw_citations = to_citations(cited)
    approval = None
    pending = state.get("pending_action")
    if state.get("status") == "awaiting_approval" and pending:
        approval = PendingApproval(
            approval_id=pending["approval_id"],
            thread_id=thread_id,
            action=pending["action"],
            summary=pending["summary"],
            args=pending.get("args") or {},
        )
        r.store.save_approval(
            {
                "approval_id": pending["approval_id"],
                "thread_id": thread_id,
                "action": pending["action"],
                "args": pending.get("args") or {},
                "summary": pending["summary"],
                "status": "pending",
                "created_at": time.time(),
            }
        )

    raw_status = state.get("status", "ok")
    valid_statuses = ("ok", "clarify", "unknown", "awaiting_approval", "action_done", "action_cancelled")
    status = cast(
        Literal["ok", "clarify", "unknown", "awaiting_approval", "action_done", "action_cancelled"],
        raw_status if raw_status in valid_statuses else "ok",
    )
    latency_ms = int((time.time() - started) * 1000)
    r.store.add_message(
        thread_id,
        "assistant",
        state.get("answer", ""),
        status=status,
        citations=raw_citations,
        approval=approval.model_dump() if approval else None,
        latency_ms=latency_ms,
        trace=state.get("trace") or [],
    )
    return ChatResponse(
        thread_id=thread_id,
        message=state.get("answer", ""),
        status=status,
        citations=[Citation(**c) for c in raw_citations],
        approval=approval,
        intent=state.get("intent"),
        latency_ms=latency_ms,
        trace=state.get("trace") or [],
    )


@app.get("/api/threads")
def list_threads() -> list[dict[str, Any]]:
    return rt().store.list_threads()


@app.get("/api/threads/{thread_id}")
def get_thread(thread_id: str) -> dict[str, Any]:
    r = rt()
    thread = r.store.db.threads.find_one({"thread_id": thread_id}, {"_id": 0})
    if thread is None:
        raise HTTPException(status_code=404, detail="unknown thread")
    return {"thread": thread, "messages": r.store.history(thread_id, limit=200)}
