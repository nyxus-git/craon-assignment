"""Pydantic shapes shared by the API, the agent and the MCP server."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Modality = Literal["image", "video", "audio"]
ChunkKind = Literal["image", "frame", "transcript"]


class MediaItem(BaseModel):
    media_id: str
    rel_path: str
    modality: Modality
    size_bytes: int
    duration_s: float | None = None
    width: int | None = None
    height: int | None = None
    chunk_count: int = 0
    status: str = "indexed"
    note: str | None = None
    indexed_at: str | None = None


class Chunk(BaseModel):
    chunk_id: str
    media_id: str
    rel_path: str
    modality: Modality
    kind: ChunkKind
    text: str
    start_s: float | None = None
    end_s: float | None = None
    frame_index: int | None = None
    frame_path: str | None = None
    score: float | None = None


class Citation(BaseModel):
    chunk_id: str
    media_id: str
    rel_path: str
    modality: Modality
    kind: ChunkKind
    url: str
    start_s: float | None = None
    end_s: float | None = None
    frame_index: int | None = None
    thumbnail_url: str | None = None
    snippet: str
    label: str


class PendingApproval(BaseModel):
    approval_id: str
    thread_id: str
    action: str
    summary: str
    args: dict[str, Any] = Field(default_factory=dict)


class ChatRequest(BaseModel):
    message: str
    thread_id: str | None = None
    media_ids: list[str] | None = None


class ChatResponse(BaseModel):
    thread_id: str
    message: str
    status: Literal[
        "ok", "clarify", "unknown", "awaiting_approval", "action_done", "action_cancelled"
    ]
    citations: list[Citation] = Field(default_factory=list)
    approval: PendingApproval | None = None
    intent: str | None = None
    latency_ms: int | None = None
    trace: list[str] = Field(default_factory=list)


class ApprovalDecision(BaseModel):
    approval_id: str
    approved: bool
