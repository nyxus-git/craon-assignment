"""Folder ingest: images, video and audio -> text chunks with embeddings.

One path handles all three media types. The only per-type differences are how
the text is produced:

    image  -> vision model description (or a metadata-only fallback)
    video  -> ffmpeg frames every N seconds + faster-whisper on the audio track
    audio  -> faster-whisper

Every chunk keeps the file it came from plus a timestamp or frame index, so an
answer can be resolved back to an exact position in the media.
"""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Callable

ProgressFn = Callable[[str, int, int], None]

from .config import Settings
from .db import Store, sha1
from .media import MediaError, extract_frames, fmt_ts, probe
from .providers import Provider, embedder_name
from .retrieval import embed_texts
from .transcribe import Transcriber, TranscriptionUnavailable

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
AUDIO_EXT = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".aac"}


def media_id_for(rel_path: str) -> str:
    return sha1(rel_path)[:16]


def chunk_id_for(rel_path: str, kind: str, ordinal: int) -> str:
    """Stable id: same file, same kind, same position -> same id, every run."""
    return sha1(f"{rel_path}|{kind}|{ordinal:04d}")[:16]


class Ingestor:
    def __init__(self, settings: Settings, store: Store, provider: Provider) -> None:
        self.settings = settings
        self.store = store
        self.provider = provider
        self.transcriber = Transcriber(
            settings.whisper_model, settings.whisper_device, settings.whisper_compute_type
        )
        self.root = Path(settings.ingest_dir)
        self.uploads_root = Path(settings.data_dir) / "uploads"
        self.frames_root = Path(settings.data_dir) / "frames"

    # ------------------------------------------------------------------ scan
    def scan(self) -> list[Path]:
        return [path for path, _ in self.scan_entries()]

    def scan_entries(self) -> list[tuple[Path, str]]:
        entries: list[tuple[Path, str]] = []
        allowed = IMAGE_EXT | VIDEO_EXT | AUDIO_EXT
        if self.root.exists():
            for path in sorted(self.root.rglob("*")):
                if path.is_file() and path.suffix.lower() in allowed:
                    entries.append((path, str(path.relative_to(self.root))))
        if self.uploads_root.exists():
            for path in sorted(self.uploads_root.rglob("*")):
                if path.is_file() and path.suffix.lower() in allowed:
                    entries.append((path, f"uploads/{path.relative_to(self.uploads_root)}"))
        return entries

    def modality(self, path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix in IMAGE_EXT:
            return "image"
        if suffix in VIDEO_EXT:
            return "video"
        return "audio"

    # ------------------------------------------------------------------- run
    def run(
        self,
        job_id: str | None = None,
        force: bool = False,
        targets: list[tuple[Path, str]] | None = None,
    ) -> dict[str, Any]:
        job_id = job_id or uuid.uuid4().hex[:12]
        started = time.time()
        entries = targets if targets is not None else self.scan_entries()
        job: dict[str, Any] = {
            "job_id": job_id,
            "status": "running",
            "total": len(entries),
            "done": 0,
            "current": None,
            "stage": "scanning",
            "step": 0,
            "steps": max(1, len(entries)),
            "progress": 0,
            "errors": [],
            "started_at": started,
        }
        self.store.set_job(job_id, job)

        def update_progress(stage: str, step: int, steps: int) -> None:
            total = max(1, job["total"])
            frac = min(1.0, max(0.0, step / max(1, steps)))
            job["stage"] = stage
            job["step"] = step
            job["steps"] = steps
            job["progress"] = min(99, round(((job["done"] + frac) / total) * 100))
            self.store.set_job(job_id, job)

        for path, rel in entries:
            job["current"] = rel
            job["stage"] = "starting"
            self.store.set_job(job_id, job)
            try:
                if not force and self._unchanged(path, rel):
                    job["skipped"] = job.get("skipped", 0) + 1
                else:
                    job.setdefault("media", []).append(self.ingest_file(path, rel, update_progress))
            except Exception as exc:  # one bad file must not stop the run
                job["errors"].append({"rel_path": rel, "error": str(exc)[:400]})
                self.store.upsert_media(
                    {
                        "media_id": media_id_for(rel),
                        "rel_path": rel,
                        "modality": self.modality(path),
                        "size_bytes": path.stat().st_size,
                        "status": "error",
                        "note": str(exc)[:400],
                        "chunk_count": 0,
                        "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    }
                )
            job["done"] += 1
            job["progress"] = round((job["done"] / max(1, job["total"])) * 100)
            self.store.set_job(job_id, job)

        job["status"] = "done"
        job["current"] = None
        job["stage"] = "done"
        job["progress"] = 100
        job["finished_at"] = time.time()
        job["duration_s"] = round(job["finished_at"] - started, 2)
        self.store.set_job(job_id, job)
        return job

    def _unchanged(self, path: Path, rel: str) -> bool:
        """Skip files whose size and mtime match an already-indexed item."""
        doc = self.store.get_media_by_path(rel)
        if not doc or doc.get("status") != "indexed" or not doc.get("chunk_count"):
            return False
        stat = path.stat()
        return doc.get("size_bytes") == stat.st_size and doc.get("mtime") == round(stat.st_mtime, 3)

    # ------------------------------------------------------------------ file
    def ingest_file(
        self, path: Path, rel: str, on_progress: ProgressFn | None = None
    ) -> dict[str, Any]:
        def step(stage: str, done_n: int, total_n: int) -> None:
            if on_progress:
                on_progress(stage, done_n, total_n)

        modality = self.modality(path)
        media_id = media_id_for(rel)
        step("probing media", 0, 2)
        info: dict[str, Any] = {"duration_s": None, "width": None, "height": None, "has_audio": False}
        try:
            info = probe(path)
        except MediaError as exc:
            raise MediaError(f"ffprobe failed: {exc}") from exc

        note_parts: list[str] = []
        chunks: list[dict[str, Any]] = []

        if modality == "image":
            step("describing image (moondream)", 0, 2)
            chunks = self._image_chunks(path, rel, media_id, info, note_parts)
            embed_step, total_steps = 1, 2
        elif modality == "video":
            chunks, total_steps = self._video_chunks(path, rel, media_id, info, note_parts, step)
            embed_step = total_steps - 1
        else:
            step("transcribing audio (whisper)", 0, 2)
            chunks = self._audio_chunks(path, rel, media_id, info, note_parts)
            embed_step, total_steps = 1, 2

        if chunks:
            step("embedding chunks", embed_step, total_steps)
            vectors = embed_texts(self.store, self.provider, [c["text"] for c in chunks])
            name = embedder_name(self.provider)
            for chunk, vector in zip(chunks, vectors):
                chunk["embedding"] = vector
                chunk["embedder"] = name
                chunk["media_id"] = media_id
                chunk["rel_path"] = rel
                chunk["modality"] = modality
        self.store.replace_chunks(media_id, chunks)

        doc = {
            "media_id": media_id,
            "rel_path": rel,
            "modality": modality,
            "size_bytes": path.stat().st_size,
            "duration_s": round(info["duration_s"], 2) or None,
            "width": info["width"],
            "height": info["height"],
            "chunk_count": len(chunks),
            "status": "indexed",
            "note": "; ".join(note_parts) or None,
            "mtime": round(path.stat().st_mtime, 3),
            "indexed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        self.store.upsert_media(doc)
        return doc

    # ---------------------------------------------------------------- chunks
    def _describe(self, path: Path) -> str | None:
        try:
            return self.provider.describe_image(path)
        except Exception:
            return None

    def _image_chunks(
        self, path: Path, rel: str, media_id: str, info: dict[str, Any], notes: list[str]
    ) -> list[dict[str, Any]]:
        caption = self._describe(path)
        if caption is None:
            notes.append("no vision model: description is metadata only")
            caption = "No visual description available."
        text = f"{rel} ({info.get('width')}x{info.get('height')}). {caption}"
        return [
            {
                "chunk_id": chunk_id_for(rel, "image", 0),
                "kind": "image",
                "text": text,
                "start_s": None,
                "end_s": None,
                "frame_index": None,
                "frame_path": None,
            }
        ]

    def _video_chunks(
        self,
        path: Path,
        rel: str,
        media_id: str,
        info: dict[str, Any],
        notes: list[str],
        step: ProgressFn,
    ) -> tuple[list[dict[str, Any]], int]:
        chunks: list[dict[str, Any]] = []
        duration = float(info["duration_s"] or 0.0)

        step("sampling frames (ffmpeg)", 0, 4)
        frames = extract_frames(
            path,
            self.frames_root / media_id,
            self.settings.frame_interval_s,
            self.settings.max_frames_per_video,
            duration,
        )
        has_audio = bool(info.get("has_audio"))
        total_steps = 1 + len(frames) + (1 if has_audio else 0) + 1
        for idx, frame in enumerate(frames):
            step(f"captioning frame {idx + 1}/{len(frames)} (moondream)", 1 + idx, total_steps)
            caption = self._describe(frame["path"]) if self.settings.describe_frames else None
            if caption is None:
                caption = "Frame sampled from the video."
            chunks.append(
                {
                    "chunk_id": chunk_id_for(rel, "frame", frame["frame_index"]),
                    "kind": "frame",
                    "text": f"{rel} frame {frame['frame_index']} at {fmt_ts(frame['t'])}. {caption}",
                    "start_s": frame["t"],
                    "end_s": round(frame["t"] + self.settings.frame_interval_s, 2),
                    "frame_index": frame["frame_index"],
                    "frame_path": f"{media_id}/{frame['frame_index']:04d}.jpg",
                }
            )

        if has_audio:
            step("transcribing audio (whisper)", 1 + len(frames), total_steps)
            chunks.extend(self._transcript_chunks(path, rel, "video", notes))
        return chunks, total_steps

    def _audio_chunks(
        self, path: Path, rel: str, media_id: str, info: dict[str, Any], notes: list[str]
    ) -> list[dict[str, Any]]:
        return self._transcript_chunks(path, rel, "audio", notes)

    def _transcript_chunks(
        self, path: Path, rel: str, modality: str, notes: list[str]
    ) -> list[dict[str, Any]]:
        try:
            segments = self.transcriber.transcribe(path)
        except TranscriptionUnavailable as exc:
            notes.append(f"transcription skipped: {exc}")
            return []
        except Exception as exc:
            notes.append(f"transcription failed: {str(exc)[:120]}")
            return []
        if not segments:
            notes.append("no speech detected")
            return []

        window = self.settings.transcript_window_s
        groups: list[list[dict[str, Any]]] = []
        current: list[dict[str, Any]] = []
        for seg in segments:
            if current and seg["end"] - current[0]["start"] >= window:
                groups.append(current)
                current = []
            current.append(seg)
        if current:
            groups.append(current)

        chunks = []
        for ordinal, group in enumerate(groups):
            start, end = group[0]["start"], group[-1]["end"]
            text = " ".join(seg["text"] for seg in group).strip()
            chunks.append(
                {
                    "chunk_id": chunk_id_for(rel, "transcript", ordinal),
                    "kind": "transcript",
                    "text": f"{rel} {fmt_ts(start)}-{fmt_ts(end)}. {text}",
                    "start_s": round(start, 2),
                    "end_s": round(end, 2),
                    "frame_index": None,
                    "frame_path": None,
                }
            )
        return chunks
