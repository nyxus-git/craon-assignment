"""HTTP layer, including conversation history surviving a restart."""

from __future__ import annotations

import base64
import time
from pathlib import Path
from typing import Any

import fakeredis
import mongomock
from app import main
from app.config import Settings
from app.db import Store
from app.providers import FakeProvider
from app.retrieval import embed_texts
from fastapi.testclient import TestClient


def _make_client(
    monkeypatch: Any, tmp_path: Path, mongo: mongomock.MongoClient[Any] | None = None
) -> tuple[TestClient, Store, Settings]:
    """Build an app bound to one fake Mongo, so a second client can "restart"."""
    mongo = mongo or mongomock.MongoClient()
    settings = Settings(
        llm_provider="fake",
        ingest_dir=str(tmp_path / "media"),
        data_dir=str(tmp_path / "data"),
        ingest_on_startup=False,
        min_score=0.1,
    )
    store = Store(
        settings,
        mongo_client=mongo,
        redis_client=fakeredis.FakeRedis(decode_responses=True),
    )
    monkeypatch.setattr(main, "Store", lambda s: store)
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    return TestClient(main.app), store, settings


def _seed(store: Store, settings: Settings) -> None:
    provider = FakeProvider(settings)
    text = (
        "audio/standup_notes.m4a 00:00-00:08. pump P 204 is showing vibration above the "
        "limit and maintenance is booked for friday nine"
    )
    store.upsert_media(
        {
            "media_id": "m-audio",
            "rel_path": "audio/standup_notes.m4a",
            "modality": "audio",
            "size_bytes": 10,
            "chunk_count": 1,
            "status": "indexed",
        }
    )
    vec = embed_texts(store, provider, [text])[0]
    store.db.chunks.insert_one(
        {
            "chunk_id": "c-audio",
            "media_id": "m-audio",
            "rel_path": "audio/standup_notes.m4a",
            "modality": "audio",
            "kind": "transcript",
            "text": text,
            "start_s": 0.0,
            "end_s": 8.0,
            "embedding": vec,
            "embedder": "hashing-512",
        }
    )


def test_chat_returns_citations_and_a_thread(monkeypatch, tmp_path):
    client, store, settings = _make_client(monkeypatch, tmp_path)
    _seed(store, settings)
    with client:
        health = client.get("/health").json()
        assert health["provider"] == "fake"

        response = client.post("/api/chat", json={"message": "what is wrong with the pump?"})
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["citations"][0]["chunk_id"] == "c-audio"
        assert body["citations"][0]["url"].startswith("/media/")
        assert "#t=" in body["citations"][0]["url"]
        assert body["citations"][0]["start_s"] == 0.0
        assert body["thread_id"]


def test_history_survives_a_restart(monkeypatch, tmp_path):
    mongo = mongomock.MongoClient()
    client, store, settings = _make_client(monkeypatch, tmp_path, mongo)
    _seed(store, settings)
    with client:
        first = client.post("/api/chat", json={"message": "what is wrong with the pump?"}).json()
        thread_id = first["thread_id"]

    # new process: fresh Store over the same Mongo, fresh app state
    client2, store2, _ = _make_client(monkeypatch, tmp_path, mongo)
    with client2:
        thread = client2.get(f"/api/threads/{thread_id}").json()
        assert len(thread["messages"]) == 2

        second = client2.post(
            "/api/chat", json={"message": "and the other one?", "thread_id": thread_id}
        ).json()
        assert second["thread_id"] == thread_id
        assert len(store2.history(thread_id)) == 4


def test_approval_endpoint_runs_the_action_once(monkeypatch, tmp_path):
    client, store, settings = _make_client(monkeypatch, tmp_path)
    _seed(store, settings)
    with client:
        body = client.post(
            "/api/chat", json={"message": "delete the standup audio from the index"}
        ).json()
        assert body["status"] == "awaiting_approval"
        approval_id = body["approval"]["approval_id"]

        approved = client.post(
            f"/api/chat/{body['thread_id']}/approval",
            json={"approval_id": approval_id, "approved": True},
        ).json()
        assert approved["status"] == "action_done"
        assert store.get_media("m-audio") is None

        again = client.post(
            f"/api/chat/{body['thread_id']}/approval",
            json={"approval_id": approval_id, "approved": True},
        )
        assert again.status_code == 409


def test_upload_endpoint_saves_locally_and_indexes(monkeypatch: Any, tmp_path: Path) -> None:
    png_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    client, _, _ = _make_client(monkeypatch, tmp_path)
    with client:
        bad = client.post("/api/upload", files={"files": ("notes.txt", b"hello", "text/plain")})
        assert bad.status_code == 400

        res = client.post("/api/upload", files={"files": ("test photo.png", png_bytes, "image/png")})
        assert res.status_code == 200
        body = res.json()
        assert body["uploaded"] == ["uploads/test_photo.png"]

        job: dict[str, Any] = {}
        for _ in range(50):
            job = client.get(f"/api/ingest/{body['job_id']}").json()
            if job.get("status") in ("done", "error"):
                break
            time.sleep(0.05)
        assert job.get("status") == "done"
        assert job.get("errors") == []

        media = client.get("/api/media").json()
        assert any(item["rel_path"] == "uploads/test_photo.png" for item in media)
        assert (tmp_path / "data" / "uploads" / "test_photo.png").exists()

        uploaded_item = next(item for item in media if item["rel_path"] == "uploads/test_photo.png")
        deleted = client.delete(f"/api/media/{uploaded_item['media_id']}")
        assert deleted.status_code == 200
        assert deleted.json()["file_removed"] is True
        assert not (tmp_path / "data" / "uploads" / "test_photo.png").exists()
        assert not any(
            item["media_id"] == uploaded_item["media_id"] for item in client.get("/api/media").json()
        )
        assert client.delete(f"/api/media/{uploaded_item['media_id']}").status_code == 404
