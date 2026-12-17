"""MongoDB + Redis access.

Mongo is the source of truth (media, chunks, threads, messages, approvals).
Redis holds the embedding cache and ingest job status - things that are fine
to lose.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from pymongo import ASCENDING, MongoClient
from pymongo.database import Database
from redis import Redis

from .config import Settings


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class Store:
    """Thin wrapper so tests can inject mongomock / fakeredis."""

    def __init__(
        self,
        settings: Settings,
        mongo_client: MongoClient | None = None,
        redis_client: Redis | None = None,
    ) -> None:
        self.settings = settings
        self.mongo: MongoClient = mongo_client or MongoClient(
            settings.mongo_uri, serverSelectionTimeoutMS=5000
        )
        self.db: Database = self.mongo[settings.mongo_db]
        self.redis: Redis = redis_client or Redis.from_url(settings.redis_url, decode_responses=True)

    # ---------------------------------------------------------------- setup
    def ensure_indexes(self) -> None:
        self.db.media.create_index([("rel_path", ASCENDING)], unique=True)
        self.db.media.create_index([("media_id", ASCENDING)], unique=True)
        self.db.chunks.create_index([("chunk_id", ASCENDING)], unique=True)
        self.db.chunks.create_index([("media_id", ASCENDING)])
        self.db.messages.create_index([("thread_id", ASCENDING), ("ts", ASCENDING)])
        self.db.threads.create_index([("thread_id", ASCENDING)], unique=True)
        self.db.approvals.create_index([("approval_id", ASCENDING)], unique=True)

    def ping(self) -> dict[str, bool]:
        out = {"mongo": False, "redis": False}
        try:
            self.mongo.admin.command("ping")
            out["mongo"] = True
        except Exception:
            pass
        try:
            out["redis"] = bool(self.redis.ping())
        except Exception:
            pass
        return out

    # ------------------------------------------------------------- media
    def upsert_media(self, doc: dict[str, Any]) -> None:
        self.db.media.update_one({"rel_path": doc["rel_path"]}, {"$set": doc}, upsert=True)

    def list_media(self, media_ids: list[str] | None = None) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"status": {"$ne": "error"}}
        if media_ids:
            query["media_id"] = {"$in": media_ids}
        return list(self.db.media.find(query, {"_id": 0}).sort("rel_path", ASCENDING))

    def get_media(self, media_id: str) -> dict[str, Any] | None:
        return self.db.media.find_one({"media_id": media_id}, {"_id": 0})

    def get_media_by_path(self, rel_path: str) -> dict[str, Any] | None:
        return self.db.media.find_one({"rel_path": rel_path}, {"_id": 0})

    def delete_media(self, media_id: str) -> int:
        deleted = self.db.chunks.delete_many({"media_id": media_id}).deleted_count
        self.db.media.delete_one({"media_id": media_id})
        return deleted

    # ------------------------------------------------------------ chunks
    def replace_chunks(self, media_id: str, chunks: list[dict[str, Any]]) -> None:
        self.db.chunks.delete_many({"media_id": media_id})
        if chunks:
            self.db.chunks.insert_many(chunks)

    def all_chunks(self, media_ids: list[str] | None = None) -> list[dict[str, Any]]:
        query: dict[str, Any] = {}
        if media_ids:
            query["media_id"] = {"$in": media_ids}
        return list(self.db.chunks.find(query, {"_id": 0}))

    def chunks_by_ids(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        rows = self.db.chunks.find({"chunk_id": {"$in": chunk_ids}}, {"_id": 0})
        return {row["chunk_id"]: row for row in rows}

    def library_version(self) -> str:
        """Changes whenever the index changes; used as a cache key."""
        agg = list(
            self.db.chunks.aggregate(
                [{"$group": {"_id": None, "n": {"$sum": 1}, "ids": {"$addToSet": "$chunk_id"}}}]
            )
        )
        if not agg:
            return "empty"
        joined = "|".join(sorted(agg[0]["ids"]))
        return f"{agg[0]['n']}-{sha1(joined)[:12]}"

    # ----------------------------------------------------------- threads
    def ensure_thread(self, thread_id: str, title: str | None = None) -> dict[str, Any]:
        now = time.time()
        doc = self.db.threads.find_one({"thread_id": thread_id}, {"_id": 0})
        if doc is None:
            doc = {
                "thread_id": thread_id,
                "title": (title or "New conversation")[:80],
                "created_at": now,
                "updated_at": now,
            }
            self.db.threads.insert_one(dict(doc))
        return doc

    def list_threads(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self.db.threads.find({}, {"_id": 0}).sort("updated_at", -1).limit(limit))

    def add_message(self, thread_id: str, role: str, content: str, **extra: Any) -> dict[str, Any]:
        doc = {"thread_id": thread_id, "role": role, "content": content, "ts": time.time(), **extra}
        self.db.messages.insert_one(dict(doc))
        self.db.threads.update_one({"thread_id": thread_id}, {"$set": {"updated_at": doc["ts"]}})
        doc.pop("_id", None)
        return doc

    def history(self, thread_id: str, limit: int = 20) -> list[dict[str, Any]]:
        rows = list(
            self.db.messages.find({"thread_id": thread_id}, {"_id": 0}).sort("ts", -1).limit(limit)
        )
        return list(reversed(rows))

    # --------------------------------------------------------- approvals
    def save_approval(self, doc: dict[str, Any]) -> None:
        self.db.approvals.update_one({"approval_id": doc["approval_id"]}, {"$set": doc}, upsert=True)

    def get_approval(self, approval_id: str) -> dict[str, Any] | None:
        return self.db.approvals.find_one({"approval_id": approval_id}, {"_id": 0})

    def close_approval(self, approval_id: str, status: str) -> None:
        self.db.approvals.update_one(
            {"approval_id": approval_id}, {"$set": {"status": status, "closed_at": time.time()}}
        )

    # ------------------------------------------------------------- cache
    def cache_get(self, key: str) -> Any | None:
        try:
            raw = self.redis.get(key)
        except Exception:
            return None
        return json.loads(raw) if raw else None

    def cache_set(self, key: str, value: Any, ttl_s: int = 3600) -> None:
        try:
            self.redis.set(key, json.dumps(value), ex=ttl_s)
        except Exception:
            pass

    def set_job(self, job_id: str, payload: dict[str, Any], ttl_s: int = 86400) -> None:
        try:
            self.redis.set(f"ingest:{job_id}", json.dumps(payload), ex=ttl_s)
        except Exception:
            pass

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        try:
            raw = self.redis.get(f"ingest:{job_id}")
        except Exception:
            return None
        return json.loads(raw) if raw else None
