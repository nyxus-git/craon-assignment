"""Test fixtures: real code paths, fake infrastructure.

Mongo is replaced by mongomock and Redis by fakeredis, so the suite runs with
no docker and no network. The model provider is the deterministic fake, but
chunking, embedding, retrieval, routing and the approval flow are the real ones.
"""

from __future__ import annotations

import sys
from pathlib import Path

import fakeredis
import mongomock
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings  # noqa: E402
from app.db import Store  # noqa: E402
from app.providers import FakeProvider  # noqa: E402


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="fake",
        ingest_dir=str(tmp_path / "media"),
        data_dir=str(tmp_path / "data"),
        ingest_on_startup=False,
        min_score=0.1,
    )


@pytest.fixture
def store(settings: Settings) -> Store:
    store = Store(
        settings,
        mongo_client=mongomock.MongoClient(),
        redis_client=fakeredis.FakeRedis(decode_responses=True),
    )
    store.ensure_indexes()
    return store


@pytest.fixture
def provider(settings: Settings) -> FakeProvider:
    return FakeProvider(settings)
