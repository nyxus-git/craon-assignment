"""Vector search over chunks.

Chunks are few (a take-home library), so the whole matrix is fetched and scored
in Python. That keeps retrieval dependency-free and predictable, and the
embedding cache in Redis means a re-query costs one embedding call.
"""

from __future__ import annotations

import math
from typing import Any

from .db import Store, sha1
from .providers import Provider, embedder_name


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def embed_query(store: Store, provider: Provider, query: str) -> list[float]:
    """Embed a query, memoised in Redis (identical questions are common)."""
    name = embedder_name(provider)
    key = f"emb:{name}:{sha1(query)}"
    cached = store.cache_get(key)
    if isinstance(cached, list) and cached:
        return cached
    vector = provider.embed([query])[0]
    store.cache_set(key, vector, ttl_s=7 * 24 * 3600)
    return vector


def search(
    store: Store,
    provider: Provider,
    query: str,
    *,
    media_ids: list[str] | None = None,
    top_k: int = 5,
    min_score: float = 0.18,
) -> list[dict[str, Any]]:
    chunks = store.all_chunks(media_ids)
    if not chunks:
        return []
    name = embedder_name(provider)
    query_vec = embed_query(store, provider, query)

    scored: list[dict[str, Any]] = []
    for chunk in chunks:
        if chunk.get("embedder") != name:
            continue  # embedding spaces differ; skip rather than mislead
        score = cosine(query_vec, chunk.get("embedding") or [])
        if score >= min_score:
            scored.append({**chunk, "score": round(score, 4)})
    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:top_k]


def embed_texts(store: Store, provider: Provider, texts: list[str]) -> list[list[float]]:
    """Embed many texts, reusing anything already in the Redis cache.

    Re-ingesting the same folder is therefore close to free.
    """
    name = embedder_name(provider)
    keys = [f"emb:{name}:{sha1(t)}" for t in texts]
    cached: list[list[float] | None] = [store.cache_get(k) for k in keys]
    missing = [i for i, vec in enumerate(cached) if not isinstance(vec, list) or not vec]
    if missing:
        fresh = provider.embed([texts[i] for i in missing])
        for i, vec in zip(missing, fresh):
            cached[i] = vec
            store.cache_set(keys[i], vec, ttl_s=7 * 24 * 3600)
    return [vec or [] for vec in cached]
