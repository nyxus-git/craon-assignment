"""Embedding + retrieval behaviour."""

from __future__ import annotations

from app.providers import HashingEmbedder
from app.retrieval import cosine, embed_texts, search


def test_hashing_embedder_is_deterministic_and_normalised():
    embedder = HashingEmbedder()
    a = embedder.embed(["cracked roller on the conveyor belt"])[0]
    b = embedder.embed(["cracked roller on the conveyor belt"])[0]
    assert a == b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-6
    assert cosine(a, b) > 0.99


def _seed(store, provider):
    texts = [
        ("chunk-transcript", "audio/standup_notes.m4a 00:00-00:08. pump P 204 vibration above the limit maintenance friday nine"),
        ("chunk-frame", "video/inspection_clip.mp4 frame 3 at 00:12. cracked roller found on line three"),
        ("chunk-image", "images/lab_bench.png 960x540. lab bench calibration due twenty december"),
    ]
    vectors = embed_texts(store, provider, [t for _, t in texts])
    store.db.chunks.insert_many(
        [
            {
                "chunk_id": cid,
                "media_id": cid,
                "rel_path": text.split(" ")[0],
                "modality": "audio",
                "kind": "transcript",
                "text": text,
                "embedding": vec,
                "embedder": "hashing-512",
            }
            for (cid, text), vec in zip(texts, vectors)
        ]
    )


def test_search_returns_the_matching_chunk_first(store, provider):
    _seed(store, provider)
    hits = search(store, provider, "what is wrong with the pump", top_k=3, min_score=0.1)
    assert hits
    assert hits[0]["chunk_id"] == "chunk-transcript"
    assert hits[0]["score"] > 0


def test_search_respects_min_score(store, provider):
    _seed(store, provider)
    hits = search(store, provider, "zzz unrelated qqq", top_k=3, min_score=0.9)
    assert hits == []


def test_search_can_be_scoped_to_one_media(store, provider):
    _seed(store, provider)
    hits = search(store, provider, "roller", media_ids=["chunk-frame"], top_k=5, min_score=0.05)
    assert {h["chunk_id"] for h in hits} == {"chunk-frame"}
