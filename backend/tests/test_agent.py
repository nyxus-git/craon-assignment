"""Agent routing: search, clarify, do-not-know, and the approval gate."""

from __future__ import annotations

import pytest

from app.agent import build_graph, resume_approval, run_turn
from app.providers import AnswerResult, FakeProvider
from app.retrieval import embed_texts

LIBRARY = [
    {
        "rel_path": "audio/standup_notes.m4a",
        "media_id": "m-audio",
        "modality": "audio",
        "kind": "transcript",
        "chunk_id": "c-audio",
        "start_s": 0.0,
        "end_s": 8.0,
        "text": "audio/standup_notes.m4a 00:00-00:08. pump P 204 is showing vibration above the limit and maintenance is booked for friday nine",
    },
    {
        "rel_path": "video/inspection_clip.mp4",
        "media_id": "m-video",
        "modality": "video",
        "kind": "frame",
        "chunk_id": "c-frame",
        "start_s": 12.0,
        "end_s": 16.0,
        "frame_index": 3,
        "frame_path": "m-video/0003.jpg",
        "text": "video/inspection_clip.mp4 frame 3 at 00:12. a cracked roller is found on the conveyor belt of line three",
    },
    {
        "rel_path": "images/lab_bench.png",
        "media_id": "m-image",
        "modality": "image",
        "kind": "image",
        "chunk_id": "c-image",
        "start_s": None,
        "end_s": None,
        "text": "images/lab_bench.png 960x540. lab bench calibration is due on twenty december",
    },
]


@pytest.fixture
def library(store, provider):
    for item in LIBRARY:
        store.upsert_media(
            {
                "media_id": item["media_id"],
                "rel_path": item["rel_path"],
                "modality": item["modality"],
                "size_bytes": 100,
                "chunk_count": 1,
                "status": "indexed",
            }
        )
    vectors = embed_texts(store, provider, [item["text"] for item in LIBRARY])
    store.db.chunks.insert_many(
        [{**item, "embedding": vec, "embedder": "hashing-512"} for item, vec in zip(LIBRARY, vectors)]
    )
    return store


@pytest.fixture
def graph(library, provider, settings):
    return build_graph(library, provider, settings)


def test_search_question_is_answered_with_a_citation(graph, library, settings):
    state = run_turn(graph, library, settings, "t1", "what is wrong with the pump?")
    assert state["intent"] == "search"
    assert state["status"] == "ok"
    assert state["citation_ids"] == ["c-audio"]
    assert "vibration" in state["answer"]


def test_video_question_cites_a_timestamp(graph, library, settings):
    state = run_turn(graph, library, settings, "t2", "what is wrong on the conveyor belt?")
    assert state["status"] == "ok"
    assert state["citation_ids"] == ["c-frame"]
    chunk = {c["chunk_id"]: c for c in state["retrieved"]}["c-frame"]
    assert chunk["start_s"] == 12.0


def test_question_outside_the_library_says_it_does_not_know(graph, library, settings):
    state = run_turn(graph, library, settings, "t3", "what is the capital city of France?")
    assert state["status"] == "unknown"
    assert state["citation_ids"] == []
    assert "don't know" in state["answer"].lower()


def test_thin_follow_up_asks_for_clarification(graph, library, settings):
    state = run_turn(graph, library, settings, "t4", "and the other one?")
    assert state["status"] == "clarify"
    assert state["citation_ids"] == []


def test_destructive_request_waits_for_approval_and_then_deletes(graph, library, settings):
    state = run_turn(graph, library, settings, "t5", "delete the inspection clip from the index")
    assert state["status"] == "awaiting_approval"
    pending = state["pending_action"]
    assert pending["action"] == "delete_media"
    assert pending["args"]["rel_path"] == "video/inspection_clip.mp4"
    # nothing has happened yet
    assert library.get_media_by_path("video/inspection_clip.mp4") is not None

    approval = {
        "approval_id": pending["approval_id"],
        "thread_id": "t5",
        "action": pending["action"],
        "args": pending["args"],
        "summary": pending["summary"],
    }
    done = resume_approval(graph, library, settings, "t5", approval, approved=True)
    assert done["status"] == "action_done"
    assert library.get_media_by_path("video/inspection_clip.mp4") is None
    assert library.chunks_by_ids(["c-frame"]) == {}


def test_rejecting_the_approval_changes_nothing(graph, library, settings):
    state = run_turn(graph, library, settings, "t6", "delete the lab bench image")
    approval = {
        "approval_id": state["pending_action"]["approval_id"],
        "thread_id": "t6",
        "action": state["pending_action"]["action"],
        "args": state["pending_action"]["args"],
        "summary": state["pending_action"]["summary"],
    }
    done = resume_approval(graph, library, settings, "t6", approval, approved=False)
    assert done["status"] == "action_cancelled"
    assert library.get_media_by_path("images/lab_bench.png") is not None


class InventingProvider(FakeProvider):
    """Cites a chunk that was never retrieved - the agent must drop it."""

    def answer(self, question, context, history):
        return AnswerResult(answer="Trust me.", citations=["c-audio", "made-up-id"], grounded=True)


def test_citations_that_were_not_retrieved_are_dropped(library, settings):
    provider = InventingProvider(settings)
    graph = build_graph(library, provider, settings)
    state = run_turn(graph, library, settings, "t7", "what is wrong with the pump?")
    assert state["citation_ids"] == ["c-audio"]
    assert any("dropped" in line for line in state["trace"])


class UngroundedWithCitationsProvider(FakeProvider):
    """Returns grounded=False while still emitting citations."""

    def answer(self, question, context, history):
        return AnswerResult(answer="I don't know.", citations=["c-audio"], grounded=False)


def test_ungrounded_answer_drops_citations_and_returns_unknown(library, settings):
    provider = UngroundedWithCitationsProvider(settings)
    graph = build_graph(library, provider, settings)
    state = run_turn(graph, library, settings, "t8", "what is wrong with the pump?")
    assert state["status"] == "unknown"
    assert state["citation_ids"] == []


class BadFilterProvider(FakeProvider):
    """Emits a wrong media_filter so retrieval falls back to the user's scope."""

    def classify(self, question, history, catalog):
        from app.providers import Classification

        return Classification(intent="search", reason="guess", media_filter=["images/lab_bench.png"])


def test_router_media_filter_respects_user_scope_and_falls_back(library, settings):
    provider = BadFilterProvider(settings)
    graph = build_graph(library, provider, settings)
    state = run_turn(
        graph, library, settings, "t9", "what is wrong with the pump?", media_ids=["m-audio"]
    )
    assert state["status"] == "ok"
    assert state["citation_ids"] == ["c-audio"]
