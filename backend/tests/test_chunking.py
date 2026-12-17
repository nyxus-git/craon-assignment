"""Chunk ids and transcript grouping."""

from __future__ import annotations

from pathlib import Path

from app.ingest import Ingestor, chunk_id_for, media_id_for


def test_chunk_ids_are_stable_and_distinct():
    a = chunk_id_for("video/clip.mp4", "transcript", 0)
    b = chunk_id_for("video/clip.mp4", "transcript", 0)
    c = chunk_id_for("video/clip.mp4", "transcript", 1)
    d = chunk_id_for("video/other.mp4", "transcript", 0)
    assert a == b
    assert len({a, c, d}) == 3
    assert media_id_for("video/clip.mp4") == media_id_for("video/clip.mp4")


def test_transcript_segments_group_into_windows(settings, store, provider):
    ingestor = Ingestor(settings, store, provider)
    segments = [
        {"start": 0.0, "end": 3.0, "text": "first thing"},
        {"start": 3.0, "end": 6.5, "text": "second thing"},
        {"start": 6.5, "end": 9.0, "text": "third thing"},
        {"start": 9.0, "end": 12.0, "text": "fourth thing"},
    ]
    ingestor.transcriber.transcribe = lambda path: segments  # type: ignore[assignment]
    chunks = ingestor._transcript_chunks(Path("audio/x.m4a"), "audio/x.m4a", "audio", [])

    assert len(chunks) == 2
    assert chunks[0]["start_s"] == 0.0 and chunks[0]["end_s"] == 6.5
    assert "first thing" in chunks[0]["text"] and "third thing" not in chunks[0]["text"]
    assert chunks[1]["start_s"] == 6.5
    assert chunks[0]["chunk_id"] != chunks[1]["chunk_id"]
    # the file and the time window are always in the text, so answers can cite them
    assert "audio/x.m4a" in chunks[0]["text"] and "00:00" in chunks[0]["text"]


def test_transcript_failure_is_recorded_not_raised(settings, store, provider):
    ingestor = Ingestor(settings, store, provider)

    def boom(path):
        raise RuntimeError("whisper exploded")

    ingestor.transcriber.transcribe = boom  # type: ignore[assignment]
    notes: list[str] = []
    chunks = ingestor._transcript_chunks(Path("audio/y.m4a"), "audio/y.m4a", "audio", notes)
    assert chunks == []
    assert notes and "transcription failed" in notes[0]
