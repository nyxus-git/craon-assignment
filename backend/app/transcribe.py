"""Speech to text with faster-whisper.

The model is loaded once per process and reused. If faster-whisper is not
installed the rest of the app still runs - ingest records a note on the media
item and skips transcript chunks.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any


class TranscriptionUnavailable(RuntimeError):
    pass


class Transcriber:
    def __init__(self, model_size: str, device: str, compute_type: str) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    from faster_whisper import WhisperModel
                except ImportError as exc:  # pragma: no cover - env dependent
                    raise TranscriptionUnavailable(
                        "faster-whisper is not installed"
                    ) from exc
                self._model = WhisperModel(
                    self.model_size, device=self.device, compute_type=self.compute_type
                )
            return self._model

    def transcribe(self, path: Path) -> list[dict[str, Any]]:
        model = self._load()
        segments, _info = model.transcribe(
            str(path), vad_filter=True, beam_size=1, condition_on_previous_text=False
        )
        out = []
        for seg in segments:
            text = (seg.text or "").strip()
            if text:
                out.append({"start": float(seg.start), "end": float(seg.end), "text": text})
        return out

    def available(self) -> bool:
        try:
            self._load()
            return True
        except TranscriptionUnavailable:
            return False
