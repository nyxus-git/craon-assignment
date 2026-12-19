"""ffmpeg / ffprobe helpers: probe media and sample frames."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


class MediaError(RuntimeError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise MediaError(f"{cmd[0]} failed: {proc.stderr[-800:]}")
    return proc


def probe(path: Path) -> dict[str, Any]:
    proc = _run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_format", "-show_streams", str(path),
        ]
    )
    data = json.loads(proc.stdout or "{}")
    duration = float(data.get("format", {}).get("duration") or 0.0)
    width = height = None
    has_audio = False
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video" and width is None:
            width = stream.get("width")
            height = stream.get("height")
        if stream.get("codec_type") == "audio":
            has_audio = True
    return {"duration_s": duration, "width": width, "height": height, "has_audio": has_audio}


def extract_frames(
    path: Path, out_dir: Path, interval_s: float, max_frames: int, duration_s: float
) -> list[dict[str, Any]]:
    """Sample one frame every `interval_s` seconds, capped at `max_frames`.

    Returns frame_index (stable, = round(t / interval_s)), timestamp and file.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    frames: list[dict[str, Any]] = []
    if duration_s <= 0:
        return frames
    step = interval_s
    if duration_s > interval_s * max_frames and max_frames > 0:
        step = duration_s / max_frames
    count = min(max_frames, max(1, int(duration_s // step) + 1))
    for index in range(count):
        t = index * step
        if t >= duration_s:
            break
        dest = out_dir / f"{index:04d}.jpg"
        _run(
            [
                "ffmpeg", "-y", "-v", "error", "-ss", f"{t:.3f}", "-i", str(path),
                "-frames:v", "1", "-vf", "scale=512:-2", "-q:v", "4", str(dest),
            ]
        )
        if dest.exists():
            frames.append({"frame_index": index, "t": round(t, 2), "path": dest})
    return frames


def fmt_ts(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, sec = divmod(int(round(seconds)), 60)
    return f"{minutes:02d}:{sec:02d}"
