#!/usr/bin/env python3
"""Generate the sample media that ships with the repo.

Nothing copyrighted is committed: every image, video and audio file here is
synthesised from scratch with ffmpeg (plus a local neural TTS for the speech
tracks). Re-run this script to rebuild samples/ from zero.

    python scripts/make_samples.py

Speech synthesis is the only step that is not pure ffmpeg. The script tries, in
order: the `piper` binary, the `piper` python module, ffmpeg's `flite` filter,
and finally a silent track (with a warning). The generated wav/mp4/m4a files are
committed, so a reviewer never has to run this script or download a voice model.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
CACHE = ROOT / ".cache" / "tts"

VOICE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/"
    "lessac/medium/en_US-lessac-medium.onnx"
)
VOICE_JSON_URL = VOICE_URL + ".json"

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
]


def log(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "command failed:\n  " + " ".join(cmd) + "\n" + proc.stderr[-2000:]
        )


def font_path() -> str:
    env = os.environ.get("SAMPLE_FONT")
    if env and Path(env).exists():
        return env
    for cand in FONT_CANDIDATES:
        if Path(cand).exists():
            return cand
    raise SystemExit(
        "no usable .ttf font found; set SAMPLE_FONT=/path/to/font.ttf and re-run"
    )


def duration(path: Path) -> float:
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return float(out)


# ---------------------------------------------------------------- speech (TTS)


def _piper_model() -> tuple[Path, Path] | None:
    model = CACHE / "en_US-lessac-medium.onnx"
    config = CACHE / "en_US-lessac-medium.onnx.json"
    if model.exists() and config.exists():
        return model, config
    CACHE.mkdir(parents=True, exist_ok=True)
    try:
        log("  downloading voice model (one time, ~63 MB)")
        for url, dest in ((VOICE_URL, model), (VOICE_JSON_URL, config)):
            urllib.request.urlretrieve(url, dest)
        return model, config
    except Exception as exc:  # no network, no model: caller falls back
        log(f"  voice model unavailable: {exc}")
        return None


def speak(text: str, out_wav: Path) -> bool:
    """Render `text` to a wav. Returns True when real speech was produced."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)

    model = _piper_model()
    if model is not None:
        onnx, _ = model
        for cmd in (
            ["piper", "-m", str(onnx), "-f", str(out_wav)],
            [sys.executable, "-m", "piper", "-m", str(onnx), "-f", str(out_wav)],
        ):
            if shutil.which(cmd[0]) is None and cmd[0] != sys.executable:
                continue
            try:
                proc = subprocess.run(
                    cmd, input=text + "\n", capture_output=True, text=True, timeout=300
                )
                if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000:
                    return True
            except Exception:
                pass

    # ffmpeg's flite filter is a decent fallback on builds that include it.
    try:
        run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"flite=text='{text}':voice=slt",
                str(out_wav),
            ]
        )
        return True
    except Exception:
        pass

    log("  WARNING: no TTS available, writing a silent track instead")
    run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=22050:cl=mono",
            "-t",
            str(max(6, len(text) / 14)),
            str(out_wav),
        ]
    )
    return False


# ------------------------------------------------------------------- images


def make_image(name: str, title: str, lines: list[str], bg: str, accent: str) -> Path:
    font = font_path()
    out = SAMPLES / "images" / name
    filters = [
        f"drawbox=x=0:y=0:w=960:h=8:color={accent}:t=fill",
        f"drawbox=x=60:y=150:w=12:h=300:color={accent}:t=fill",
        f"drawtext=fontfile={font}:text='{title}':x=110:y=170:fontsize=46:fontcolor=white",
    ]
    y = 260
    for line in lines:
        filters.append(
            f"drawtext=fontfile={font}:text='{line}':x=110:y={y}:fontsize=30:fontcolor=0xd8dee9"
        )
        y += 56
    filters.append(
        f"drawbox=x=110:y=440:w=520:h=6:color={accent}:t=fill"
    )
    run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={bg}:s=960x540",
            "-vf",
            ",".join(filters),
            "-frames:v",
            "1",
            str(out),
        ]
    )
    return out


# -------------------------------------------------------------------- video


def make_video(
    name: str,
    phases: list[tuple[float, float, str, str]],
    narration: str,
    seconds: float,
) -> Path:
    """phases: (start, end, headline, subline) rendered on screen."""
    font = font_path()
    out = SAMPLES / "video" / name
    wav = CACHE / (out.stem + ".wav")
    spoken = speak(narration, wav)

    total = max(seconds, (duration(wav) + 1.5) if spoken else seconds)

    draw = []
    for start, end, head, sub in phases:
        window = f"between(t,{start},{end})"
        draw.append(
            f"drawtext=fontfile={font}:text='{head}':x=40:y=60:fontsize=30:"
            f"fontcolor=white:enable='{window}'"
        )
        draw.append(
            f"drawtext=fontfile={font}:text='{sub}':x=40:y=110:fontsize=24:"
            f"fontcolor=0x9ad1ff:enable='{window}'"
        )
    # something that moves, so consecutive frames are not identical
    draw.append(
        "drawbox=x='mod(t*90,560)':y=250:w=70:h=70:color=0x39a0ff@0.85:t=fill"
    )
    draw.append(
        "drawbox=x=40:y=330:w='min(560,60+t*20)':h=10:color=0x39a0ff@0.9:t=fill"
    )

    base = (
        ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"color=c=0x0f1620:s=640x360:r=12:d={total:.2f}"]
        + (["-i", str(wav)] if spoken else [])
        + ["-vf", ",".join(draw), "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-pix_fmt", "yuv420p"]
    )
    if spoken:
        base += ["-af", f"apad=whole_dur={total:.2f}", "-c:a", "aac", "-b:a", "64k", "-shortest"]
    else:
        base += ["-f", "lavfi", "-i", f"anullsrc=r=22050:cl=mono", "-shortest", "-c:a", "aac", "-b:a", "64k"]
    run(base + [str(out)])
    return out


# -------------------------------------------------------------------- audio


def make_audio(name: str, narration: str) -> Path:
    out = SAMPLES / "audio" / name
    wav = CACHE / (out.stem + ".wav")
    speak(narration, wav)
    run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(wav),
            "-c:a",
            "aac",
            "-b:a",
            "64k",
            str(out),
        ]
    )
    return out


# ---------------------------------------------------------------------- eval


QUESTIONS = [
    {
        "id": "q01",
        "question": "What problem was found on the conveyor belt inspection?",
        "expect": {"kind": "citation", "file": "video/inspection_clip.mp4", "t_start": 0, "t_end": 24},
    },
    {
        "id": "q02",
        "question": "At what point in the clip is the belt tension checked?",
        "expect": {"kind": "citation", "file": "video/inspection_clip.mp4", "t_start": 3, "t_end": 12},
    },
    {
        "id": "q03",
        "question": "What happened after the defect was logged?",
        "expect": {"kind": "citation", "file": "video/inspection_clip.mp4", "t_start": 14, "t_end": 24},
    },
    {
        "id": "q04",
        "question": "What must be worn before entering the warehouse floor?",
        "expect": {"kind": "citation", "file": "video/training_clip.mp4", "t_start": 0, "t_end": 16},
    },
    {
        "id": "q05",
        "question": "What is wrong with pump P-204?",
        "expect": {"kind": "citation", "file": "audio/standup_notes.m4a", "t_start": 0, "t_end": 10},
    },
    {
        "id": "q06",
        "question": "When is the maintenance booked for the pump?",
        "expect": {"kind": "citation", "file": "audio/standup_notes.m4a", "t_start": 4, "t_end": 16},
    },
    {
        "id": "q07",
        "question": "Which shelf holds the inventory count?",
        "expect": {"kind": "citation", "file": "images/warehouse_shelf.png"},
    },
    {
        "id": "q08",
        "question": "When is the lab bench calibration due?",
        "expect": {"kind": "citation", "file": "images/lab_bench.png"},
    },
    {
        "id": "q09",
        "question": "Which vehicle has low tyre pressure?",
        "expect": {"kind": "citation", "file": "images/delivery_van.png"},
    },
    {
        "id": "q10",
        "question": "What is the capital city of France?",
        "expect": {"kind": "no_answer"},
    },
    {
        "id": "q11",
        "question": "And the other one?",
        "expect": {"kind": "clarify"},
    },
]


def main() -> None:
    for sub in ("images", "video", "audio", "eval"):
        (SAMPLES / sub).mkdir(parents=True, exist_ok=True)

    log("images")
    make_image(
        "warehouse_shelf.png",
        "WAREHOUSE A",
        ["SHELF 12 - INVENTORY COUNT", "PALLET COUNT 340 UNITS", "AUDIT DUE 22 DEC"],
        "0x101820",
        "0x39a0ff",
    )
    make_image(
        "lab_bench.png",
        "LAB BENCH 3",
        ["CALIBRATION DUE 20 DEC", "TECHNICIAN R MANE", "TOLERANCE 0.02 MM"],
        "0x1a1410",
        "0xf0a03c",
    )
    make_image(
        "delivery_van.png",
        "DELIVERY VAN 42",
        ["ROUTE NORTH", "TYRE PRESSURE LOW", "NEXT SERVICE 04 JAN"],
        "0x0f1a14",
        "0x4ade80",
    )

    log("video")
    make_video(
        "inspection_clip.mp4",
        [
            (0, 6, "CONVEYOR BELT INSPECTION", "LINE 3 - SHIFT START"),
            (6, 12, "STEP 1 - BELT TENSION CHECK", "TENSION WITHIN LIMIT"),
            (12, 18, "STEP 2 - CRACKED ROLLER FOUND", "ROLLER 7 FLAGGED"),
            (18, 24, "STEP 3 - DEFECT LOGGED", "BELT STOPPED"),
        ],
        "Conveyor belt inspection on line three. At six seconds the technician "
        "checks the belt tension and it is within the limit. At twelve seconds a "
        "cracked roller is found on roller seven and flagged. At eighteen seconds "
        "the defect is logged and the belt is stopped.",
        24,
    )
    make_video(
        "training_clip.mp4",
        [
            (0, 5, "SAFETY TRAINING - MODULE 2", "WAREHOUSE FLOOR"),
            (5, 11, "REQUIRED EQUIPMENT", "HI VIS VEST AND HARD HAT"),
            (11, 16, "FORKLIFT RULE", "NEVER WALK BEHIND A REVERSING TRUCK"),
        ],
        "Safety training module two. Before entering the warehouse floor, put on "
        "the high visibility vest and the hard hat. Never walk behind a reversing "
        "forklift.",
        16,
    )

    log("audio")
    make_audio(
        "standup_notes.m4a",
        "Morning standup on Thursday. Pump P two oh four is showing vibration "
        "above the limit. Maintenance booked it for Friday at nine. The coolant "
        "line was replaced last week and is holding pressure. Delivery van forty "
        "two needs a new rear sensor.",
    )

    log("eval questions")
    (SAMPLES / "eval" / "questions.json").write_text(
        json.dumps({"questions": QUESTIONS}, indent=2) + "\n"
    )

    total = 0
    for path in sorted(SAMPLES.rglob("*")):
        if path.is_file():
            total += path.stat().st_size
    log(f"done - {total / 1024:.0f} KB of sample media in {SAMPLES}")


if __name__ == "__main__":
    main()
