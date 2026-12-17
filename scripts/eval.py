#!/usr/bin/env python3
"""Evaluation harness: ten questions over the sample media.

Two ways to run it.

    python scripts/eval.py                 # against the running stack (make up)
    python scripts/eval.py --offline       # no docker: in-process, fake provider

It reports, per question, whether the answer cited the right file and the right
timestamp, then prints citation accuracy and latency. Results are also written
to samples/eval/results.json so the README numbers can be reproduced.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

QUESTIONS_FILE = ROOT / "samples" / "eval" / "questions.json"
RESULTS_FILE = ROOT / "samples" / "eval" / "results.json"


# ------------------------------------------------------------------ scoring


def score(question: dict, response: dict) -> tuple[bool, str]:
    expect = question["expect"]
    status = response.get("status")
    citations = response.get("citations") or []

    if expect["kind"] == "no_answer":
        ok = status == "unknown" and not citations
        return ok, "said it does not know" if ok else f"status={status}, {len(citations)} citation(s)"

    if expect["kind"] == "clarify":
        ok = status == "clarify"
        return ok, "asked for clarification" if ok else f"status={status}"

    for cite in citations:
        if cite["rel_path"] != expect["file"]:
            continue
        if "t_start" not in expect:
            return True, f"{cite['rel_path']} (whole file)"
        start = cite.get("start_s")
        end = cite.get("end_s") if cite.get("end_s") is not None else start
        if start is None:
            continue
        if start <= expect["t_end"] and (end or start) >= expect["t_start"]:
            return True, f"{cite['rel_path']} @ {start:.0f}s"
    if not citations:
        return False, f"no citations (status={status})"
    return False, "cited " + ", ".join(
        f"{c['rel_path']}@{c.get('start_s')}" for c in citations[:3]
    )


# -------------------------------------------------------------- transports


class ApiTransport:
    def __init__(self, base: str) -> None:
        import httpx

        self.client = httpx.Client(base_url=base.rstrip("/"), timeout=180)
        health = self.client.get("/health").json()
        print(f"api {base} provider={health.get('provider')} embedder={health.get('embedder')}")
        media = self.client.get("/api/media").json()
        print(f"{len(media)} media item(s) indexed")
        if not media:
            raise SystemExit("nothing indexed yet - wait for ingest or POST /api/ingest")
        self.thread = None

    def ask(self, question: str) -> dict:
        payload = {"message": question, "thread_id": self.thread}
        body = self.client.post("/api/chat", json=payload).json()
        self.thread = body["thread_id"]
        return body


class OfflineTransport:
    """In-process: mongomock + fakeredis + the deterministic provider."""

    def __init__(self) -> None:
        try:
            import fakeredis
            import mongomock
        except ImportError:
            raise SystemExit(
                "offline mode needs the dev dependencies: "
                "pip install -r backend/requirements-dev.txt"
            )
        from app.agent import build_graph, run_turn
        from app.config import Settings
        from app.db import Store
        from app.ingest import Ingestor
        from app.providers import build_provider

        self.tmp = tempfile.mkdtemp(prefix="craon-eval-")
        self.settings = Settings(
            llm_provider="fake",
            ingest_dir=str(ROOT / "samples"),
            data_dir=self.tmp,
            ingest_on_startup=False,
            min_score=0.12,
            top_k=5,
        )
        self.store = Store(
            self.settings,
            mongo_client=mongomock.MongoClient(),
            redis_client=fakeredis.FakeRedis(decode_responses=True),
        )
        self.store.ensure_indexes()
        self.provider = build_provider(self.settings)
        self.graph = build_graph(self.store, self.provider, self.settings)
        self.run_turn = run_turn

        print("offline mode: fake provider, mongomock, fakeredis")
        started = time.time()
        job = Ingestor(self.settings, self.store, self.provider).run()
        print(
            f"ingested {len(job.get('media', []))} file(s) in {time.time() - started:.1f}s, "
            f"{len(job.get('errors', []))} error(s)"
        )
        for err in job.get("errors", []):
            print("  error:", err)
        self.thread = None

    def ask(self, question: str) -> dict:
        from app.agent import to_citations

        self.thread = self.thread or "eval"
        self.store.ensure_thread(self.thread, title="eval")
        started = time.time()
        state = self.run_turn(
            self.graph, self.store, self.settings, self.thread, question, None
        )
        retrieved = {c["chunk_id"]: c for c in (state.get("retrieved") or [])}
        cited = [retrieved[c] for c in (state.get("citation_ids") or []) if c in retrieved]
        return {
            "status": state.get("status"),
            "message": state.get("answer"),
            "citations": to_citations(cited),
            "latency_ms": int((time.time() - started) * 1000),
        }


# --------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000", help="base url of the API")
    parser.add_argument("--offline", action="store_true", help="run in-process, no docker")
    parser.add_argument("--out", default=str(RESULTS_FILE))
    args = parser.parse_args()

    questions = json.loads(QUESTIONS_FILE.read_text())["questions"]
    transport = OfflineTransport() if args.offline else ApiTransport(args.api)

    rows = []
    latencies = []
    for item in questions:
        started = time.time()
        response = transport.ask(item["question"])
        latency_ms = response.get("latency_ms") or int((time.time() - started) * 1000)
        latencies.append(latency_ms)
        ok, detail = score(item, response)
        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "expected": item["expect"],
                "status": response.get("status"),
                "passed": ok,
                "detail": detail,
                "latency_ms": latency_ms,
                "answer": (response.get("message") or "")[:200],
                "citations": [
                    {"rel_path": c["rel_path"], "start_s": c.get("start_s")} for c in response.get("citations") or []
                ],
            }
        )
        print(f"{'PASS' if ok else 'FAIL'}  {item['id']}  {item['question'][:52]:52s}  {detail}")

    passed = sum(1 for row in rows if row["passed"])
    total = len(rows)
    latencies_sorted = sorted(latencies)
    p50 = statistics.median(latencies_sorted)
    p95 = latencies_sorted[min(len(latencies_sorted) - 1, int(0.95 * len(latencies_sorted)))]

    summary = {
        "mode": "offline" if args.offline else "api",
        "questions": total,
        "passed": passed,
        "citation_accuracy": round(passed / total, 3),
        "latency_ms": {
            "p50": int(p50),
            "p95": int(p95),
            "max": int(max(latencies)),
            "mean": int(statistics.mean(latencies)),
        },
        "ran_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n")

    print()
    print(f"citation accuracy : {passed}/{total} = {summary['citation_accuracy'] * 100:.0f}%")
    print(f"latency           : p50 {summary['latency_ms']['p50']} ms, "
          f"p95 {summary['latency_ms']['p95']} ms, max {summary['latency_ms']['max']} ms")
    print(f"written to        : {args.out}")
    if passed < total:
        sys.exit(1)


if __name__ == "__main__":
    main()
