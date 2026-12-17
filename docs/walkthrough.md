# Walkthrough

A short companion to the README: what each part does, what happens to a
question, and the three things to be ready to explain.

## The parts

| File | What it does |
| --- | --- |
| `backend/app/config.py` | Every setting, with a working default. Provider choice lives here. |
| `backend/app/db.py` | Mongo (media, chunks, threads, messages, approvals) and Redis (embedding cache, ingest job status). |
| `backend/app/providers.py` | Three interchangeable model backends behind three verbs: `classify`, `answer`, `describe_image`. Ollama, OpenAI-compatible, and a deterministic fake used by tests. |
| `backend/app/media.py` | ffprobe metadata, ffmpeg frame sampling. |
| `backend/app/transcribe.py` | faster-whisper, loaded once per process. |
| `backend/app/ingest.py` | Folder scan, one chunking path for images, video and audio, stable chunk ids, incremental skip. |
| `backend/app/retrieval.py` | Cosine search over chunk embeddings, with a Redis-backed embedding cache. |
| `backend/app/agent.py` | The LangGraph graph, citation resolution, and the two entry points `run_turn` and `resume_approval`. |
| `backend/app/main.py` | FastAPI routes, media serving, conversation persistence. |
| `backend/app/mcp_server.py` | Three MCP tools over stdio. |
| `frontend/app/page.tsx` | The whole UI: library picker, chat, approval card, citation chips, player. |
| `scripts/eval.py` | The harness, scoring and reporting. |
| `scripts/make_samples.py` | Generates the sample media with ffmpeg. |

## What happens to a question

Example: *"what is wrong with pump P-204?"*

1. **`POST /api/chat`** (`main.py`). Creates or reuses a thread, writes the user
   message to Mongo, and calls `run_turn`.
2. **`route`** (`agent.py`). Sends the question plus a catalog of indexed files
   to the provider's `classify`. Comes back `{"intent": "search", ...}`, or
   `clarify`, or `sensitive` for a destructive request. A conditional edge picks
   the next node.
3. **`retrieve`**. Embeds the question (cached in Redis by hash), scores every
   chunk, keeps the top 5 above `MIN_SCORE`. If nothing clears the threshold the
   graph goes to `unknown` instead of answering.
4. **`answer`**. The provider gets the retrieved chunks with their ids and must
   reply with `{answer, citations, grounded}`. Any citation id that was not in
   the retrieved set is dropped. No valid citation left means "I don't know".
5. **Back in `main.py`**. Citation ids resolve to chunk documents, which become
   `{rel_path, url, start_s, end_s, frame_index, thumbnail_url}`. The response is
   persisted, then returned with `latency_ms` and a `trace` of each decision.
6. **UI**. Renders the answer, a chip per citation, and seeks the player when a
   chip is clicked (`MediaViewer.tsx` sets `currentTime`). The video element
   streams from `/media/...`, which serves range requests, so seeking works.

For *"delete the inspection clip from the index"*: `route` returns `sensitive`,
`propose` writes an approval row and returns `awaiting_approval` with a summary.
The UI shows Approve / Reject. Approving calls `POST /api/chat/{id}/approval`,
which re-enters the graph with `approval_granted=true`, runs `execute`, and
deletes the media row and its chunks.

## Three things to be ready to explain

**1. How a citation is guaranteed to be real.**
The model never returns a path. It returns chunk ids, which only exist because
ingest wrote them with a stable id derived from the file path, chunk kind and
ordinal. After the model answers, the agent intersects its cited ids with the
retrieved set and drops everything else. If the intersection is empty the turn
becomes "I don't know". So a citation always resolves to a real file position,
and a hallucinated one cannot reach the UI. Cost: one set intersection per turn.

**2. Why the approval gate is a state, not an `interrupt()`.**
LangGraph's `interrupt()` needs a checkpointer, and an in-memory checkpointer
means a pending approval dies with the process. Here `propose` writes the
pending action to Mongo and ends the turn; approving re-enters the same graph
with `approval_granted=true` and the action runs. The graph is a pure function of
its state, so the decision can arrive minutes later, from a different request,
after a restart. The trade is that the graph is re-entered rather than resumed,
which is why `route` checks for an approval decision before classifying again.

**3. How "I don't know" is decided, and what it costs.**
Two independent gates: the router may choose it, and retrieval returns nothing
above `MIN_SCORE` for a question the library does not cover. The threshold is
the tuning knob: raise it and the assistant says it does not know more often,
lower it and it answers from weak matches. The eval measures this: q10 (off
topic) must say it does not know, and q05/q06 must still answer. A wrong
threshold shows up as a citation-accuracy drop, not as a vague answer.

Two smaller ones that come up: chunk ids are stable so citations survive
re-ingest, and the embedding cache in Redis makes a re-ingest of unchanged files
almost free.
