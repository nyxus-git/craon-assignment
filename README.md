# Multimedia analysis assistant

Ask questions across a folder of local images, videos and audio files. Answers
come back with citations to the exact file and timestamp, and the UI jumps the
player to that moment.

FastAPI + MongoDB + Redis backend, a LangGraph agent, an MCP server, and a
Next.js (TypeScript) UI. Everything runs locally with one command and no API key.

```
make up          # docker compose up --build
open http://localhost:3000
```

---

## What it does

- **Ingest from a folder, no upload.** `samples/` is mounted read-only at
  `/data/media`. On startup the backend walks it, samples video frames with
  ffmpeg, transcribes audio and video audio with faster-whisper, describes
  images with a vision model, and stores every chunk with its file path, a
  timestamp or frame index, and a stable chunk id.
- **Retrieval with citations.** Chunks are embedded and searched by cosine
  similarity. Every answer cites chunk ids; the API resolves those to a file
  plus a start/end time, which the UI turns into a seekable link.
- **LangGraph agent** that routes each question to search, clarify, or "I don't
  know", and stops at a human approval gate before one destructive action.
- **MCP server** so an external MCP client can use the same three capabilities.
- **Eval harness**: 11 questions over the sample media, reporting citation
  accuracy and latency.

## Run it

Requirements: Docker with Compose v2. Nothing else.

```bash
cp .env.example .env     # optional: the defaults already work
make up
```

| Service | URL |
| --- | --- |
| UI | http://localhost:3000 |
| API docs (OpenAPI) | http://localhost:8000/docs |
| Health | http://localhost:8000/health |

First run pulls three Ollama models (`llama3.2:3b`, `nomic-embed-text`, `moondream`)
in the `ollama-pull` job before `backend` starts, then runs initial ingest over
`samples/`. Give it a minute after `make up` finishes pulling models for Whisper
to transcribe and `moondream` to caption all files.

```bash
make test        # 20 backend tests, in a throwaway container
make eval        # eval harness against the running stack
make down        # stop
make clean       # stop and delete volumes (index, models, conversations)
```

To add your own media, click **Upload files** (or drag and drop) in the sidebar to store files locally in `/data/uploads` (`app_data` volume), or drop files into `samples/` (or point `INGEST_DIR` at another folder in `docker-compose.yml`) and press **Rescan**.

### Providers

`LLM_PROVIDER` picks the model backend; nothing else in the code changes.

| `LLM_PROVIDER` | What it uses | Key needed |
| --- | --- | --- |
| `ollama` (default) | local models over HTTP | no |
| `openai` | any OpenAI-compatible endpoint (`OPENAI_BASE_URL`) | `OPENAI_API_KEY` |
| `fake` | deterministic, no model at all | no |

`EMBEDDINGS` separately selects `ollama`, `openai`, or `hashing`. If an embedding
endpoint is unreachable the code falls back to the hashing embedder instead of
failing the ingest, and records that in the media note.

## How it works

```
                     +---------------- FastAPI ----------------+
  Next.js UI  ---->  | /api/chat   /api/media   /api/ingest     |
  (picker, chat,     | /media/<file>  /frames/<thumb>           |
   seekable cites)   +----+------------------+-----------------+
                          |                  |
                    LangGraph agent      Ingestor
                          |                  |
                  +-------+-------+     ffmpeg frames
                  |       |       |     faster-whisper
              retrieve  clarify  approve  vision captions
                  |                       |
                  +-------> MongoDB <-----+   chunks, media, threads,
                            (source of      messages, approvals
                             truth)         embeddings + cache
                            Redis
```

**Ingest** (`backend/app/ingest.py`). One code path, three media types:

| Media | Chunks |
| --- | --- |
| image | one chunk: path, dimensions, vision-model description |
| video | one chunk per sampled frame (`FRAME_INTERVAL_S`, max 12) + transcript chunks from the audio track |
| audio | transcript chunks grouped into ~8 s windows |

Chunk ids are `sha1("<path>|<kind>|<ordinal>")[:16]`, so re-ingesting the same
folder produces the same ids, and a citation recorded yesterday still resolves.
Files whose size and mtime are unchanged are skipped.

**Retrieval** (`retrieval.py`). Embeddings live on the chunk documents in Mongo.
A query embeds once (cached in Redis), then scores every chunk in Python and
keeps the top `TOP_K` above `MIN_SCORE`. Small library, no vector database
needed. Chunks from a different embedding model are skipped rather than compared
against the wrong vector space.

**Agent** (`agent.py`). Four branches, all explicit:

```
START -> route -+-> retrieve -> answer      grounded answer + citations
                |            -> unknown     nothing above the score threshold
                +-> clarify                 one question back to the user
                +-> propose -> [human] -> execute | cancel
```

Two things worth calling out:

- **"I don't know" is decided twice.** The router can choose it, and
  independently the retrieval gate returns nothing above `MIN_SCORE`. Then any
  citation the model returns that was not in the retrieved set is dropped, and
  an answer with no surviving citation becomes "I don't know". A model cannot
  talk its way past the gate.
- **The approval gate is state, not a stack frame.** `propose` records a pending
  approval in Mongo and returns. The graph is re-entered with
  `approval_granted=true/false` to run `execute` or `cancel`. So an approval
  survives a backend restart, which `interrupt()` + an in-memory checkpointer
  would not.

The sensitive action is **removing a media item from the index**. It is
destructive to the index, reversible only by re-ingest, and needs no external
account, which makes it safe to demo. The file on disk is never touched.

**Conversation** lives in Mongo (`threads`, `messages`). Every turn is persisted
before the response is returned, so a reload or a `docker compose restart
backend` keeps the thread; the UI reopens the most recent one on load.

**MCP** (`mcp_server.py`) exposes `list_media`, `search_media` and `ask` over
stdio. See [docs/mcp.md](docs/mcp.md).

## Evaluation

`scripts/eval.py` asks 11 questions over the generated sample media and checks,
per question, whether the answer cited the expected file and a timestamp inside
the expected window. It also covers one off-library question (must say it does
not know) and one ambiguous one (must ask for clarification).

Measured live run against Docker Compose (`Ollama` on CPU):

- **Machine**: Intel Core i7-14700HX (28 CPUs, 15 GiB RAM, Linux x86_64; Ollama running on CPU)
- **Models**: `llama3.2:3b` (chat/router), `nomic-embed-text` (768-dim embeddings), `moondream` (vision), `faster-whisper` `base` (`cpu`, `int8`)

```bash
make eval
```

| Metric | Result |
| --- | --- |
| Citation accuracy | 11 / 11 (100%) |
| Latency per query (p50 / p95 / max) | 7743 ms / 11070 ms / 11070 ms |
| Ingest (warm full re-ingest, 6 files) | 43.42 s total (7.24 s / file) |
| Ingest (cold first run incl. Whisper `base` download) | 207.47 s total (34.58 s / file) |

Full results are in `samples/eval/results.json`.

## What was verified

Verified against the live Docker Compose stack (`make up`):

- `make test` - 20/20 backend tests pass in a throwaway container (`mongomock` + `fakeredis` + `FakeProvider`).
- `Ingest` over `samples/` with real models: 6 files, 20 chunks, 0 errors (`ffmpeg` frame sampling, `faster-whisper` `base` transcripts, `moondream` captions on all 3 images and 10 video frames, 768-dim `ollama:nomic-embed-text` vectors).
- `make eval` end to end against `http://localhost:8000`: 11/11 (100%) citation accuracy, p50 7743 ms, p95 11070 ms (table above).
- MCP server (`python -m app.mcp_server` inside `backend`): stdio initialize, `list_tools` (`list_media`, `search_media`, `ask`), and `list_media` call succeeded.
- UI (`http://localhost:3000`):
  - Multi-file local upload (`POST /api/upload` → `/data/uploads`) and sidebar **Open** preview + video citation seeking (`206 Partial Content`).
  - Off-library questions refuse cleanly (`"I don't know"` with 0 citations at `MIN_SCORE=0.50`).
  - Follow-ups like `"and the other one"` return `CLARIFY` with 0 citations.
  - `"delete the inspection clip from the index"` opens the approval panel; **Reject** leaves all 6 library items intact, and `docker compose restart backend` preserves thread history in MongoDB.

## Deliberately kept minimal

Each of these was a choice to keep the working core small:

- **Local storage only.** Both `samples/` (`/data/media`) and browser uploads (`/data/uploads` in the `app_data` volume) stay local—no cloud object storage.
- **No vector database.** Cosine over chunks in Python. Fine at this size;
  a real deployment would move to an index.
- **No cross-encoder reranking, no query rewriting.** One retrieval pass.
- **Approval is one action, not a policy engine.** A single documented sensitive
  action, as the brief allows.
- **Frame descriptions are per sampled frame, not per scene.** Scene detection
  would be better and is more work than it is worth here.
- **No auth.** Single user, local only.
- **MCP is stdio only.** No HTTP transport, no auth on it.

## Repository layout

```
backend/app/       config, db, providers, ingest, retrieval, agent, main, mcp_server
backend/tests/     20 tests: chunking, retrieval, routing, approvals, upload, API, restart
frontend/          Next.js app router UI (picker, chat, citation chips, viewer)
scripts/           make_samples.py (ffmpeg media generator), eval.py
samples/           generated images, video, audio + eval questions and results
docs/              walkthrough.md (how a question becomes a cited answer), mcp.md
```

Every media file in `samples/` is generated by `scripts/make_samples.py` with
ffmpeg plus a local TTS, so nothing copyrighted ships here. Rebuild them with
`make samples`.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `POST` | `/api/chat` | ask a question, optionally scoped to `media_ids` |
| `POST` | `/api/chat/{thread_id}/approval` | approve or reject a pending action |
| `GET` | `/api/media` | what is indexed |
| `DELETE` | `/api/media/{media_id}` | delete an uploaded file (or unindex a sample) + its chunks/frames |
| `POST` | `/api/upload` | upload local media files into `/data/uploads` and index them |
| `POST` | `/api/ingest` | rescan the folder |
| `GET` | `/api/ingest/{job_id}` | ingest progress |
| `GET` | `/api/threads`, `/api/threads/{id}` | conversation history |
| `GET` | `/media/<path>`, `/frames/<path>` | playback (range requests) and thumbnails |
