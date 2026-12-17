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

First run pulls three Ollama models (llama3.2:3b, nomic-embed-text, moondream)
in the `ollama-pull` job. Ingest starts as soon as the backend is up, so give it
a minute, then press **Rescan folder** in the sidebar if the library is empty.

```bash
make test        # 17 backend tests, in a throwaway container
make eval        # eval harness against the running stack
make down        # stop
make clean       # stop and delete volumes (index, models, conversations)
```

To add your own media, drop files into `samples/` (or point `INGEST_DIR` at
another folder in `docker-compose.yml`) and press **Rescan folder**.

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

Offline run, no docker, deterministic provider:

```
make eval-offline
```

| Metric | Result |
| --- | --- |
| Citation accuracy | 10 / 11 (91%) |
| Latency p50 / p95 / max | 6 ms / 18 ms / 18 ms |

Those numbers were produced with `--offline`, which uses the deterministic
`fake` provider and the hashing embedder: retrieval, chunking, the agent graph
and citation resolution are real, the language model is not. Full results are in
`samples/eval/results.json`.

The one failure is the honest one: **q09 ("which vehicle has low tyre
pressure?")** needs the *content* of `delivery_van.png`, and offline there is no
vision model, so that image's chunk is metadata only (filename and dimensions).
The other two image questions pass because their answers are in the filenames.
With the default docker stack the vision model supplies the caption and this
question should pass; I could not run Ollama here, so that is unverified. Run
`make eval` on your machine and put your own numbers in this table.

## What was verified, and what was not

Verified while building this (results, not claims):

- `pytest` - 17 tests pass: chunk ids, transcript grouping, retrieval scoring and
  scoping, all four agent branches, the approval gate (approve and reject),
  invented-citation dropping, the HTTP layer, and history surviving a restart.
- Ingest over `samples/`: 6 files, ffmpeg frame extraction, real faster-whisper
  transcripts, 0 errors, about 8 s.
- Eval harness end to end: 10/11 citation accuracy (table above).
- The API under uvicorn: `/health`, `/api/media`, `/api/chat` with citations, and
  HTTP range requests on the video (206 Partial Content, so seeking works).
- The MCP server: handshake and tool listing through a real MCP client.
- The UI in a headless browser: asked two questions, clicked a citation and the
  video seeked to 11.5 s, then ran the approval flow and the library went from 6
  files to 5.
- `next build` with type checking.

Not verified here, because this machine had no Docker, no local model and no API
key:

- **`docker compose up` was never run.** The compose file parses and the
  Dockerfiles mirror the install that was tested, but treat the first `make up`
  as the real test of the container path.
- **No real model was called.** Every run above used the deterministic `fake`
  provider. Prompt quality against llama3.2:3b, its JSON compliance, and
  moondream's image captions are untested. If a model returns malformed JSON the
  code falls back to the heuristic route, and an answer with no valid citation
  becomes "I don't know" rather than an error.

## Deliberately cut

Each of these was a choice to keep the working core small:

- **No upload endpoint.** The brief asks for local files without cloud storage;
  a watched folder is the simplest thing that satisfies it. The UI's "picker" is
  a checkbox list over what is indexed, plus a rescan button.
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
backend/tests/     17 tests: chunking, retrieval, routing, approvals, API, restart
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
| `POST` | `/api/ingest` | rescan the folder |
| `GET` | `/api/ingest/{job_id}` | ingest progress |
| `GET` | `/api/threads`, `/api/threads/{id}` | conversation history |
| `GET` | `/media/<path>`, `/frames/<path>` | playback (range requests) and thumbnails |
