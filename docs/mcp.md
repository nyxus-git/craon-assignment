# MCP

`backend/app/mcp_server.py` exposes three tools over stdio:

| Tool | Returns |
| --- | --- |
| `list_media()` | indexed files with modality, duration and chunk count |
| `search_media(query, top_k)` | matching chunks with path, timestamp and score |
| `ask(question, thread_id)` | a full agent turn: status, answer, citations |

`ask` can return `status: "unknown"` or `status: "clarify"`. Those are normal
answers, not errors.

## Running it

The server needs the same env as the API (Mongo, Redis, provider settings), so
the simplest way is inside the backend container:

```bash
docker compose exec backend python -m app.mcp_server
```

## Wiring a client

Any MCP client that supports stdio servers works. For a client configured with
JSON, the entry looks like this:

```json
{
  "mcpServers": {
    "media-assistant": {
      "command": "docker",
      "args": [
        "compose", "-f", "/absolute/path/to/craon-assignment/docker-compose.yml",
        "exec", "-T", "backend", "python", "-m", "app.mcp_server"
      ]
    }
  }
}
```

`-T` matters: without it compose allocates a TTY and the JSON-RPC stream gets
mangled.

To check it by hand, the MCP inspector does the handshake for you:

```bash
npx @modelcontextprotocol/inspector docker compose exec -T backend python -m app.mcp_server
```

## What is deliberately not here

- No HTTP/SSE transport, so the tools are not reachable over the network.
- No auth on the MCP surface: anything that can run the container can use it.
- No write tools. The approval-gated delete exists only in the HTTP API, so an
  MCP client cannot trigger a destructive action without going through the UI's
  approval flow.
