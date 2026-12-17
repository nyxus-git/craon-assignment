"""MCP server exposing the assistant to an external MCP client.

Three tools, over stdio:

    list_media()                  - what is indexed
    search_media(query, top_k)    - retrieval only, returns citable chunks
    ask(question)                 - full agent turn with citations

Run it:  python -m app.mcp_server
docs/mcp.md shows how to wire it into an MCP client.
"""

from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP

from .agent import build_graph, run_turn, to_citations
from .config import get_settings
from .db import Store
from .providers import build_provider
from .retrieval import search

mcp = FastMCP("craon-media-assistant")

_state: dict[str, Any] = {}


def _deps() -> tuple[Store, Any, Any, Any]:
    """Lazy singletons so the server starts fast and reuses the API's config."""
    if not _state:
        settings = get_settings()
        store = Store(settings)
        provider = build_provider(settings)
        graph = build_graph(store, provider, settings)
        _state.update(settings=settings, store=store, provider=provider, graph=graph)
    return _state["store"], _state["provider"], _state["graph"], _state["settings"]


@mcp.tool()
def list_media() -> str:
    """List the media files the assistant has indexed, with duration and chunk count."""
    store, _, _, _ = _deps()
    return json.dumps(
        [
            {
                "media_id": m["media_id"],
                "path": m["rel_path"],
                "modality": m["modality"],
                "duration_s": m.get("duration_s"),
                "chunks": m.get("chunk_count", 0),
            }
            for m in store.list_media()
        ],
        indent=2,
    )


@mcp.tool()
def search_media(query: str, top_k: int = 5) -> str:
    """Search the indexed media. Returns matching chunks with file path and timestamp."""
    store, provider, _, settings = _deps()
    hits = search(store, provider, query, top_k=top_k, min_score=settings.min_score)
    return json.dumps(
        [
            {
                "chunk_id": c["chunk_id"],
                "path": c["rel_path"],
                "modality": c["modality"],
                "start_s": c.get("start_s"),
                "end_s": c.get("end_s"),
                "score": c.get("score"),
                "text": c["text"],
            }
            for c in hits
        ],
        indent=2,
    )


@mcp.tool()
def ask(question: str, thread_id: str = "mcp") -> str:
    """Ask a question about the indexed media. Returns the answer plus citations.

    The agent may reply that it does not know, or ask for clarification, instead
    of answering. Both are normal outcomes, not errors.
    """
    store, _, graph, settings = _deps()
    store.ensure_thread(thread_id, title=question[:60])
    store.add_message(thread_id, "user", question)
    state = run_turn(graph, store, settings, thread_id, question, None)
    retrieved = {c["chunk_id"]: c for c in (state.get("retrieved") or [])}
    cited = [retrieved[cid] for cid in (state.get("citation_ids") or []) if cid in retrieved]
    store.add_message(thread_id, "assistant", state.get("answer", ""), status=state.get("status"))
    return json.dumps(
        {
            "status": state.get("status"),
            "answer": state.get("answer"),
            "citations": to_citations(cited),
            "trace": state.get("trace"),
        },
        indent=2,
    )


if __name__ == "__main__":
    mcp.run()
