"""The LangGraph agent.

    START -> route -+-> retrieve -> answer      (grounded answer with citations)
                    |            -> unknown     (retrieval found nothing usable)
                    +-> clarify                 (needs one question before searching)
                    +-> propose -> [human] -> execute | cancel

Routing is a single classification step, and every branch is explicit, so the
agent's decisions are inspectable in one graph and in the `trace` field the API
returns.

The approval gate: `propose` never performs the action. It records a pending
approval (persisted in Mongo) and returns. The graph is re-entered with
`approval_granted=True/False` to run `execute` or `cancel`. State lives in
Mongo, not in a process, so an approval survives a backend restart.
"""

from __future__ import annotations

import uuid
from typing import Any, TypedDict
from urllib.parse import quote

from langgraph.graph import END, START, StateGraph

from .config import Settings
from .db import Store
from .media import fmt_ts
from .providers import Classification, Provider, build_catalog, build_context, content_words
from .retrieval import search


class AgentState(TypedDict, total=False):
    thread_id: str
    question: str
    history: list[dict[str, Any]]
    media_ids: list[str] | None
    catalog: str
    intent: str
    reason: str
    media_filter: list[str]
    target_rel_path: str | None
    action: str | None
    retrieved: list[dict[str, Any]]
    answer: str
    citation_ids: list[str]
    status: str
    pending_action: dict[str, Any] | None
    approval_granted: bool | None
    trace: list[str]


# ---------------------------------------------------------------- citations


def to_citations(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Turn retrieved chunks into things the UI can click and seek to."""
    out = []
    for chunk in chunks:
        rel = chunk["rel_path"]
        url = "/media/" + quote(rel)
        if chunk.get("start_s") is not None and chunk["modality"] in ("video", "audio"):
            url += f"#t={chunk['start_s']:.1f}"
        if chunk["kind"] == "frame":
            label = f"{rel} @ {fmt_ts(chunk['start_s'])}"
        elif chunk["kind"] == "transcript":
            label = f"{rel} @ {fmt_ts(chunk['start_s'])}-{fmt_ts(chunk['end_s'])}"
        else:
            label = rel
        thumbnail = None
        if chunk.get("frame_path"):
            thumbnail = "/frames/" + quote(chunk["frame_path"])
        out.append(
            {
                "chunk_id": chunk["chunk_id"],
                "media_id": chunk["media_id"],
                "rel_path": rel,
                "modality": chunk["modality"],
                "kind": chunk["kind"],
                "url": url,
                "start_s": chunk.get("start_s"),
                "end_s": chunk.get("end_s"),
                "frame_index": chunk.get("frame_index"),
                "thumbnail_url": thumbnail,
                "snippet": chunk["text"][:280],
                "label": label,
            }
        )
    return out


# ------------------------------------------------------------------- graph


def build_graph(store: Store, provider: Provider, settings: Settings):
    def route(state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace") or [])
        # Re-entry for an approval decision: do not classify again.
        if state.get("pending_action") and state.get("approval_granted") is not None:
            trace.append("route: approval decision received")
            return {"intent": "sensitive", "trace": trace}

        catalog = state.get("catalog") or build_catalog(store.list_media(state.get("media_ids")))
        result: Classification = provider.classify(
            state["question"], state.get("history") or [], catalog
        )
        trace.append(f"route: {result.intent}" + (f" ({result.reason})" if result.reason else ""))
        return {
            "intent": result.intent,
            "reason": result.reason,
            "media_filter": result.media_filter,
            "target_rel_path": result.target_rel_path,
            "action": result.action,
            "catalog": catalog,
            "trace": trace,
        }

    def retrieve(state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace") or [])
        base_media_ids = state.get("media_ids")
        media_ids = base_media_ids
        filtered_by_router = False
        if state.get("media_filter"):
            scoped = []
            allowed = set(base_media_ids) if base_media_ids else None
            for rel in state["media_filter"]:
                doc = store.get_media_by_path(rel)
                if doc and (allowed is None or doc["media_id"] in allowed):
                    scoped.append(doc["media_id"])
            if scoped:
                media_ids = scoped
                filtered_by_router = True

        # Follow-ups ("what about the second one?") are too thin to embed on
        # their own, so fold in the previous question.
        query = state["question"]
        if len(content_words(query)) < 2:
            prior = [m for m in (state.get("history") or []) if m.get("role") == "user"]
            if prior:
                query = f"{prior[-1]['content']} {query}"
                trace.append("retrieve: widened query with previous turn")

        hits = search(
            store,
            provider,
            query,
            media_ids=media_ids,
            top_k=settings.top_k,
            min_score=settings.min_score,
        )
        if not hits and filtered_by_router:
            trace.append("retrieve: router media_filter had 0 hits, retrying unfiltered")
            hits = search(
                store,
                provider,
                query,
                media_ids=base_media_ids,
                top_k=settings.top_k,
                min_score=settings.min_score,
            )
        trace.append(f"retrieve: {len(hits)} chunks above {settings.min_score}")
        return {"retrieved": hits, "trace": trace}

    def answer(state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace") or [])
        chunks = state.get("retrieved") or []
        context = build_context(chunks)
        result = provider.answer(state["question"], context, state.get("history") or [])

        known = {c["chunk_id"]: c for c in chunks}
        # Drop citations the model invented: only retrieved ids count.
        valid = [cid for cid in result.citations if cid in known]
        invented = len(result.citations) - len(valid)
        if invented:
            trace.append(f"answer: dropped {invented} citation(s) not in the retrieved set")

        if not result.grounded or not valid or result.answer.strip().lower().startswith("i don't know"):
            trace.append("answer: ungrounded or no verifiable citation -> unknown")
            return {
                "answer": (
                    "I don't know. I found nothing in your media that supports an answer to that."
                ),
                "citation_ids": [],
                "status": "unknown",
                "trace": trace,
            }
        trace.append(f"answer: {len(valid)} citation(s)")
        return {
            "answer": result.answer,
            "citation_ids": valid,
            "status": "ok",
            "trace": trace,
        }

    def clarify(state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace") or []) + ["clarify: asked the user"]
        question = provider.clarify(state["question"], state.get("catalog") or "")
        return {"answer": question, "status": "clarify", "citation_ids": [], "trace": trace}

    def unknown(state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace") or []) + ["unknown: nothing in the library covers it"]
        indexed = len(store.list_media(state.get("media_ids")))
        return {
            "answer": (
                "I don't know. Nothing in the "
                f"{indexed} indexed file(s) answers that, and I won't guess."
            ),
            "citation_ids": [],
            "status": "unknown",
            "trace": trace,
        }

    def propose(state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace") or [])
        rel = state.get("target_rel_path")
        media = store.get_media_by_path(rel) if rel else None
        if media is None:
            trace.append("propose: could not match the request to a file")
            return {
                "answer": (
                    "That is a destructive action, but I could not tell which file you mean. "
                    "Name the file and I will ask for confirmation before removing it."
                ),
                "status": "clarify",
                "citation_ids": [],
                "trace": trace,
            }
        approval_id = uuid.uuid4().hex[:12]
        pending = {
            "approval_id": approval_id,
            "action": "delete_media",
            "args": {"media_id": media["media_id"], "rel_path": media["rel_path"]},
            "summary": (
                f"Remove '{media['rel_path']}' from the index "
                f"({media.get('chunk_count', 0)} chunks: frames, transcript, descriptions). "
                "The file on disk is not touched; re-ingest brings it back."
            ),
        }
        trace.append(f"propose: waiting for approval ({approval_id})")
        return {
            "answer": (
                f"This needs your confirmation first: {pending['summary']} "
                "Approve or reject in the panel."
            ),
            "status": "awaiting_approval",
            "citation_ids": [],
            "pending_action": pending,
            "trace": trace,
        }

    def execute(state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace") or [])
        pending = state.get("pending_action") or {}
        args = pending.get("args") or {}
        media_id = args.get("media_id")
        rel = args.get("rel_path")
        if not media_id:
            return {"answer": "Nothing to do - the approval has no target.", "status": "unknown", "trace": trace}
        removed = store.delete_media(media_id)
        trace.append(f"execute: deleted {rel} ({removed} chunks)")
        return {
            "answer": (
                f"Done. Removed '{rel}' from the index ({removed} chunks). "
                "The file on disk is untouched; re-ingest adds it back."
            ),
            "status": "action_done",
            "trace": trace,
        }

    def cancel(state: AgentState) -> dict[str, Any]:
        trace = list(state.get("trace") or []) + ["cancel: user rejected the action"]
        return {"answer": "Cancelled. Nothing was removed.", "status": "action_cancelled", "trace": trace}

    def after_route(state: AgentState) -> str:
        intent = state.get("intent")
        if intent == "sensitive":
            if state.get("approval_granted") is True:
                return "execute"
            if state.get("approval_granted") is False:
                return "cancel"
            return "propose"
        if intent == "clarify":
            return "clarify"
        return "retrieve"

    def after_retrieve(state: AgentState) -> str:
        return "answer" if state.get("retrieved") else "unknown"

    graph = StateGraph(AgentState)
    graph.add_node("route", route)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.add_node("clarify", clarify)
    graph.add_node("unknown", unknown)
    graph.add_node("propose", propose)
    graph.add_node("execute", execute)
    graph.add_node("cancel", cancel)

    graph.add_edge(START, "route")
    graph.add_conditional_edges(
        "route",
        after_route,
        {"retrieve": "retrieve", "clarify": "clarify", "propose": "propose",
         "execute": "execute", "cancel": "cancel"},
    )
    graph.add_conditional_edges("retrieve", after_retrieve, {"answer": "answer", "unknown": "unknown"})
    for node in ("answer", "clarify", "unknown", "propose", "execute", "cancel"):
        graph.add_edge(node, END)

    return graph.compile()


# ------------------------------------------------------------------- turns


def run_turn(
    graph: Any,
    store: Store,
    settings: Settings,
    thread_id: str,
    question: str,
    media_ids: list[str] | None = None,
) -> AgentState:
    history = store.history(thread_id, limit=settings.history_turns * 2)
    state: AgentState = {
        "thread_id": thread_id,
        "question": question,
        "history": history,
        "media_ids": media_ids,
        "approval_granted": None,
        "pending_action": None,
        "trace": [],
    }
    return graph.invoke(state)


def resume_approval(
    graph: Any,
    store: Store,
    settings: Settings,
    thread_id: str,
    approval: dict[str, Any],
    approved: bool,
) -> AgentState:
    history = store.history(thread_id, limit=settings.history_turns * 2)
    state: AgentState = {
        "thread_id": thread_id,
        "question": approval.get("summary", "approval decision"),
        "history": history,
        "media_ids": None,
        "approval_granted": approved,
        "pending_action": {
            "approval_id": approval["approval_id"],
            "action": approval.get("action"),
            "args": approval.get("args") or {},
            "summary": approval.get("summary", ""),
        },
        "intent": "sensitive",
        "trace": [],
    }
    return graph.invoke(state)
