"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { ChatResponse, Citation, MediaItem, PendingApproval, StoredMessage } from "@/lib/types";
import { ApprovalCard } from "@/components/ApprovalCard";
import { CitationChip } from "@/components/CitationChip";
import { MediaLibrary } from "@/components/MediaLibrary";
import { MediaViewer } from "@/components/MediaViewer";

type Message = StoredMessage & { approval?: PendingApproval | null };

export default function Page() {
  const [media, setMedia] = useState<MediaItem[]>([]);
  const [selected, setSelected] = useState<string[]>([]);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [deciding, setDeciding] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [decided, setDecided] = useState<string[]>([]);
  const endRef = useRef<HTMLDivElement | null>(null);

  const loadMedia = useCallback(async () => {
    try {
      setMedia(await api.media());
    } catch (err) {
      setError(`Cannot reach the API: ${(err as Error).message}`);
    }
  }, []);

  // On load, reopen the most recent conversation. History lives in Mongo, so a
  // page reload or a backend restart picks up where it left off.
  useEffect(() => {
    void loadMedia();
    (async () => {
      try {
        const threads = await api.threads();
        if (!threads.length) return;
        const latest = threads[0];
        const payload = await api.thread(latest.thread_id);
        setThreadId(latest.thread_id);
        setMessages(payload.messages as Message[]);
      } catch {
        /* first run: no threads yet */
      }
    })();
  }, [loadMedia]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const toggle = (id: string) =>
    setSelected((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));

  const selectAll = (all: boolean) => setSelected(all ? media.map((m) => m.media_id) : []);

  async function send() {
    const question = input.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);
    setError(null);
    setMessages((prev) => [...prev, { role: "user", content: question, ts: Date.now() / 1000 }]);
    try {
      const response: ChatResponse = await api.chat(question, threadId, selected);
      setThreadId(response.thread_id);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: response.message,
          ts: Date.now() / 1000,
          status: response.status,
          citations: response.citations,
          approval: response.approval,
          latency_ms: response.latency_ms ?? undefined,
        },
      ]);
      if (response.citations.length) setActiveCitation(response.citations[0]);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  async function decide(approval: PendingApproval, approved: boolean) {
    if (!threadId || deciding) return;
    setDeciding(true);
    setError(null);
    try {
      const response = await api.decide(threadId, approval.approval_id, approved);
      setDecided((prev) => [...prev, approval.approval_id]);
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: response.message,
          ts: Date.now() / 1000,
          status: response.status,
          citations: response.citations,
        },
      ]);
      void loadMedia();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setDeciding(false);
    }
  }

  async function pollIngest(jobId: string) {
    for (let i = 0; i < 240; i += 1) {
      await new Promise((resolve) => setTimeout(resolve, 1000));
      const job = await api.job(jobId);
      setIngestStatus(`ingest ${job.status} ${job.done ?? 0}/${job.total ?? 0}`);
      if (job.status === "done" || job.status === "error") {
        if (job.status === "error") setError(String(job.error ?? "ingest failed"));
        break;
      }
    }
    await loadMedia();
  }

  async function ingest() {
    setBusy(true);
    setError(null);
    setIngestStatus("scanning...");
    try {
      const { job_id } = await api.ingest();
      await pollIngest(job_id);
      setIngestStatus(null);
    } catch (err) {
      setError((err as Error).message);
      setIngestStatus(null);
    } finally {
      setBusy(false);
    }
  }

  async function upload(files: FileList) {
    setBusy(true);
    setError(null);
    setIngestStatus(`uploading ${files.length} file${files.length > 1 ? "s" : ""}...`);
    try {
      const { job_id } = await api.upload(files);
      setIngestStatus("indexing uploaded files...");
      await pollIngest(job_id);
      setIngestStatus(null);
    } catch (err) {
      setError((err as Error).message);
      setIngestStatus(null);
    } finally {
      setBusy(false);
    }
  }

  function newChat() {
    setThreadId(null);
    setMessages([]);
    setActiveCitation(null);
  }

  const scopeLabel = useMemo(
    () =>
      selected.length === 0
        ? "whole library"
        : `${selected.length} selected file${selected.length > 1 ? "s" : ""}`,
    [selected],
  );

  return (
    <div className="shell">
      <MediaLibrary
        media={media}
        selected={selected}
        onToggle={toggle}
        onSelectAll={selectAll}
        onIngest={ingest}
        onUpload={upload}
        busy={busy}
        status={ingestStatus}
      />

      <main className="chat">
        <div className="chat-head">
          <div>
            <div className="title">Ask about your media</div>
            <div className="sub">Searching {scopeLabel}</div>
          </div>
          <button className="btn ghost" onClick={newChat}>
            New chat
          </button>
        </div>

        <div className="messages">
          {messages.length === 0 && (
            <div className="empty-state">
              <strong>Ask something across your files.</strong>
              Try &quot;what is wrong with the pump?&quot;, &quot;which vehicle has low tyre
              pressure?&quot;, or &quot;delete the inspection clip from the index&quot; to see the
              approval step.
            </div>
          )}
          {messages.map((message, index) => (
            <div key={`${message.ts}-${index}`} className={`msg ${message.role}`}>
              <div className="bubble">{message.content}</div>
              {message.citations && message.citations.length > 0 && (
                <div className="citations">
                  {message.citations.map((citation) => (
                    <CitationChip
                      key={citation.chunk_id}
                      citation={citation}
                      onClick={setActiveCitation}
                    />
                  ))}
                </div>
              )}
              {message.approval && !decided.includes(message.approval.approval_id) && (
                <ApprovalCard
                  approval={message.approval}
                  busy={deciding}
                  onDecide={(approved) => void decide(message.approval as PendingApproval, approved)}
                />
              )}
              {message.role === "assistant" && message.status && (
                <div className="msg-meta">
                  <span className="badge">{message.status.replace("_", " ")}</span>
                  {message.latency_ms != null && <span>{message.latency_ms} ms</span>}
                </div>
              )}
            </div>
          ))}
          <div ref={endRef} />
        </div>

        {error && <div className="error">{error}</div>}

        <div className="composer">
          <textarea
            value={input}
            placeholder="Ask a question about the selected files..."
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                void send();
              }
            }}
          />
          <button className="btn" onClick={() => void send()} disabled={busy || !input.trim()}>
            {busy ? <span className="spinner" /> : "Ask"}
          </button>
        </div>
      </main>

      <MediaViewer citation={activeCitation} />
    </div>
  );
}
