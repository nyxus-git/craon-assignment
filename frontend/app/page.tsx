"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "@/lib/api";
import type { ChatResponse, Citation, IngestProgress, MediaItem, PendingApproval, StoredMessage } from "@/lib/types";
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
  const [ingestProgress, setIngestProgress] = useState<IngestProgress | null>(null);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [selectSeq, setSelectSeq] = useState(0);
  const [decided, setDecided] = useState<string[]>([]);
  const endRef = useRef<HTMLDivElement | null>(null);

  const openCitation = useCallback((citation: Citation) => {
    setActiveCitation(citation);
    setSelectSeq((n) => n + 1);
  }, []);

  const previewMedia = useCallback(
    (item: MediaItem) => {
      const kind = item.modality === "image" ? "image" : item.modality === "audio" ? "transcript" : "frame";
      openCitation({
        chunk_id: `preview-${item.media_id}`,
        media_id: item.media_id,
        rel_path: item.rel_path,
        modality: item.modality,
        kind,
        url: `/media/${item.rel_path}`,
        start_s: item.modality === "image" ? null : 0,
        end_s: item.duration_s ?? null,
        frame_index: null,
        thumbnail_url: null,
        snippet: `Previewing ${item.rel_path} (${item.chunk_count} indexed chunk${item.chunk_count === 1 ? "" : "s"})`,
        label: item.rel_path,
      });
    },
    [openCitation],
  );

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
      if (response.citations.length) openCitation(response.citations[0]);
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

  async function pollIngest(jobId: string, filesTotal = 1) {
    const startedAt = Date.now();
    for (let i = 0; i < 1800; i += 1) {
      await new Promise((resolve) => setTimeout(resolve, i === 0 ? 250 : 1000));
      const job = await api.job(jobId);
      const total = Number(job.total ?? filesTotal) || 1;
      const done = Number(job.done ?? 0);
      const percent = Math.max(0, Math.min(100, Number(job.progress ?? Math.round((done / total) * 100))));
      const elapsedS = Math.max(0, Math.round((Date.now() - startedAt) / 1000));
      const etaS =
        percent >= 8 && percent < 100 && elapsedS >= 2
          ? Math.round((elapsedS * (100 - percent)) / percent)
          : null;
      setIngestProgress({
        phase: "processing",
        percent,
        label: String(job.stage ?? `ingest ${job.status}`),
        fileName: job.current ? String(job.current) : undefined,
        filesDone: done,
        filesTotal: total,
        elapsedS,
        etaS,
      });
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
    setIngestProgress({
      phase: "processing",
      percent: 0,
      label: "scanning folder...",
      filesDone: 0,
      filesTotal: Math.max(1, media.length),
      elapsedS: 0,
      etaS: null,
    });
    try {
      const { job_id } = await api.ingest();
      await pollIngest(job_id, Math.max(1, media.length));
      setIngestProgress(null);
    } catch (err) {
      setError((err as Error).message);
      setIngestProgress(null);
    } finally {
      setBusy(false);
    }
  }

  async function upload(files: FileList) {
    setBusy(true);
    setError(null);
    const totalFiles = files.length;
    const uploadStarted = Date.now();
    setIngestProgress({
      phase: "uploading",
      percent: 0,
      label: `Uploading ${totalFiles} file${totalFiles > 1 ? "s" : ""}...`,
      filesDone: 0,
      filesTotal: totalFiles,
      elapsedS: 0,
      etaS: null,
    });
    try {
      const { job_id } = await api.upload(files, (loaded, total) => {
        const pct = total > 0 ? Math.round((loaded / total) * 100) : 0;
        const elapsedS = Math.max(0, Math.round((Date.now() - uploadStarted) / 1000));
        const etaS = pct >= 5 && pct < 100 && elapsedS >= 1 ? Math.round((elapsedS * (100 - pct)) / pct) : null;
        const mb = (n: number) => `${(n / (1024 * 1024)).toFixed(1)} MB`;
        setIngestProgress({
          phase: "uploading",
          percent: pct,
          label: `Uploading ${mb(loaded)} / ${mb(total)}`,
          filesDone: 0,
          filesTotal: totalFiles,
          elapsedS,
          etaS,
        });
      });
      setIngestProgress({
        phase: "processing",
        percent: 2,
        label: "starting indexing...",
        filesDone: 0,
        filesTotal: totalFiles,
        elapsedS: 0,
        etaS: null,
      });
      await pollIngest(job_id, totalFiles);
      setIngestProgress(null);
    } catch (err) {
      setError((err as Error).message);
      setIngestProgress(null);
    } finally {
      setBusy(false);
    }
  }

  async function removeMedia(item: MediaItem) {
    if (busy) return;
    setError(null);
    try {
      await api.deleteMedia(item.media_id);
      setSelected((prev) => prev.filter((id) => id !== item.media_id));
      setActiveCitation((prev) => (prev?.media_id === item.media_id ? null : prev));
      await loadMedia();
    } catch (err) {
      setError((err as Error).message);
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
        onPreview={previewMedia}
        onDelete={(item) => void removeMedia(item)}
        busy={busy}
        progress={ingestProgress}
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
                      onClick={openCitation}
                    />
                  ))}
                </div>
              )}
              {message.approval &&
                !decided.includes(message.approval.approval_id) &&
                !messages
                  .slice(index + 1)
                  .some((m) => m.status === "action_done" || m.status === "action_cancelled") && (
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

      <MediaViewer citation={activeCitation} selectSeq={selectSeq} />
    </div>
  );
}
