export type Modality = "image" | "video" | "audio";

export interface MediaItem {
  media_id: string;
  rel_path: string;
  modality: Modality;
  size_bytes: number;
  duration_s: number | null;
  width: number | null;
  height: number | null;
  chunk_count: number;
  status: string;
  note: string | null;
  indexed_at: string | null;
}

export interface Citation {
  chunk_id: string;
  media_id: string;
  rel_path: string;
  modality: Modality;
  kind: "image" | "frame" | "transcript";
  url: string;
  start_s: number | null;
  end_s: number | null;
  frame_index: number | null;
  thumbnail_url: string | null;
  snippet: string;
  label: string;
}

export interface PendingApproval {
  approval_id: string;
  thread_id: string;
  action: string;
  summary: string;
  args: Record<string, unknown>;
}

export type ChatStatus =
  | "ok"
  | "clarify"
  | "unknown"
  | "awaiting_approval"
  | "action_done"
  | "action_cancelled";

export interface ChatResponse {
  thread_id: string;
  message: string;
  status: ChatStatus;
  citations: Citation[];
  approval: PendingApproval | null;
  intent: string | null;
  latency_ms: number | null;
  trace: string[];
}

export interface StoredMessage {
  role: "user" | "assistant";
  content: string;
  ts: number;
  status?: ChatStatus;
  citations?: Citation[];
  approval?: PendingApproval | null;
  latency_ms?: number;
}

export interface IngestProgress {
  phase: "uploading" | "processing";
  percent: number;
  label: string;
  fileName?: string;
  filesDone: number;
  filesTotal: number;
  elapsedS: number;
  etaS: number | null;
}
