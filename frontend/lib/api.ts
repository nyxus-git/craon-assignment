import type { ChatResponse, MediaItem, StoredMessage } from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE?.replace(/\/$/, "") ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    cache: "no-store",
  });
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`${response.status}: ${text.slice(0, 300)}`);
  }
  return (await response.json()) as T;
}

export const api = {
  media: () => request<MediaItem[]>("/api/media"),
  deleteMedia: (mediaId: string) =>
    request<{
      deleted: boolean;
      media_id: string;
      rel_path: string;
      deleted_chunks: number;
      file_removed: boolean;
    }>(`/api/media/${encodeURIComponent(mediaId)}`, { method: "DELETE" }),
  health: () => request<Record<string, unknown>>("/health"),
  threads: () =>
    request<{ thread_id: string; title: string; updated_at: number }[]>("/api/threads"),
  thread: (id: string) =>
    request<{ thread: { thread_id: string }; messages: StoredMessage[] }>(`/api/threads/${id}`),
  ingest: () => request<{ job_id: string }>("/api/ingest", { method: "POST" }),
  upload: (
    files: FileList | File[],
    onProgress?: (loaded: number, total: number) => void,
  ) =>
    new Promise<{ job_id: string; uploaded: string[] }>((resolve, reject) => {
      const form = new FormData();
      Array.from(files).forEach((file) => form.append("files", file));
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${API_BASE}/api/upload`);
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && onProgress) {
          onProgress(event.loaded, event.total);
        }
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText) as { job_id: string; uploaded: string[] });
          } catch {
            reject(new Error("Invalid JSON from upload endpoint"));
          }
        } else {
          reject(new Error(`${xhr.status}: ${xhr.responseText.slice(0, 300)}`));
        }
      };
      xhr.onerror = () => reject(new Error("Network error during upload"));
      xhr.send(form);
    }),
  job: (id: string) => request<Record<string, unknown>>(`/api/ingest/${id}`),
  chat: (message: string, threadId: string | null, mediaIds: string[]) =>
    request<ChatResponse>("/api/chat", {
      method: "POST",
      body: JSON.stringify({
        message,
        thread_id: threadId,
        media_ids: mediaIds.length ? mediaIds : null,
      }),
    }),
  decide: (threadId: string, approvalId: string, approved: boolean) =>
    request<ChatResponse>(`/api/chat/${threadId}/approval`, {
      method: "POST",
      body: JSON.stringify({ approval_id: approvalId, approved }),
    }),
};

export function mediaUrl(relPath: string): string {
  return `${API_BASE}/media/${relPath.split("/").map(encodeURIComponent).join("/")}`;
}

export function frameUrl(path: string): string {
  return `${API_BASE}/frames/${path}`;
}
