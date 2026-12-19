"use client";

import { useRef, useState } from "react";
import type { MediaItem } from "@/lib/types";

const ICON: Record<string, string> = { image: "IMG", video: "VID", audio: "AUD" };

function describe(item: MediaItem): string {
  const bits = [ICON[item.modality] ?? item.modality, `${item.chunk_count} chunks`];
  if (item.duration_s) bits.push(`${Math.round(item.duration_s)}s`);
  if (item.width && item.height) bits.push(`${item.width}x${item.height}`);
  return bits.join(" · ");
}

export function MediaLibrary({
  media,
  selected,
  onToggle,
  onSelectAll,
  onIngest,
  onUpload,
  busy,
  status,
}: {
  media: MediaItem[];
  selected: string[];
  onToggle: (id: string) => void;
  onSelectAll: (all: boolean) => void;
  onIngest: () => void;
  onUpload: (files: FileList) => void;
  busy: boolean;
  status: string | null;
}) {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  return (
    <aside
      className={`panel${dragging ? " dragging" : ""}`}
      onDragOver={(event) => {
        event.preventDefault();
        if (!busy) setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDragging(false);
        if (!busy && event.dataTransfer.files.length > 0) {
          onUpload(event.dataTransfer.files);
        }
      }}
    >
      <div className="panel-head">
        <h1>Library</h1>
        <p>Pick files from your computer or rescan the local folder. Stored locally, never in cloud.</p>
      </div>
      <div className="scroll">
        <div className="library">
          {media.length === 0 && (
            <p className="hint">Nothing indexed yet. Upload files or add them to the media folder and rescan.</p>
          )}
          {media.map((item) => {
            const isSelected = selected.includes(item.media_id);
            return (
              <label key={item.media_id} className={`media-item${isSelected ? " selected" : ""}`}>
                <input type="checkbox" checked={isSelected} onChange={() => onToggle(item.media_id)} />
                <span>
                  <span className="name">{item.rel_path}</span>
                  <br />
                  <span className="meta">{describe(item)}</span>
                  {item.note && (
                    <>
                      <br />
                      <span className="meta">{item.note}</span>
                    </>
                  )}
                </span>
              </label>
            );
          })}
        </div>
      </div>
      <input
        ref={fileRef}
        type="file"
        multiple
        accept="image/*,video/*,audio/*"
        style={{ display: "none" }}
        onChange={(event) => {
          if (event.target.files?.length) {
            onUpload(event.target.files);
            event.target.value = "";
          }
        }}
      />
      <div className="actions">
        <button className="btn ghost" onClick={() => onSelectAll(selected.length !== media.length)}>
          {selected.length === media.length && media.length > 0 ? "Clear" : "All"}
        </button>
        <button className="btn ghost" onClick={onIngest} disabled={busy}>
          Rescan
        </button>
        <button className="btn" onClick={() => fileRef.current?.click()} disabled={busy}>
          {busy ? <span className="spinner" /> : "Upload files"}
        </button>
      </div>
      {status && <div className="hint">{status}</div>}
    </aside>
  );
}
