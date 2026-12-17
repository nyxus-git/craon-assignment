"use client";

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
  busy,
  status,
}: {
  media: MediaItem[];
  selected: string[];
  onToggle: (id: string) => void;
  onSelectAll: (all: boolean) => void;
  onIngest: () => void;
  busy: boolean;
  status: string | null;
}) {
  return (
    <aside className="panel">
      <div className="panel-head">
        <h1>Library</h1>
        <p>Files read from the local folder. Nothing is uploaded.</p>
      </div>
      <div className="scroll">
        <div className="library">
          {media.length === 0 && (
            <p className="hint">Nothing indexed yet. Add files to the media folder and rescan.</p>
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
      <div className="actions">
        <button className="btn ghost" onClick={() => onSelectAll(selected.length !== media.length)}>
          {selected.length === media.length && media.length > 0 ? "Clear" : "All"}
        </button>
        <button className="btn" onClick={onIngest} disabled={busy}>
          {busy ? <span className="spinner" /> : "Rescan folder"}
        </button>
      </div>
      {status && <div className="hint">{status}</div>}
    </aside>
  );
}
