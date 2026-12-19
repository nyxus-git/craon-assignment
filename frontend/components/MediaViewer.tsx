"use client";

import { useEffect, useRef } from "react";
import { frameUrl, mediaUrl } from "@/lib/api";
import type { Citation } from "@/lib/types";

export function MediaViewer({
  citation,
  selectSeq = 0,
}: {
  citation: Citation | null;
  selectSeq?: number;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  // Seek the player to the cited timestamp whenever a citation or preview is selected.
  useEffect(() => {
    if (!citation || citation.start_s == null) return;
    const media = citation.modality === "video" ? videoRef.current : audioRef.current;
    if (!media) return;
    const targetTime = citation.start_s ?? 0;
    const seek = () => {
      media.currentTime = targetTime;
      void media.play().catch(() => undefined);
    };
    if (media.readyState >= 1) seek();
    else media.addEventListener("loadedmetadata", seek, { once: true });
    return () => media.removeEventListener("loadedmetadata", seek);
  }, [citation, selectSeq]);

  if (!citation) {
    return (
      <section className="viewer">
        <div className="stage">
          <p className="empty">Click a citation under an answer to open the file at that moment.</p>
        </div>
      </section>
    );
  }

  return (
    <section className="viewer">
      <div className="stage">
        {citation.modality === "image" && (
          // eslint-disable-next-line @next/next/no-img-element
          <img src={mediaUrl(citation.rel_path)} alt={citation.rel_path} />
        )}
        {citation.modality === "video" && (
          <video key={citation.rel_path} ref={videoRef} src={mediaUrl(citation.rel_path)} controls preload="metadata" />
        )}
        {citation.modality === "audio" && (
          <div style={{ width: "100%" }}>
            <audio
              key={citation.rel_path}
              ref={audioRef}
              src={mediaUrl(citation.rel_path)}
              controls
              preload="metadata"
              style={{ width: "100%" }}
            />
            {citation.thumbnail_url && (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                src={frameUrl(citation.thumbnail_url.replace(/^\/frames\//, ""))}
                alt=""
                style={{ marginTop: 12, width: "100%", borderRadius: 10 }}
              />
            )}
          </div>
        )}
      </div>
      <div className="info">
        <div>{citation.rel_path}</div>
        <div>
          {citation.start_s != null
            ? `at ${citation.start_s.toFixed(1)}s${citation.end_s != null ? ` - ${citation.end_s.toFixed(1)}s` : ""}`
            : "whole file"}
          {citation.frame_index != null ? ` · frame ${citation.frame_index}` : ""}
        </div>
        <div style={{ marginTop: 8, color: "#a9bcd4" }}>{citation.snippet}</div>
      </div>
    </section>
  );
}
