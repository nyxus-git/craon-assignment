"use client";

import type { Citation } from "@/lib/types";

export function CitationChip({
  citation,
  onClick,
}: {
  citation: Citation;
  onClick: (citation: Citation) => void;
}) {
  return (
    <button className="cite" onClick={() => onClick(citation)} title={citation.snippet}>
      <span aria-hidden>▸</span>
      {citation.label}
      <span className="badge">{citation.kind}</span>
    </button>
  );
}
