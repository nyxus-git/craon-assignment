"use client";

import type { PendingApproval } from "@/lib/types";

export function ApprovalCard({
  approval,
  onDecide,
  busy,
}: {
  approval: PendingApproval;
  onDecide: (approved: boolean) => void;
  busy: boolean;
}) {
  return (
    <div className="approval">
      <h3>Needs your approval</h3>
      <p>{approval.summary}</p>
      <div className="row">
        <button className="btn good" disabled={busy} onClick={() => onDecide(true)}>
          Approve
        </button>
        <button className="btn ghost" disabled={busy} onClick={() => onDecide(false)}>
          Reject
        </button>
      </div>
    </div>
  );
}
