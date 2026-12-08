// Shared visual-encoding components: a status badge for the rule-built trial and literature labels, and a source
// tag, reused across the tabs. Colors keyed off the label so the encoding stays consistent everywhere.

// Status labels are fixed backend strings (TRIAL_STATUS_* / LITERATURE_STATUS_* in constants.py).
function statusTone(label: string): string {
  if (label.startsWith("Stopped") || label.endsWith("· closed")) return "closed";
  if (label.includes("· supports")) return "supports";
  if (label.includes("· mixed") || label.includes("· against")) return "caution";
  return "neutral";
}

export function StatusBadge({ label }: { label: string | null }) {
  if (!label) return <span className="muted">—</span>;
  return <span className={`badge status status-${statusTone(label)}`}>{label}</span>;
}

export function SourceTag({ source }: { source: string }) {
  return <span className={`badge source source-${source}`}>{source}</span>;
}
