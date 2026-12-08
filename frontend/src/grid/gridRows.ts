// Pure data transforms for the cross-disease comparison grid. Kept separate
// from the component so the row-building and sorting logic can be unit-tested
// without a DOM. One row per investigated disease (disease_findings).

import type { EvidenceStrength, SupervisorOutput } from "../types";
import { hasStructuredBlurb } from "../overview/blurb";

export interface GridRow {
  rank: number; // 1-based position in top_diseases; ranked candidates first
  disease: string;
  source: "competitor" | "mechanism" | "both";
  trialStatus: string | null; // null when there is no trial-status label
  literatureStatus: string | null; // null when there is no literature evidence summary
  strength: EvidenceStrength | null; // sort key for literatureStatus; null when no literature evidence summary
  totalTrials: number | null; // relevance-reviewed count; null when unavailable
  recruiting: number | null; // relevance-reviewed count; null when unavailable
}

export type SortKey = Exclude<keyof GridRow, "strength">;
export type SortDir = "asc" | "desc";

// Order trial statuses by how far development got, with closed or stopped signals at the bottom. Keys are the
// backend labels (TRIAL_STATUS_LABELS in constants.py) without the " · closed" suffix.
const TRIAL_STATUS_RANK: Record<string, number> = {
  "Phase 3 active": 10,
  "Phase 3 not yet recruiting": 9,
  "Phase 3 completed": 8,
  "Phase 2/3 completed": 7,
  "Phase 3, status unknown": 6,
  "Phase 2 completed": 5,
  "Early-phase only": 4,
  "Post-approval studies only": 3,
  "Withdrawn before enrolling": 2,
  "No relevant trials": 1,
  "Stopped for safety/efficacy": 0,
};
const CLOSED_SUFFIX = " · closed";

function trialStatusRank(label: string): number | null {
  if (label.endsWith(CLOSED_SUFFIX)) return 0;
  return TRIAL_STATUS_RANK[label] ?? null;
}

// Order strengths so sorting reflects evidence quality, not alphabetical.
const STRENGTH_RANK: Record<EvidenceStrength, number> = {
  none: 0,
  weak: 1,
  moderate: 2,
  strong: 3,
};

/**
 * Build one row per genuine candidate disease. Demoted/approval-relationship
 * entries (prose-only blurb, or no blurb) are excluded — consistent with the
 * Overview summary cards — so the grid compares real repurposing candidates.
 */
export function buildGridRows(result: SupervisorOutput): GridRow[] {
  // 1-based rank by top_diseases order, restricted to genuine candidates so it
  // matches the Overview summary-card numbering exactly.
  const rankByDisease = new Map(
    result.top_diseases
      .filter((d) => {
        const f = result.disease_findings.find((x) => x.disease === d);
        return f != null && f.blurb != null && hasStructuredBlurb(f.blurb);
      })
      .map((d, i) => [d, i + 1] as const),
  );
  const unranked = rankByDisease.size + 1;
  return result.disease_findings
    .filter((f) => f.blurb != null && hasStructuredBlurb(f.blurb))
    .map((f) => {
      const coverage = f.clinical_trials?.search_coverage ?? null;
      return {
        rank: rankByDisease.get(f.disease) ?? unranked,
        disease: f.disease,
        source: f.source,
        trialStatus: f.clinical_trials?.status || null,
        literatureStatus: f.literature?.evidence_summary?.status || null,
        strength: f.literature?.evidence_summary?.strength ?? null,
        totalTrials: coverage ? coverage.relevant_records : null,
        recruiting: coverage ? (coverage.relevant_by_status["RECRUITING"] ?? 0) : null,
      };
    });
}

// Comparable scalar for a cell; null sorts last regardless of direction.
function cellValue(row: GridRow, key: SortKey): number | string | null {
  if (key === "trialStatus") {
    return row.trialStatus === null ? null : trialStatusRank(row.trialStatus);
  }
  if (key === "literatureStatus") {
    return row.strength === null ? null : STRENGTH_RANK[row.strength];
  }
  return row[key];
}

/**
 * Sort rows by a column. Nulls always sink to the bottom (missing data is not
 * "smallest"). Returns a new array — does not mutate the input.
 */
export function sortGridRows(rows: GridRow[], key: SortKey, dir: SortDir): GridRow[] {
  const factor = dir === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    const av = cellValue(a, key);
    const bv = cellValue(b, key);
    if (av === null && bv === null) return 0;
    if (av === null) return 1; // a after b
    if (bv === null) return -1; // a before b
    if (typeof av === "number" && typeof bv === "number") {
      return (av - bv) * factor;
    }
    return String(av).localeCompare(String(bv)) * factor;
  });
}
