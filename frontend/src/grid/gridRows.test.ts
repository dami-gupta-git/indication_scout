import { describe, it, expect } from "vitest";
import { buildGridRows, sortGridRows } from "./gridRows";
import sample from "../fixtures/sample-output.json";
import type { SupervisorOutput } from "../types";

const result = structuredClone(sample) as unknown as SupervisorOutput;
for (const finding of result.disease_findings) {
  const search = finding.clinical_trials?.search;
  if (search && finding.clinical_trials) {
    finding.clinical_trials.search_coverage = {
      registry_query_matches: search.total_count,
      retrieved_records: search.total_count,
      classified_records: search.total_count,
      relevant_records: search.total_count,
      contaminated_records: 0,
      unreviewed_records: 0,
      coverage_complete: true,
      relevant_by_status: search.by_status,
    };
  }
}
// The fixture predates trial signals, so its trial statuses are empty; give the two ranked candidates real labels.
const trialStatusByDisease: Record<string, string> = {
  "type 1 diabetes mellitus": "Phase 3 active",
  "parkinson disease": "Phase 2 completed · closed",
};
for (const finding of result.disease_findings) {
  if (finding.clinical_trials && finding.disease in trialStatusByDisease) {
    finding.clinical_trials.status = trialStatusByDisease[finding.disease];
  }
}

describe("buildGridRows", () => {
  const rows = buildGridRows(result);

  it("includes only candidates with a structured blurb (excludes demoted/approval)", () => {
    expect(rows.map((r) => r.disease).sort()).toEqual([
      "parkinson disease",
      "type 1 diabetes mellitus",
    ]);
  });

  it("maps each column from the payload", () => {
    const t1d = rows.find((r) => r.disease === "type 1 diabetes mellitus")!;
    expect(t1d).toEqual({
      rank: t1d.rank,
      disease: "type 1 diabetes mellitus",
      source: "both",
      trialStatus: "Phase 3 active",
      literatureStatus: "Moderate",
      strength: "moderate",
      totalTrials: 16,
      recruiting: 6,
    });
  });
});

describe("sortGridRows", () => {
  const rows = buildGridRows(result);

  it("sorts by trial count descending", () => {
    const sorted = sortGridRows(rows, "totalTrials", "desc");
    expect(sorted.map((r) => r.disease)).toEqual([
      "type 1 diabetes mellitus", // 16
      "parkinson disease", // 1
    ]);
  });

  it("orders literature by strength, not alphabetically", () => {
    const sorted = sortGridRows(rows, "literatureStatus", "desc");
    // Moderate (rank 2) before None (rank 0) — quality order, not alphabetical
    // ("Moderate" < "None" alphabetically, so this also guards against that).
    expect(sorted.map((r) => r.literatureStatus)).toEqual(["Moderate", "None"]);
  });

  it("orders trial status by stage, with closed signals last", () => {
    const sorted = sortGridRows(rows, "trialStatus", "desc");
    expect(sorted.map((r) => r.trialStatus)).toEqual(["Phase 3 active", "Phase 2 completed · closed"]);
  });

  it("sinks null cells to the bottom regardless of direction", () => {
    const withNull = [
      { disease: "a", source: "both", trialStatus: null, literatureStatus: null, strength: null, totalTrials: 5, recruiting: null },
      { disease: "b", source: "both", trialStatus: null, literatureStatus: null, strength: null, totalTrials: null, recruiting: null },
    ] as ReturnType<typeof buildGridRows>;
    expect(sortGridRows(withNull, "totalTrials", "asc").map((r) => r.disease)).toEqual(["a", "b"]);
    expect(sortGridRows(withNull, "totalTrials", "desc").map((r) => r.disease)).toEqual(["a", "b"]);
  });
});
