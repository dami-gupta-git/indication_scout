import { describe, it, expect } from "vitest";
import { developmentContext, sponsorBadge } from "./sponsor";
import type { Trial } from "../types";

function trial(nctId: string, sponsorClass?: string): Trial {
  return {
    nct_id: nctId,
    title: "",
    brief_summary: null,
    phase: "Phase 3",
    overall_status: "COMPLETED",
    why_stopped: null,
    sponsor: "",
    sponsor_class: sponsorClass,
    enrollment: null,
    start_date: null,
    completion_date: null,
  };
}

describe("sponsorBadge", () => {
  it.each([
    ["INDUSTRY", "Industry"],
    ["OTHER", "Academic"],
    ["NIH", "Gov"],
    ["NETWORK", ""],
    [undefined, ""],
  ])("maps %s to %s", (cls, badge) => {
    expect(sponsorBadge(trial("NCT1", cls))).toBe(badge);
  });
});

describe("developmentContext", () => {
  it("counts industry-sponsored trials", () => {
    const trials = [trial("NCT1", "INDUSTRY"), trial("NCT2", "OTHER"), trial("NCT3", "INDUSTRY")];
    expect(developmentContext(trials)).toBe("Industry-sponsored (2 trials)");
  });

  it("says none identified when no trial is industry-led", () => {
    expect(developmentContext([trial("NCT1", "OTHER"), trial("NCT2", "NIH")])).toBe(
      "No industry-sponsored trials identified",
    );
  });

  it("is null when no trial carries a sponsor class", () => {
    expect(developmentContext([trial("NCT1")])).toBeNull();
    expect(developmentContext([])).toBeNull();
  });
});
