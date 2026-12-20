// Sponsor badge for a trial and the per-disease development-context line, both read from the registry's lead
// sponsor class. NETWORK, UNKNOWN or a missing class get no badge. Mirrors SPONSOR_CLASS_BADGE and
// _development_context in the Python report formatter.

import type { Trial } from "../types";

const BADGE_BY_CLASS: Record<string, string> = {
  INDUSTRY: "Industry",
  NIH: "Gov",
  FED: "Gov",
  OTHER_GOV: "Gov",
  OTHER: "Academic",
};

export function sponsorBadge(t: Trial): string {
  return BADGE_BY_CLASS[t.sponsor_class ?? ""] ?? "";
}

// Null when no trial carries a sponsor class (no trials, or a result saved before the class was kept).
export function developmentContext(trials: Trial[]): string | null {
  if (!trials.some((t) => t.sponsor_class)) return null;
  const industry = trials.filter((t) => t.sponsor_class === "INDUSTRY").length;
  if (industry === 0) return "No industry-sponsored trials identified";
  return `Industry-sponsored (${industry} ${industry === 1 ? "trial" : "trials"})`;
}
