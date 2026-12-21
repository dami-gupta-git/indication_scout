// Relevant-trials table with sortable headers (title/phase/status) and phase +
// status filter chips. Filter first, then sort, then cap the rows shown.

import { useMemo, useState } from "react";
import type { Trial } from "../types";
import { NctLink, PmidLink } from "../components/links";
import { useSort, type Accessor } from "./useSort";
import { SortHeader } from "./SortHeader";
import { FilterChips } from "./FilterChips";
import { sponsorBadge } from "../tabs/sponsor";
import { NEGATIVE_RESULT_LABEL, negativeResultPmids } from "../tabs/trialResults";

const ROW_LIMIT = 25;

// Label used for trials with an empty phase string — matches the funnel so a
// click there and the "Unknown" chip select the same rows.
const UNKNOWN_PHASE = "Unknown";

type Key = "title" | "phase" | "overall_status";

const ACCESSORS: Record<Key, Accessor<Trial>> = {
  title: (t) => t.title,
  phase: (t) => t.phase,
  overall_status: (t) => t.overall_status,
};

const phaseLabel = (t: Trial): string => t.phase || UNKNOWN_PHASE;

// Order-preserving distinct values for a chip set, skipping empties.
function distinct(values: string[]): string[] {
  return [...new Set(values.filter((v) => v))];
}

export function TrialsTable({
  trials,
  negativeResults,
  phase: phaseProp,
  onPhaseChange,
}: {
  trials: Trial[];
  // NCT id -> PMIDs of the trial's negative primary report. The column is shown only when a listed trial has one.
  negativeResults?: Record<string, string[]>;
  // Optional controlled phase filter (driven by the phase funnel). When omitted
  // the table manages its own phase state.
  phase?: string | null;
  onPhaseChange?: (phase: string | null) => void;
}) {
  const [phaseInternal, setPhaseInternal] = useState<string | null>(null);
  const controlled = phaseProp !== undefined;
  const phase = controlled ? phaseProp : phaseInternal;
  const setPhase = controlled ? (onPhaseChange ?? (() => {})) : setPhaseInternal;
  const [status, setStatus] = useState<string | null>(null);

  const phaseOptions = useMemo(() => distinct(trials.map(phaseLabel)), [trials]);
  const statusOptions = useMemo(
    () => distinct(trials.map((t) => t.overall_status)),
    [trials],
  );

  const filtered = useMemo(
    () =>
      trials.filter(
        (t) =>
          (phase === null || phaseLabel(t) === phase) &&
          (status === null || t.overall_status === status),
      ),
    [trials, phase, status],
  );

  const { sorted, sort, toggle } = useSort<Trial, Key>(filtered, ACCESSORS);
  const shown = sorted.slice(0, ROW_LIMIT);
  const hasResults = trials.some((t) => negativeResultPmids(negativeResults, t.nct_id).length > 0);

  return (
    <div className="data-table">
      <div className="filters">
        <FilterChips label="Phase" options={phaseOptions} active={phase} onChange={setPhase} />
        <FilterChips
          label="Status"
          options={statusOptions}
          active={status}
          onChange={setStatus}
        />
      </div>
      <p className="caption">
        Showing {shown.length} of {filtered.length}
        {filtered.length !== trials.length && ` (filtered from ${trials.length})`}
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>NCT</th>
              <SortHeader label="Title" sortKey="title" sort={sort} onToggle={toggle} />
              <SortHeader label="Phase" sortKey="phase" sort={sort} onToggle={toggle} />
              <SortHeader
                label="Status"
                sortKey="overall_status"
                sort={sort}
                onToggle={toggle}
              />
              <th>Sponsor</th>
              <th>Why stopped</th>
              {hasResults && <th>Reported result</th>}
            </tr>
          </thead>
          <tbody>
            {shown.map((t) => (
              <tr key={t.nct_id}>
                <td>
                  <NctLink nctId={t.nct_id} />
                </td>
                <td>{t.title}</td>
                <td>{t.phase || "Unknown"}</td>
                <td>{t.overall_status}</td>
                <td title={t.sponsor}>{sponsorBadge(t)}</td>
                <td>{t.why_stopped ?? ""}</td>
                {hasResults && (
                  <td>
                    {negativeResultPmids(negativeResults, t.nct_id).length > 0 && (
                      <>
                        {NEGATIVE_RESULT_LABEL} (
                        {negativeResultPmids(negativeResults, t.nct_id).map((pmid, i) => (
                          <span key={pmid}>
                            {i > 0 && ", "}
                            <PmidLink pmid={pmid} />
                          </span>
                        ))}
                        )
                      </>
                    )}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
