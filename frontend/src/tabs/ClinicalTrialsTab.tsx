// Clinical Trials tab. Focus-disease driven: KPIs, status donut, clickable
// phase funnel that filters the relevant-trials table, and the competitor table.

import { useState } from "react";
import type {
  CandidateFindings,
  SupervisorOutput,
} from "../types";
import { TRIAL_EXCLUSION_REASONS } from "../types";
import { NctLink, PmidLink } from "../components/links";
import { TrialsTable } from "../tables/TrialsTable";
import { CompetitorsTable } from "../tables/CompetitorsTable";
import { StatusDonut } from "../charts/StatusDonut";
import { PhaseFunnel } from "../charts/PhaseFunnel";
import { Markdown } from "../components/Markdown";
import { StatusBadge } from "../components/Badge";
import { phaseSlices, statusSlices } from "../charts/chartData";
import { mergeTrials, partitionTrials } from "./trialFilter";
import { linkEntries } from "./trialResults";

export function ClinicalTrialsTab({
  result,
  focusDisease,
}: {
  result: SupervisorOutput;
  focusDisease: string | null;
}) {
  if (!focusDisease) {
    return (
      <p className="hint">Select a focus disease in the sidebar to view its trials.</p>
    );
  }

  const finding = result.disease_findings.find((f) => f.disease === focusDisease);
  if (!finding) {
    return <p className="hint">Selected disease has no findings.</p>;
  }

  // Keyed on the disease so the funnel/table phase filter resets on switch.
  return <TrialsBody key={focusDisease} finding={finding} />;
}

function TrialsBody({ finding }: { finding: CandidateFindings }) {
  // Phase filter shared between the phase funnel and the relevant-trials table.
  const [phaseFilter, setPhaseFilter] = useState<string | null>(null);

  const ct = finding.clinical_trials;

  // Only relevance-reviewed trials are evidence and appear in the tables.
  const contaminated = ct?.contaminated_nct_ids ?? [];
  const relevant = ct?.relevant_nct_ids ?? [];
  // Search holds recruiting/active/unknown-status trials; completed and terminated
  // hold the rest. One table shows every relevant trial across all three.
  const allTrials = mergeTrials(
    ct?.search?.trials ?? [],
    ct?.completed?.trials ?? [],
    ct?.terminated?.trials ?? [],
  );
  const split = partitionTrials(allTrials, relevant, contaminated);
  const failedChecks = Object.entries({
    ...Object.fromEntries(
      (ct?.disease_check_failed_nct_ids ?? []).map((nctId) => [nctId, "disease treatment"]),
    ),
    ...ct?.trial_check_failures,
  }).sort(([left], [right]) => left.localeCompare(right));
  // Excluded trials grouped by why they were excluded, in TRIAL_EXCLUSION_REASONS order. A result saved before the
  // reasons were recorded lists its excluded trials under "reason not recorded".
  const reasonOrder: string[] = [...TRIAL_EXCLUSION_REASONS, "reason not recorded"];
  const excludedGroups = reasonOrder
    .map(
      (reason) =>
        [
          reason,
          split.excluded.filter(
            (t) => (ct?.exclusion_reasons?.[t.nct_id] ?? "reason not recorded") === reason,
          ),
        ] as const,
    )
    .filter(([, trials]) => trials.length > 0);

  return (
    <div className="trials">
      <h3>Clinical trials — {finding.disease}</h3>

      {ct === null ? (
        <p className="muted">No clinical trials data available.</p>
      ) : (
        <>
          {ct.summary && <Markdown>{ct.summary}</Markdown>}

          <div className="metrics">
            <div className="metric">
              <span className="metric-label">Trial status</span>
              <span className="metric-value metric-status">
                <StatusBadge label={ct.status || null} />
              </span>
            </div>
            <Kpi label="Relevant reviewed" value={ct.search_coverage?.relevant_records ?? "—"} />
            <Kpi
              label="Registry query matches"
              value={ct.search_coverage?.registry_query_matches ?? ct.search?.total_count ?? "—"}
            />
            <Kpi
              label="Recruiting relevant"
              value={ct.search_coverage?.relevant_by_status["RECRUITING"] ?? "—"}
            />
            <Kpi
              label="Active relevant"
              value={ct.search_coverage?.relevant_by_status["ACTIVE_NOT_RECRUITING"] ?? "—"}
            />
          </div>

          {ct.search_coverage && ct.search_coverage.relevant_records > 0 && (
            <>
              <h4>Relevant reviewed status breakdown</h4>
              <StatusDonut
                slices={statusSlices(ct.search_coverage.relevant_by_status)}
                total={ct.search_coverage.relevant_records}
              />
            </>
          )}

          {split.shown.length > 0 && (
            <>
              <h4 className="section-divider">Relevant trials ({split.shown.length})</h4>
              <PhaseFunnel
                slices={phaseSlices(split.shown)}
                active={phaseFilter}
                onSelect={setPhaseFilter}
              />
              <TrialsTable
                trials={split.shown}
                negativeResults={ct.literature_links?.negative_results}
                phase={phaseFilter}
                onPhaseChange={setPhaseFilter}
              />
            </>
          )}

          {ct.landscape && ct.landscape.competitors.length > 0 && (
            <>
              <h4 className="section-divider">Recent drug trials in this disease ({ct.landscape.competitors.length})</h4>
              <CompetitorsTable competitors={ct.landscape.competitors} />
            </>
          )}

          <TrialPaperList
            title="A paper was counted as evidence but its trial was excluded"
            rows={linkEntries(ct.literature_links?.excluded_with_paper)}
          />
          <TrialPaperList
            title="A paper names a trial the registry search did not return"
            rows={linkEntries(ct.literature_links?.not_returned)}
          />

          {failedChecks.length > 0 && (
            <details className="excluded-trials section-divider">
              <summary>Trials excluded because a check failed ({failedChecks.length})</summary>
              <ul>
                {failedChecks.map(([nctId, check]) => (
                  <li key={nctId}>
                    <NctLink nctId={nctId} /> — {check}
                  </li>
                ))}
              </ul>
            </details>
          )}

          {excludedGroups.map(([reason, trials]) => (
            <details key={reason} className="excluded-trials section-divider">
              <summary>
                Excluded — {reason} ({trials.length})
              </summary>
              <ul>
                {trials.map((t) => (
                  <li key={t.nct_id}>
                    <NctLink nctId={t.nct_id} /> — {t.title || "no title"}
                  </li>
                ))}
              </ul>
            </details>
          ))}
        </>
      )}
    </div>
  );
}

// One disagreement between the literature and the trial records: each trial with the papers matched to it.
function TrialPaperList({ title, rows }: { title: string; rows: [string, string[]][] }) {
  if (rows.length === 0) return null;
  return (
    <details className="excluded-trials section-divider">
      <summary>
        {title} ({rows.length})
      </summary>
      <ul>
        {rows.map(([nctId, pmids]) => (
          <li key={nctId}>
            <NctLink nctId={nctId} /> —{" "}
            {pmids.map((pmid, i) => (
              <span key={pmid}>
                {i > 0 && ", "}
                <PmidLink pmid={pmid} />
              </span>
            ))}
          </li>
        ))}
      </ul>
    </details>
  );
}

function Kpi({ label, value }: { label: string; value: number | string }) {
  return (
    <div className="metric">
      <span className="metric-label">{label}</span>
      <span className="metric-value">{value}</span>
    </div>
  );
}
