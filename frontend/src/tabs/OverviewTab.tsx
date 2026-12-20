// Overview tab: narrative summary (per-candidate blurb cards), cross-disease
// comparison grid, and candidate diseases with investigated markers.

import type { CandidateFindings, SupervisorOutput } from "../types";
import { ComparisonGrid } from "../grid/ComparisonGrid";
import { SummaryBlurbCard } from "../overview/SummaryBlurbCard";
import { hasStructuredBlurb } from "../overview/blurb";
import { extractSummaryFooter } from "../overview/summaryFooter";
import { Markdown } from "../components/Markdown";
import { mergeTrials, partitionTrials } from "./trialFilter";
import { developmentContext } from "./sponsor";

// Development context from the relevance-reviewed trials, the same set the Clinical Trials tab shows.
function relevantDevelopmentContext(finding: CandidateFindings | undefined): string | null {
  const ct = finding?.clinical_trials;
  if (!ct) return null;
  const all = mergeTrials(ct.search?.trials ?? [], ct.completed?.trials ?? [], ct.terminated?.trials ?? []);
  return developmentContext(partitionTrials(all, ct.relevant_nct_ids ?? [], ct.contaminated_nct_ids ?? []).shown);
}

export function OverviewTab({
  result,
  focusDisease,
  onFocus,
}: {
  result: SupervisorOutput;
  focusDisease: string | null;
  onFocus: (disease: string) => void;
}) {
  const investigated = new Set(
    result.disease_findings.map((f) => f.disease.toLowerCase().trim()),
  );

  const findingByDisease = new Map(result.disease_findings.map((f) => [f.disease, f]));
  // Ranked blurb cards, in top_diseases order. Only genuine candidates (those
  // with structured blurb fields) get cards; prose-only demoted/approval
  // entries are excluded — they're summarized in the "Demoted —" footer.
  const rankedBlurbs = result.top_diseases
    .map((disease) => ({ disease, blurb: findingByDisease.get(disease)?.blurb }))
    .filter((x) => x.blurb != null && hasStructuredBlurb(x.blurb))
    .map((x, i) => ({
      rank: i + 1,
      disease: x.disease,
      blurb: x.blurb,
      trialStatus: findingByDisease.get(x.disease)?.clinical_trials?.status || null,
      literatureStatus: findingByDisease.get(x.disease)?.literature?.evidence_summary?.status || null,
      developmentContext: relevantDevelopmentContext(findingByDisease.get(x.disease)),
    }));
  const footer = extractSummaryFooter(result.summary);

  return (
    <div className="overview">
      <h3>Disease Scorecard</h3>
      <p className="caption">Click a row to focus that disease in the other tabs.</p>
      <ComparisonGrid result={result} focusDisease={focusDisease} onFocus={onFocus} />

      <hr className="section-divider" />

      <h3>Disease Details</h3>
      {rankedBlurbs.length > 0 ? (
        <>
          <div className="blurb-cards">
            {rankedBlurbs.map(({ rank, disease, blurb, trialStatus, literatureStatus, developmentContext }) => (
              <SummaryBlurbCard
                key={disease}
                rank={rank}
                disease={disease}
                blurb={blurb!}
                trialStatus={trialStatus}
                literatureStatus={literatureStatus}
                developmentContext={developmentContext}
              />
            ))}
          </div>
          {footer && <p className="summary-footer">{footer}</p>}
        </>
      ) : result.summary ? (
        <div className="summary">
          <Markdown>{result.summary}</Markdown>
        </div>
      ) : (
        <p className="muted">No summary produced.</p>
      )}

      <h3>Candidate diseases</h3>
      {result.candidate_diseases.length > 0 ? (
        <ul className="candidate-list">
          {result.candidate_diseases.map((c) => {
            const isInvestigated = investigated.has(c.toLowerCase().trim());
            return (
              <li key={c}>
                <strong>{c}</strong>{" "}
                {isInvestigated ? (
                  <span className="marker investigated">✓ investigated</span>
                ) : (
                  <span className="marker muted">not investigated</span>
                )}
              </li>
            );
          })}
        </ul>
      ) : (
        <p className="muted">No candidates surfaced.</p>
      )}

      {focusDisease && (
        <p className="hint">
          Focused on <strong>{focusDisease}</strong> in the Clinical Trials and Literature tabs.
        </p>
      )}
    </div>
  );
}
