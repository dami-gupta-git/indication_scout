// Literature tab. Focus-disease driven: literature-status/study-count KPIs, summary,
// key findings, supporting PMID links.

import type { SupervisorOutput } from "../types";
import { LinkifiedText, PmidLink } from "../components/links";
import { Markdown } from "../components/Markdown";
import { StatusBadge } from "../components/Badge";

export function LiteratureTab({
  result,
  focusDisease,
}: {
  result: SupervisorOutput;
  focusDisease: string | null;
}) {
  if (!focusDisease) {
    return (
      <p className="hint">Select a focus disease in the sidebar to view its literature.</p>
    );
  }

  const finding = result.disease_findings.find((f) => f.disease === focusDisease);
  if (!finding) {
    return <p className="hint">Selected disease has no findings.</p>;
  }

  const lit = finding.literature?.evidence_summary ?? null;
  const failedChecks = Object.entries(lit?.paper_check_failures ?? {}).sort(
    ([left], [right]) => left.localeCompare(right),
  );

  return (
    <div className="literature">
      <h3>Literature — {focusDisease}</h3>

      {lit === null ? (
        <p className="muted">No evidence summary available.</p>
      ) : (
        <>
          <div className="metrics">
            <div className="metric">
              <span className="metric-label">Literature status</span>
              <span className="metric-value metric-status">
                <StatusBadge label={lit.status || null} />
              </span>
            </div>
            <div className="metric">
              <span className="metric-label">Study count</span>
              <span className="metric-value">{lit.study_count}</span>
            </div>
          </div>

          {lit.indication_harm === true && (
            <div className="card" role="note">
              <strong>⚠️ Indication-specific safety signal</strong>
              {lit.indication_harm_findings.length > 0 ? (
                <ul>
                  {lit.indication_harm_findings.map((f) => (
                    <li key={f.pmid}>
                      <strong>{f.adverse_outcome}</strong> — "{f.evidence_quote}" (<PmidLink pmid={f.pmid} />)
                    </li>
                  ))}
                </ul>
              ) : (
                lit.indication_harm_summary && (
                  <p>
                    <LinkifiedText text={lit.indication_harm_summary} />
                  </p>
                )
              )}
              {lit.indication_harm_findings.length === 0 && lit.indication_harm_pmids.length > 0 && (
                <p className="pmid-list">
                  {lit.indication_harm_pmids.map((p, i) => (
                    <span key={p}>
                      {i > 0 && " · "}
                      <PmidLink pmid={p} />
                    </span>
                  ))}
                </p>
              )}
            </div>
          )}

          {lit.summary && (
            <>
              <h4>Summary</h4>
              <Markdown>{lit.summary}</Markdown>
            </>
          )}

          {lit.key_findings.length > 0 && (
            <>
              <h4>Key findings</h4>
              <ul>
                {lit.key_findings.map((f, i) => (
                  <li key={i}>
                    <LinkifiedText text={f} />
                  </li>
                ))}
              </ul>
            </>
          )}

          {lit.supporting_pmids.length > 0 && (
            <>
              <h4>Supporting PMIDs ({lit.supporting_pmids.length})</h4>
              <p className="pmid-list">
                {lit.supporting_pmids.map((p, i) => (
                  <span key={p}>
                    {i > 0 && " · "}
                    <PmidLink pmid={p} />
                  </span>
                ))}
              </p>
            </>
          )}

          {lit.contradicting_pmids.length > 0 && (
            <>
              <h4>Contradicting PMIDs ({lit.contradicting_pmids.length})</h4>
              <p className="pmid-list">
                {lit.contradicting_pmids.map((p, i) => (
                  <span key={p}>
                    {i > 0 && " · "}
                    <PmidLink pmid={p} />
                  </span>
                ))}
              </p>
            </>
          )}

          {failedChecks.length > 0 && (
            <details className="section-divider">
              <summary>Papers excluded because a check failed ({failedChecks.length})</summary>
              <ul>
                {failedChecks.map(([pmid, check]) => (
                  <li key={pmid}>
                    <PmidLink pmid={pmid} /> — {check}
                  </li>
                ))}
              </ul>
            </details>
          )}

          {lit.neutral_pmids.length > 0 && (
            <>
              <h4>Context (non-efficacy) PMIDs ({lit.neutral_pmids.length})</h4>
              <p className="pmid-list">
                {lit.neutral_pmids.map((p, i) => (
                  <span key={p}>
                    {i > 0 && " · "}
                    <PmidLink pmid={p} />
                  </span>
                ))}
              </p>
            </>
          )}
        </>
      )}
    </div>
  );
}
