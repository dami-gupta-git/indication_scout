// Per-candidate summary card rendering the trial and literature status labels and a CandidateBlurb as a label/value
// field list plus an optional Watch line and italic prose. Mirrors the report's _render_blurb layout (Trial status /
// Literature status / Stage / Literature / Constraint / Active programs / Key risk), shown only for non-empty fields.

import type { CandidateBlurb } from "../types";
import { StatusBadge } from "../components/Badge";
import { LinkifiedText } from "../components/links";

// (field on CandidateBlurb, display label) — order matches the report formatter.
const FIELDS: [keyof CandidateBlurb, string][] = [
  ["stage", "Stage"],
  ["literature", "Literature"],
  ["blocker", "Constraint"],
  ["active_programs", "Active programs"],
  ["key_risk", "Key risk"],
];

export function SummaryBlurbCard({
  rank,
  disease,
  blurb,
  trialStatus,
  literatureStatus,
  developmentContext,
}: {
  rank: number;
  disease: string;
  blurb: CandidateBlurb;
  trialStatus: string | null;
  literatureStatus: string | null;
  developmentContext: string | null;
}) {
  const rows = FIELDS.map(([key, label]) => [label, blurb[key].trim()] as const).filter(
    ([, value]) => value,
  );
  const watch = blurb.watch.trim();
  const prose = blurb.prose.trim();

  return (
    <div className="blurb-card">
      <h4 className="blurb-title">
        {rank}. {disease}
      </h4>
      <dl className="blurb-fields">
        {trialStatus && (
          <div className="blurb-row" key="Trial status">
            <dt>Trial status</dt>
            <dd>
              <StatusBadge label={trialStatus} />
            </dd>
          </div>
        )}
        {literatureStatus && (
          <div className="blurb-row" key="Literature status">
            <dt>Literature status</dt>
            <dd>
              <StatusBadge label={literatureStatus} />
            </dd>
          </div>
        )}
        {developmentContext && (
          <div className="blurb-row" key="Development context">
            <dt>Development context</dt>
            <dd>{developmentContext}</dd>
          </div>
        )}
        {rows.map(([label, value]) => (
          <div className="blurb-row" key={label}>
            <dt>{label}</dt>
            <dd>
              <LinkifiedText text={value} />
            </dd>
          </div>
        ))}
      </dl>
      {watch && (
        <p className="blurb-watch">
          <strong>Watch:</strong> <LinkifiedText text={watch} />
        </p>
      )}
      {prose && (
        <p className="blurb-prose">
          <LinkifiedText text={prose} />
        </p>
      )}
    </div>
  );
}
