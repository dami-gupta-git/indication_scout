// Evidence heatmap: one row per top ranked disease, one column per Open Targets evidence type. Cell shade is the
// strongest score of that type across the drug's targets; an empty cell means Open Targets has no evidence of that type.
// A dot before each disease shows its therapeutic-area color, matching the graph.

import type { CandidateRow } from "./graphData";
import { evidenceColumns, primaryArea } from "./graphData";

// Scores run 0–1; the cell's blue fill uses the score as its opacity.
const CELL_RGB = "45, 108, 223";
const DARK_TEXT_FROM = 0.55; // switch cell text to white at this score so it stays readable

function Cell({ score }: { score: number | undefined }) {
  if (score === undefined) {
    return <td style={{ background: "#f4f5f7" }} />;
  }
  return (
    <td
      style={{
        background: `rgba(${CELL_RGB}, ${score})`,
        color: score >= DARK_TEXT_FROM ? "#fff" : "#1a1a1a",
        textAlign: "center",
        fontVariantNumeric: "tabular-nums",
      }}
      title={score.toFixed(3)}
    >
      {score.toFixed(2)}
    </td>
  );
}

export function EvidenceHeatmap({
  rows,
  colors,
  onFocus,
}: {
  rows: CandidateRow[];
  colors: Map<string, string>;
  onFocus: (disease: string) => void;
}) {
  const columns = evidenceColumns(rows);

  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Disease</th>
            <th style={{ textAlign: "center" }}>Overall</th>
            {columns.map(([type, label]) => (
              <th key={type} style={{ textAlign: "center" }}>
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.disease}>
              <td>
                <button
                  type="button"
                  onClick={() => onFocus(r.disease)}
                  title={r.therapeuticAreas.join(", ") || undefined}
                  style={{
                    background: "none",
                    border: "none",
                    padding: 0,
                    cursor: "pointer",
                    font: "inherit",
                    color: "inherit",
                    textAlign: "left",
                    textTransform: "capitalize",
                  }}
                >
                  <span
                    aria-hidden
                    style={{
                      display: "inline-block",
                      width: 10,
                      height: 10,
                      borderRadius: "50%",
                      marginRight: 8,
                      background: colors.get(primaryArea(r)),
                    }}
                  />
                  {r.disease}
                </button>
              </td>
              {r.links.length === 0 ? (
                <td colSpan={columns.length + 1} className="muted">
                  No target link
                </td>
              ) : (
                <>
                  <Cell score={r.bestScore ?? undefined} />
                  {columns.map(([type]) => (
                    <Cell key={type} score={r.evidence[type]} />
                  ))}
                </>
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function AreaLegend({ colors }: { colors: Map<string, string> }) {
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: "6px 16px", margin: "8px 0" }} className="caption">
      {[...colors].map(([area, color]) => (
        <span key={area || "none"} style={{ display: "inline-flex", alignItems: "center", textTransform: "capitalize" }}>
          <span
            aria-hidden
            style={{ display: "inline-block", width: 10, height: 10, borderRadius: "50%", marginRight: 6, background: color }}
          />
          {area || "No therapeutic area"}
        </span>
      ))}
    </div>
  );
}
