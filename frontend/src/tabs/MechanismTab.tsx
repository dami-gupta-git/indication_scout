// Mechanism tab: how the drug works, the drug → mechanism → disease graph colored by therapeutic area, an evidence
// heatmap for the top ranked diseases, and a profile (gnomAD constraint, safety liabilities) of their linked targets.

import type { SupervisorOutput } from "../types";
import { MechanismGraph } from "../graph/MechanismGraph";
import { areaColors, candidateRows, profileTargets } from "../graph/graphData";
import { TargetProfiles } from "../graph/TargetProfiles";
import { ExpressionHeatmap } from "../graph/ExpressionHeatmap";
import { AreaLegend, EvidenceHeatmap } from "../graph/EvidenceHeatmap";
import { Markdown } from "../components/Markdown";

export function MechanismTab({
  result,
  focusDisease,
  onFocus,
}: {
  result: SupervisorOutput;
  focusDisease: string | null;
  onFocus: (disease: string) => void;
}) {
  const mech = result.mechanism;
  if (mech === null) {
    return <p className="muted">Mechanism analysis not run.</p>;
  }

  const rows = candidateRows(result);
  const colors = areaColors(rows);
  const targets = profileTargets(result);

  return (
    <div className="mechanism">
      <h2>Open Targets Information</h2>
      <h3>How it works</h3>
      {mech.mechanisms_of_action.length > 0 ? (
        <ul>
          {mech.mechanisms_of_action.map((moa, i) => (
            <li key={`${moa.mechanism_of_action}-${i}`}>
              {moa.mechanism_of_action}
              {moa.target_symbols.length > 0 && (
                <details>
                  <summary className="caption">Show genes ({moa.target_symbols.length})</summary>
                  <p className="caption">{moa.target_symbols.join(", ")}</p>
                </details>
              )}
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted">No mechanisms of action recorded.</p>
      )}
      {mech.summary && <Markdown>{mech.summary}</Markdown>}

      <h4>Drug → mechanism → disease</h4>
      <p className="caption">
        The run's top ranked diseases, linked to the drug's mechanisms through Open Targets target–disease associations.
        Disease colors show therapeutic area. Diseases with no link are not drawn. Click a disease node to focus it in the other tabs.
      </p>
      <AreaLegend colors={colors} />
      <MechanismGraph result={result} focusDisease={focusDisease} onFocus={onFocus} />

      {rows.length > 0 && (
        <>
          <h4>Evidence behind each candidate</h4>
          <p className="caption" style={{ marginBottom: 16 }}>
            Darker cells mean stronger evidence of that type linking the disease to one of the drug's targets. Empty
            cells mean no evidence of that type. Click a disease to focus it in the other tabs.
          </p>
          <EvidenceHeatmap rows={rows} colors={colors} onFocus={onFocus} />
        </>
      )}

      {targets.length > 0 && (
        <>
          <h4>Target safety snapshot</h4>
          <p className="caption" style={{ marginBottom: 16 }}>
            The target most strongly linked to each top disease. LOEUF measures how well people tolerate losing one
            working copy of the gene: low values mean losing it is rarely seen, which can flag on-target safety risk for
            an inhibitor.
          </p>
          <TargetProfiles targets={targets} />

          <h4>Where the targets are expressed (GTEx: Genotype-Tissue Expression)</h4>
          <p className="caption" style={{ marginBottom: 16 }}>
            RNA level in healthy tissue, in transcripts per million (TPM): the highest tissue within each organ. Shading is
            relative within each target's column, so the darkest cells show where that target is most active. Hover a cell
            for the tissue.
          </p>
          <ExpressionHeatmap targets={targets} />
        </>
      )}
    </div>
  );
}
