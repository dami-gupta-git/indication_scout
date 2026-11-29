// Tissue expression heatmap: organs down the side, profiled targets across the top. Each cell is the highest GTEx
// median TPM among that organ's tissues. Shading is relative within each target's column (darkest = where that target
// is most expressed), since absolute TPM differs by orders of magnitude between genes.

import { useEffect, useState } from "react";
import { getTargetExpression } from "../api";
import { organExpression, type OrganExpression, type ProfileTarget } from "./graphData";

const CELL_RGB = "29, 155, 108";
const LIGHT_TEXT_FROM = 0.6; // switch cell text to white from this relative level

type Load = { status: "loading" } | { status: "error"; message: string } | { status: "done"; organs: Map<string, OrganExpression> };

function formatTpm(tpm: number): string {
  if (tpm >= 100) return tpm.toFixed(0);
  if (tpm >= 1) return tpm.toFixed(1);
  return tpm.toFixed(2);
}

export function ExpressionHeatmap({ targets }: { targets: ProfileTarget[] }) {
  const [loads, setLoads] = useState<Record<string, Load>>({});
  const ids = targets.map((t) => t.targetId).join(",");

  useEffect(() => {
    let cancelled = false;
    const wanted = ids === "" ? [] : ids.split(",");
    setLoads(Object.fromEntries(wanted.map((id) => [id, { status: "loading" } as Load])));
    for (const id of wanted) {
      getTargetExpression(id)
        .then((expression) => {
          if (!cancelled) setLoads((prev) => ({ ...prev, [id]: { status: "done", organs: organExpression(expression) } }));
        })
        .catch((err: unknown) => {
          const message = err instanceof Error ? err.message : String(err);
          if (!cancelled) setLoads((prev) => ({ ...prev, [id]: { status: "error", message } }));
        });
    }
    return () => {
      cancelled = true;
    };
  }, [ids]);

  const done = targets.map((t) => loads[t.targetId]).filter((l): l is Extract<Load, { status: "done" }> => l?.status === "done");
  const organs = [...new Set(done.flatMap((l) => [...l.organs.keys()]))].sort();
  const columnMax = new Map(
    targets.map((t) => {
      const l = loads[t.targetId];
      return [t.targetId, l?.status === "done" ? Math.max(0, ...[...l.organs.values()].map((o) => o.tpm)) : 0];
    }),
  );

  return (
    <div className="table-scroll">
      <table>
        <thead>
          <tr>
            <th>Organ</th>
            {targets.map((t) => (
              <th key={t.targetId} style={{ textAlign: "center" }}>
                {t.symbol}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {organs.length === 0 && (
            <tr>
              <td colSpan={targets.length + 1} className="muted">
                {targets.some((t) => loads[t.targetId]?.status === "loading") ? "Loading…" : "No expression data."}
              </td>
            </tr>
          )}
          {organs.map((organ) => (
            <tr key={organ}>
              <td style={{ textTransform: "capitalize" }}>{organ}</td>
              {targets.map((t) => {
                const l = loads[t.targetId];
                if (l === undefined || l.status === "loading") return <td key={t.targetId} className="caption">…</td>;
                if (l.status === "error") return <td key={t.targetId} className="caption" title={l.message}>error</td>;
                const o = l.organs.get(organ);
                if (o === undefined) return <td key={t.targetId} style={{ background: "#f4f5f7" }} />;
                const max = columnMax.get(t.targetId) ?? 0;
                const rel = max > 0 ? o.tpm / max : 0;
                return (
                  <td
                    key={t.targetId}
                    title={`${o.tissue}: ${formatTpm(o.tpm)} TPM`}
                    style={{
                      background: `rgba(${CELL_RGB}, ${rel})`,
                      color: rel >= LIGHT_TEXT_FROM ? "#fff" : "#1a1a1a",
                      textAlign: "center",
                      fontVariantNumeric: "tabular-nums",
                    }}
                  >
                    {formatTpm(o.tpm)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
