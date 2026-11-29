// Target profile cards: for each top disease's strongest-linked target, gnomAD loss-of-function tolerance (LOEUF) as
// a gauge and Open Targets safety liabilities. Target detail is fetched on demand from the drill-down endpoint.

import { useEffect, useState } from "react";
import { getTarget } from "../api";
import type { TargetDetail } from "../types";
import { lofConstraint, safetyEvents, type ProfileTarget } from "./graphData";

// LOEUF gauge spans 0–2; values above are drawn at the right edge.
const GAUGE_MAX = 2;
const MAX_SAFETY_EVENTS = 6;

type Load = { status: "loading" } | { status: "error"; message: string } | { status: "done"; detail: TargetDetail };

function LoeufGauge({ detail }: { detail: TargetDetail }) {
  const c = lofConstraint(detail);
  if (c === null) {
    return <p className="caption">No gnomAD constraint data for this gene.</p>;
  }
  const pct = Math.min(c.loeuf, GAUGE_MAX) / GAUGE_MAX * 100;
  return (
    <div>
      <div
        style={{
          position: "relative",
          height: 10,
          borderRadius: 5,
          background: "linear-gradient(to right, #c2417a, #e8c36a, #1d9b6c)",
          margin: "6px 0 4px",
        }}
      >
        <div
          style={{
            position: "absolute",
            left: `calc(${pct}% - 2px)`,
            top: -4,
            width: 4,
            height: 18,
            borderRadius: 2,
            background: "#1a1a1a",
          }}
        />
      </div>
      <div className="caption" style={{ display: "flex", justifyContent: "space-between" }}>
        <span>Less tolerant</span>
        <span>More tolerant</span>
      </div>
      <p className="caption" style={{ margin: "4px 0 0" }}>
        LOEUF {c.loeuf.toFixed(2)}
        {c.decile !== null && ` · decile ${c.decile} of 10`}
      </p>
    </div>
  );
}

function SafetyList({ detail }: { detail: TargetDetail }) {
  const events = safetyEvents(detail);
  if (events.length === 0) {
    return <p className="caption">None listed.</p>;
  }
  const shown = events.slice(0, MAX_SAFETY_EVENTS);
  return (
    <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
      {shown.map((e) => (
        <span
          key={e}
          className="caption"
          style={{ background: "#fbeaea", color: "#8a2b2b", borderRadius: 10, padding: "2px 8px" }}
        >
          {e}
        </span>
      ))}
      {events.length > shown.length && <span className="caption">+{events.length - shown.length} more</span>}
    </div>
  );
}

function TargetCard({ target, load }: { target: ProfileTarget; load: Load | undefined }) {
  return (
    <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div>
        <strong>{target.symbol}</strong>
        {load?.status === "done" && load.detail.name && <span className="caption"> · {load.detail.name}</span>}
        {target.mechanism && <p className="caption" style={{ margin: "2px 0 0" }}>{target.mechanism}</p>}
      </div>
      <div className="caption" style={{ fontWeight: 700 }}>
        Strongest link for: <span style={{ textTransform: "capitalize" }}>{target.diseases.join(", ")}</span>
      </div>
      {load === undefined || load.status === "loading" ? (
        <p className="caption">Loading…</p>
      ) : load.status === "error" ? (
        <p className="caption">Could not load target data: {load.message}</p>
      ) : (
        <>
          <div>
            <em className="caption">Tolerance to loss of function (gnomAD)</em>
            <LoeufGauge detail={load.detail} />
          </div>
          <div>
            <em className="caption">Safety liabilities (Open Targets)</em>
            <SafetyList detail={load.detail} />
          </div>
        </>
      )}
    </div>
  );
}

export function TargetProfiles({ targets }: { targets: ProfileTarget[] }) {
  const [loads, setLoads] = useState<Record<string, Load>>({});
  const ids = targets.map((t) => t.targetId).join(",");

  useEffect(() => {
    let cancelled = false;
    const wanted = ids === "" ? [] : ids.split(",");
    setLoads(Object.fromEntries(wanted.map((id) => [id, { status: "loading" } as Load])));
    for (const id of wanted) {
      getTarget(id)
        .then((detail) => {
          if (!cancelled) setLoads((prev) => ({ ...prev, [id]: { status: "done", detail } }));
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

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))", gap: 12 }}>
      {targets.map((t) => (
        <TargetCard key={t.targetId} target={t} load={loads[t.targetId]} />
      ))}
    </div>
  );
}
