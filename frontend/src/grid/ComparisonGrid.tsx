// Cross-disease comparison grid: one sortable row per investigated disease, with
// trial status, literature status, trial counts, and recruiting.
// Clicking a row focuses that disease across the other tabs (shared focus state).

import { useMemo, useState } from "react";
import type { SupervisorOutput } from "../types";
import { StatusBadge } from "../components/Badge";
import { buildGridRows, sortGridRows, type SortDir, type SortKey } from "./gridRows";

interface Column {
  key: SortKey;
  label: string;
  numeric: boolean;
  // First click sorts descending (highest first) instead of ascending.
  descFirst: boolean;
}

const COLUMNS: Column[] = [
  { key: "rank", label: "Rank", numeric: true, descFirst: false },
  { key: "disease", label: "Disease", numeric: false, descFirst: false },
  { key: "trialStatus", label: "Trial status", numeric: false, descFirst: true },
  { key: "literatureStatus", label: "Literature", numeric: false, descFirst: true },
  { key: "totalTrials", label: "Trials", numeric: true, descFirst: true },
  { key: "recruiting", label: "Recruiting", numeric: true, descFirst: true },
];

export function ComparisonGrid({
  result,
  focusDisease,
  onFocus,
}: {
  result: SupervisorOutput;
  focusDisease: string | null;
  onFocus: (disease: string) => void;
}) {
  const [sortKey, setSortKey] = useState<SortKey>("rank");
  const [sortDir, setSortDir] = useState<SortDir>("asc");

  const rows = useMemo(
    () => sortGridRows(buildGridRows(result), sortKey, sortDir),
    [result, sortKey, sortDir],
  );

  if (rows.length === 0) {
    return <p className="muted">No candidate diseases to compare.</p>;
  }

  const toggleSort = (key: SortKey) => {
    if (key === sortKey) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      // Rank and disease read ascending; counts and statuses read highest / furthest first.
      const col = COLUMNS.find((c) => c.key === key);
      setSortDir(col?.descFirst ? "desc" : "asc");
    }
  };

  const focusProps = (disease: string) => ({
    role: "button" as const,
    tabIndex: 0,
    "aria-selected": disease === focusDisease,
    onClick: () => onFocus(disease),
    onKeyDown: (e: React.KeyboardEvent) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        onFocus(disease);
      }
    },
  });

  return (
    <>
      {/* Mobile: stacked cards — the 7-column table is unreadable on a phone. */}
      <ul className="scorecard-cards">
        {rows.map((row) => (
          <li
            key={row.disease}
            className={`scorecard-card${row.disease === focusDisease ? " focused" : ""}`}
            {...focusProps(row.disease)}
          >
            <div className="scorecard-card-head">
              <span className="scorecard-rank">{row.rank}</span>
              <span className="scorecard-disease">{row.disease}</span>
            </div>
            <div className="scorecard-card-badges">
              <StatusBadge label={row.trialStatus} />
              <StatusBadge label={row.literatureStatus} />
            </div>
          </li>
        ))}
      </ul>

      <div className="table-scroll">
      <table className="comparison-grid">
        <thead>
          <tr>
            {COLUMNS.map((col) => {
              const active = col.key === sortKey;
              return (
                <th
                  key={col.key}
                  className={col.numeric ? "num" : undefined}
                  aria-sort={active ? (sortDir === "asc" ? "ascending" : "descending") : "none"}
                >
                  <button
                    type="button"
                    className={`sort-header${active ? " active" : ""}`}
                    onClick={() => toggleSort(col.key)}
                  >
                    {col.label}
                    {active && <span aria-hidden="true">{sortDir === "asc" ? " ▲" : " ▼"}</span>}
                  </button>
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const focused = row.disease === focusDisease;
            return (
              <tr
                key={row.disease}
                className={`grid-row${focused ? " focused" : ""}`}
                aria-selected={focused}
                tabIndex={0}
                onClick={() => onFocus(row.disease)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    onFocus(row.disease);
                  }
                }}
              >
                <td className="num">{row.rank}</td>
                <td>{row.disease}</td>
                <td>
                  <StatusBadge label={row.trialStatus} />
                </td>
                <td>
                  <StatusBadge label={row.literatureStatus} />
                </td>
                <td className="num">{row.totalTrials ?? "—"}</td>
                <td className="num">{row.recruiting ?? "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      </div>
    </>
  );
}
