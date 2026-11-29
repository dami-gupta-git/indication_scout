// Pure derivation of the drug → mechanism → disease view from SupervisorOutput.
// INTEGRITY: links come ONLY from the saved mechanism_graph (Open Targets associations between the drug's targets
// and the run's ranked diseases) — never invented. Targets are grouped under the drug's mechanism-of-action rows, so a
// drug whose mechanism spans many genes (metformin's complex I subunits) shows one mechanism node, not one per gene.
// Kept framework-agnostic (plain node/edge records) so it can be unit-tested without react-flow.

import type { CandidateExplanation, SupervisorOutput, TargetDetail, TissueExpression } from "../types";

export type NodeKind = "drug" | "mechanism" | "disease";

export interface GraphNode {
  id: string;
  kind: NodeKind;
  label: string;
  area?: string; // disease nodes: primary therapeutic area, "" when Open Targets lists none
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  label: string; // action type for drug→mechanism; "" for mechanism→disease
}

export interface GraphData {
  nodes: GraphNode[];
  edges: GraphEdge[];
}

/** One mechanism's link to a disease: the strongest association among the mechanism's targets. */
export interface MechanismLink {
  mechanism: string;
  actionType: string;
  score: number | null;
}

export interface CandidateRow {
  disease: string;
  links: MechanismLink[]; // strongest first; empty when no drug target links to the disease
  bestScore: number | null; // strongest association across all drug targets
  evidence: Record<string, number>; // per evidence type, the strongest score across all drug targets
  therapeuticAreas: string[];
}

// Ranked diseases shown in the graph and the heatmap.
export const MAX_TOP_CANDIDATES = 10;
// Targets profiled: each top disease's strongest-linked target, deduplicated, at most this many.
export const MAX_PROFILE_TARGETS = 8;

// Open Targets evidence types in display order, with column labels.
export const EVIDENCE_TYPES: [string, string][] = [
  ["genetic_association", "Genetic"],
  ["somatic_mutation", "Somatic"],
  ["clinical", "Clinical"],
  ["known_drug", "Known drug"],
  ["affected_pathway", "Pathways"],
  ["rna_expression", "Expression"],
  ["animal_model", "Animal model"],
  ["literature", "Literature"],
];

const AREA_PALETTE = ["#2d6cdf", "#d9822b", "#1d9b6c", "#c2417a", "#7a5bd6", "#8a6d1f", "#2a9db5", "#b43c3c"];
const AREA_NONE_COLOR = "#9aa0ac";

const nodeId = (kind: NodeKind, name: string) => `${kind}:${name}`;

/** The run's top ranked diseases, in ranking order. Empty when the run has no saved mechanism graph. */
export function topCandidates(result: SupervisorOutput): CandidateExplanation[] {
  return (result.mechanism_graph?.candidates ?? []).slice(0, MAX_TOP_CANDIDATES);
}

/** Top ranked diseases with their links grouped by mechanism of action and their evidence per type. */
export function candidateRows(result: SupervisorOutput): CandidateRow[] {
  const moas = result.mechanism?.mechanisms_of_action ?? [];

  return topCandidates(result).map((c) => {
    const links: MechanismLink[] = [];
    for (const moa of moas) {
      // c.links is ordered by score descending, so the first hit is the mechanism's strongest association.
      const best = c.links.find((l) => moa.target_symbols.includes(l.target_symbol));
      if (best === undefined) continue;
      links.push({
        mechanism: moa.mechanism_of_action,
        actionType: moa.action_type ?? "",
        score: best.overall_score,
      });
    }
    links.sort((a, b) => (b.score ?? 0) - (a.score ?? 0));

    const evidence: Record<string, number> = {};
    for (const l of c.links) {
      for (const [type, score] of Object.entries(l.datatype_scores)) {
        if (evidence[type] === undefined || score > evidence[type]) evidence[type] = score;
      }
    }

    return {
      disease: c.candidate,
      links,
      bestScore: c.links.length > 0 ? c.links[0].overall_score : null,
      evidence,
      therapeuticAreas: c.therapeutic_areas,
    };
  });
}

/** Evidence-type columns that have a score in at least one row, known types first in display order. */
export function evidenceColumns(rows: CandidateRow[]): [string, string][] {
  const present = new Set(rows.flatMap((r) => Object.keys(r.evidence)));
  const known = EVIDENCE_TYPES.filter(([type]) => present.has(type));
  const knownTypes = new Set(EVIDENCE_TYPES.map(([type]) => type));
  const other = [...present]
    .filter((type) => !knownTypes.has(type))
    .sort()
    .map((type): [string, string] => [type, type.replace(/_/g, " ")]);
  return [...known, ...other];
}

// Open Targets catch-all areas, used as the primary area only when a disease has no more specific one.
const GENERIC_AREAS = new Set(["phenotype", "genetic, familial or congenital disease"]);

/** A row's primary therapeutic area: the first specific one Open Targets lists, else the first listed, "" when none. */
export function primaryArea(row: CandidateRow): string {
  return row.therapeuticAreas.find((a) => !GENERIC_AREAS.has(a)) ?? row.therapeuticAreas[0] ?? "";
}

/** Color per primary therapeutic area, assigned in order of first appearance across the rows. */
export function areaColors(rows: CandidateRow[]): Map<string, string> {
  const colors = new Map<string, string>();
  let next = 0;
  for (const row of rows) {
    const area = primaryArea(row);
    if (colors.has(area)) continue;
    colors.set(area, area === "" ? AREA_NONE_COLOR : AREA_PALETTE[next++ % AREA_PALETTE.length]);
  }
  return colors;
}

/** Build the graph. Empty when the run has no saved mechanism graph or no top disease links to a mechanism. */
export function buildGraph(result: SupervisorOutput): GraphData {
  if (result.mechanism == null) return { nodes: [], edges: [] };

  const linked = candidateRows(result).filter((r) => r.links.length > 0);
  if (linked.length === 0) return { nodes: [], edges: [] };

  const nodes: GraphNode[] = [];
  const edges: GraphEdge[] = [];

  const drugNode = nodeId("drug", result.drug_name);
  nodes.push({ id: drugNode, kind: "drug", label: result.drug_name });

  const mechanisms = new Map<string, string>(); // mechanism → action type, in first-seen order
  for (const row of linked) {
    for (const l of row.links) {
      if (!mechanisms.has(l.mechanism)) mechanisms.set(l.mechanism, l.actionType);
    }
  }
  for (const [mechanism, actionType] of mechanisms) {
    const mId = nodeId("mechanism", mechanism);
    nodes.push({ id: mId, kind: "mechanism", label: mechanism });
    edges.push({ id: `${drugNode}->${mId}`, source: drugNode, target: mId, label: actionType });
  }

  for (const row of linked) {
    const dId = nodeId("disease", row.disease);
    nodes.push({ id: dId, kind: "disease", label: row.disease, area: primaryArea(row) });
    for (const l of row.links) {
      const mId = nodeId("mechanism", l.mechanism);
      edges.push({ id: `${mId}->${dId}`, source: mId, target: dId, label: "" });
    }
  }

  return { nodes, edges };
}

export interface ProfileTarget {
  symbol: string;
  targetId: string;
  mechanism: string; // "" when the target sits in no mechanism-of-action row
  diseases: string[]; // top diseases for which this is the strongest-linked target, in ranking order
}

/** Targets to profile: the strongest-linked target of each top disease, in order of first appearance. */
export function profileTargets(result: SupervisorOutput): ProfileTarget[] {
  const drugTargets = result.mechanism?.drug_targets ?? {};
  const moas = result.mechanism?.mechanisms_of_action ?? [];
  const bySymbol = new Map<string, ProfileTarget>();
  for (const c of topCandidates(result)) {
    const best = c.links[0];
    if (best === undefined) continue;
    const existing = bySymbol.get(best.target_symbol);
    if (existing) {
      existing.diseases.push(c.candidate);
      continue;
    }
    const targetId = drugTargets[best.target_symbol];
    if (targetId === undefined || bySymbol.size >= MAX_PROFILE_TARGETS) continue;
    bySymbol.set(best.target_symbol, {
      symbol: best.target_symbol,
      targetId,
      mechanism: moas.find((m) => m.target_symbols.includes(best.target_symbol))?.mechanism_of_action ?? "",
      diseases: [c.candidate],
    });
  }
  return [...bySymbol.values()];
}

export interface LofConstraint {
  loeuf: number; // upper bound of the loss-of-function observed/expected ratio; lower = less tolerant
  oe: number | null;
  decile: number | null; // 1–10, 1 = least tolerant
}

/** gnomAD loss-of-function constraint for a target; null when Open Targets has none (e.g. mitochondrial genes). */
export function lofConstraint(detail: TargetDetail): LofConstraint | null {
  const lof = detail.genetic_constraint.find((c) => c.constraint_type === "lof");
  if (lof === undefined || lof.oe_upper === null) return null;
  return { loeuf: lof.oe_upper, oe: lof.oe, decile: lof.upper_bin === null ? null : lof.upper_bin + 1 };
}

/** Distinct safety-liability event names for a target, in Open Targets order. */
export function safetyEvents(detail: TargetDetail): string[] {
  return [...new Set(detail.safety_liabilities.map((l) => l.event).filter((e): e is string => !!e))];
}

export interface OrganExpression {
  tpm: number; // highest GTEx median TPM among the organ's tissues
  tissue: string; // the tissue holding that value
}

/** Per organ, the highest-expressing GTEx tissue. Tissues without a median are skipped; "" organs keep their tissue name. */
export function organExpression(expression: TissueExpression[]): Map<string, OrganExpression> {
  const byOrgan = new Map<string, OrganExpression>();
  for (const t of expression) {
    if (t.median_tpm === null) continue;
    const organ = t.organ || t.tissue;
    const current = byOrgan.get(organ);
    if (current === undefined || t.median_tpm > current.tpm) byOrgan.set(organ, { tpm: t.median_tpm, tissue: t.tissue });
  }
  return byOrgan;
}
