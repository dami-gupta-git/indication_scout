import { describe, it, expect } from "vitest";
import {
  areaColors,
  buildGraph,
  candidateRows,
  evidenceColumns,
  lofConstraint,
  organExpression,
  profileTargets,
  safetyEvents,
} from "./graphData";
import sample from "../fixtures/sample-output.json";
import type { SupervisorOutput, TargetDetail } from "../types";

const result = structuredClone(sample) as unknown as SupervisorOutput;
for (const finding of result.disease_findings) {
  const search = finding.clinical_trials?.search;
  if (search && finding.clinical_trials) {
    finding.clinical_trials.search_coverage = {
      registry_query_matches: search.total_count,
      retrieved_records: search.total_count,
      classified_records: search.total_count,
      relevant_records: search.total_count,
      contaminated_records: 0,
      unreviewed_records: 0,
      coverage_complete: true,
      relevant_by_status: search.by_status,
    };
  }
}

const link = (target_symbol: string, overall_score: number, datatype_scores: Record<string, number> = {}) => ({
  target_symbol,
  overall_score,
  datatype_scores,
});
const candidate = (name: string, links: ReturnType<typeof link>[], therapeutic_areas: string[] = []) => ({
  candidate: name,
  disease_id: null,
  disease_name: name,
  therapeutic_areas,
  links,
});

// Two mechanisms: GLP1R alone, and a two-gene complex (S1, S2) standing in for metformin's many complex I subunits.
result.mechanism!.mechanisms_of_action = [
  {
    mechanism_of_action: "Glucagon-like peptide 1 receptor agonist",
    action_type: "AGONIST",
    target_ids: ["ENSG1"],
    target_symbols: ["GLP1R"],
  },
  {
    mechanism_of_action: "Complex X inhibitor",
    action_type: "INHIBITOR",
    target_ids: ["ENSG2", "ENSG3"],
    target_symbols: ["S1", "S2"],
  },
];

// 12 ranked candidates (links ordered by score, as saved): the 11th/12th fall outside the top 10;
// "nutritional disorder" has no target link.
result.mechanism_graph = {
  drug_name: "semaglutide",
  targets: [
    { symbol: "GLP1R", target_id: "ENSG1", action_types: ["AGONIST"] },
    { symbol: "S1", target_id: "ENSG2", action_types: ["INHIBITOR"] },
    { symbol: "S2", target_id: "ENSG3", action_types: ["INHIBITOR"] },
  ],
  candidates: [
    candidate(
      "type 1 diabetes mellitus",
      [
        link("S2", 0.9, { literature: 0.2, genetic_association: 0.7 }),
        link("GLP1R", 0.8, { clinical: 0.9, literature: 0.5 }),
        link("S1", 0.7),
      ],
      ["metabolic disease", "immune system disease"],
    ),
    candidate("parkinson disease", [link("GLP1R", 0.4, { weird_type: 0.1 })], ["phenotype", "nervous system disease"]),
    candidate("non-alcoholic fatty liver disease", [link("GLP1R", 0.6)]),
    candidate("nutritional disorder", []),
    candidate("cardiovascular disease", [link("GLP1R", 0.5)], ["metabolic disease"]),
    // (d6 below carries only a catch-all area, which is then used as its primary area.)
    candidate("d6", [link("GLP1R", 0.3)], ["phenotype"]),
    candidate("d7", [link("GLP1R", 0.3)]),
    candidate("d8", [link("GLP1R", 0.3)]),
    candidate("d9", [link("GLP1R", 0.3)]),
    candidate("d10", [link("GLP1R", 0.3)]),
    candidate("d11", [link("GLP1R", 0.3)]),
    candidate("d12", [link("GLP1R", 0.3)]),
  ],
};

describe("candidateRows", () => {
  const rows = candidateRows(result);

  it("returns the top 10 ranked diseases in ranking order, including unlinked ones", () => {
    expect(rows.map((r) => r.disease)).toEqual([
      "type 1 diabetes mellitus",
      "parkinson disease",
      "non-alcoholic fatty liver disease",
      "nutritional disorder",
      "cardiovascular disease",
      "d6",
      "d7",
      "d8",
      "d9",
      "d10",
    ]);
    expect(rows[3]).toEqual({
      disease: "nutritional disorder",
      links: [],
      bestScore: null,
      evidence: {},
      therapeuticAreas: [],
    });
  });

  it("groups links by mechanism and keeps the strongest score per evidence type across targets", () => {
    expect(rows[0]).toEqual({
      disease: "type 1 diabetes mellitus",
      links: [
        { mechanism: "Complex X inhibitor", actionType: "INHIBITOR", score: 0.9 },
        { mechanism: "Glucagon-like peptide 1 receptor agonist", actionType: "AGONIST", score: 0.8 },
      ],
      bestScore: 0.9,
      evidence: { literature: 0.5, genetic_association: 0.7, clinical: 0.9 },
      therapeuticAreas: ["metabolic disease", "immune system disease"],
    });
  });

  it("lists present evidence columns in display order, unknown types last", () => {
    expect(evidenceColumns(rows)).toEqual([
      ["genetic_association", "Genetic"],
      ["clinical", "Clinical"],
      ["literature", "Literature"],
      ["weird_type", "weird type"],
    ]);
  });

  it("colors each primary therapeutic area once, in order of first appearance, skipping catch-all areas", () => {
    expect([...areaColors(rows)]).toEqual([
      ["metabolic disease", "#2d6cdf"],
      ["nervous system disease", "#d9822b"],
      ["", "#9aa0ac"],
      ["phenotype", "#1d9b6c"],
    ]);
  });
});

describe("buildGraph", () => {
  const g = buildGraph(result);

  it("draws one node per mechanism, labeled drug→mechanism edges, and only linked diseases", () => {
    expect(g.nodes.filter((n) => n.kind === "mechanism").map((n) => n.label)).toEqual([
      "Complex X inhibitor",
      "Glucagon-like peptide 1 receptor agonist",
    ]);
    expect(g.edges.find((e) => e.target === "mechanism:Complex X inhibitor")).toEqual({
      id: "drug:semaglutide->mechanism:Complex X inhibitor",
      source: "drug:semaglutide",
      target: "mechanism:Complex X inhibitor",
      label: "INHIBITOR",
    });
    const diseases = g.nodes.filter((n) => n.kind === "disease").map((n) => n.label);
    expect(diseases).toHaveLength(9);
    expect(g.nodes.find((n) => n.id === "disease:type 1 diabetes mellitus")).toEqual({
      id: "disease:type 1 diabetes mellitus",
      kind: "disease",
      label: "type 1 diabetes mellitus",
      area: "metabolic disease",
    });
    expect(diseases).not.toContain("nutritional disorder");
    expect(diseases).not.toContain("d11");
  });

  it("links a disease once per mechanism, not once per gene", () => {
    const t1dSources = g.edges
      .filter((e) => e.target === "disease:type 1 diabetes mellitus")
      .map((e) => e.source)
      .sort();
    expect(t1dSources).toEqual([
      "mechanism:Complex X inhibitor",
      "mechanism:Glucagon-like peptide 1 receptor agonist",
    ]);
  });

  it("returns an empty graph when there is no mechanism or no saved graph", () => {
    expect(buildGraph({ ...result, mechanism: null })).toEqual({ nodes: [], edges: [] });
    expect(buildGraph({ ...result, mechanism_graph: null })).toEqual({ nodes: [], edges: [] });
  });
});

describe("profileTargets", () => {
  it("returns each top disease's strongest target once, with its mechanism and the diseases it leads", () => {
    const withIds = {
      ...result,
      mechanism: { ...result.mechanism!, drug_targets: { GLP1R: "ENSG1", S1: "ENSG2", S2: "ENSG3" } },
    };
    const targets = profileTargets(withIds);
    expect(targets.map((t) => t.symbol)).toEqual(["S2", "GLP1R"]);
    expect(targets[0]).toEqual({
      symbol: "S2",
      targetId: "ENSG3",
      mechanism: "Complex X inhibitor",
      diseases: ["type 1 diabetes mellitus"],
    });
    expect(targets[1].diseases).toEqual([
      "parkinson disease",
      "non-alcoholic fatty liver disease",
      "cardiovascular disease",
      "d6",
      "d7",
      "d8",
      "d9",
      "d10",
    ]);
  });
});

describe("target detail helpers", () => {
  const detail = (genetic_constraint: TargetDetail["genetic_constraint"]): TargetDetail => ({
    target_id: "ENSG1",
    symbol: "GLP1R",
    name: "glucagon like peptide 1 receptor",
    genetic_constraint,
    safety_liabilities: [
      { event: "heart rate increase", datasource: "Lynch" },
      { event: null, datasource: "X" },
      { event: "heart rate increase", datasource: "Y" },
      { event: "nausea", datasource: "Z" },
    ],
  });

  it("reads the loss-of-function LOEUF and converts the decile to 1–10", () => {
    const d = detail([
      { constraint_type: "mis", oe: 0.8, oe_lower: 0.7, oe_upper: 0.9, upper_bin: null },
      { constraint_type: "lof", oe: 0.47, oe_lower: 0.35, oe_upper: 0.63, upper_bin: 2 },
    ]);
    expect(lofConstraint(d)).toEqual({ loeuf: 0.63, oe: 0.47, decile: 3 });
  });

  it("returns null when there is no loss-of-function constraint", () => {
    expect(lofConstraint(detail([]))).toBeNull();
  });

  it("lists distinct named safety events in order", () => {
    expect(safetyEvents(detail([]))).toEqual(["heart rate increase", "nausea"]);
  });
});

describe("organExpression", () => {
  it("keeps each organ's highest tissue, skips missing medians, and falls back to the tissue name for no organ", () => {
    const result = organExpression([
      { tissue: "Artery - Aorta", organ: "blood vessel", median_tpm: 86.5, specificity_score: 0.7 },
      { tissue: "Artery - Tibial", organ: "blood vessel", median_tpm: 69.3, specificity_score: 0.76 },
      { tissue: "Testis", organ: "testis", median_tpm: null, specificity_score: null },
      { tissue: "Cells - EBV", organ: "", median_tpm: 2.0, specificity_score: 0.1 },
    ]);
    expect([...result]).toEqual([
      ["blood vessel", { tpm: 86.5, tissue: "Artery - Aorta" }],
      ["Cells - EBV", { tpm: 2.0, tissue: "Cells - EBV" }],
    ]);
  });
});
