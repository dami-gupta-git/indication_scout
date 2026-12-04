# Mechanism Agent

Finds diseases linked to the drug's molecular targets. It reads Open Targets only. Sample data below comes from the metformin run saved as `test_reports/metformin_2026-12-02_21-27-29.json`; long lists are shortened with `…`.

## Input

The agent is started with one sentence: `Analyze the targets of metformin`. The supervisor also passes the drug's FDA-approved indications, used after the loop to drop diseases the drug already treats.

Tools return the following data to the agent.

`get_drug` returns the drug's mechanisms of action from Open Targets:

```
Found 2 mechanism(s) for metformin (CHEMBL1431): INHIBITOR (Mitochondrial complex I (NADH dehydrogenase) inhibitor), INHIBITOR (Mitochondrial glycerol-3-phosphate dehydrogenase inhibitor)
```

The 51 targets are mostly NDUF* / MT-ND* subunits of Complex I, plus GPD2 (`MT-ND6 → ENSG00000198695`, `NDUFA10 → ENSG00000130414`, …, `GPD2 → ENSG00000115159`). The prompt tells the agent to treat Complex I as one target and pick at most 3 targets.

`get_target_associations` returns, for one target, the disease associations that pass a signal threshold on the evidence types, ranked by overall score and capped. Each row is `disease_id | disease_name | overall score | per-datatype scores`. The saved run keeps this data as the drug → target → disease links in `mechanism_graph`; one link from it:

```json
{"candidate": "insulin resistance", "target_symbol": "MT-ND6", "overall_score": 0.426,
 "datatype_scores": {"literature": 0.705, "clinical": 0.665}}
```

## Output

`MechanismOutput`: targets, mechanisms, up to 10 candidates, and a summary.

| Field | Sample |
|---|---|
| `drug_targets` | 51 entries, gene symbol → Ensembl ID (`GPD2: ENSG00000115159`) |
| `mechanisms_of_action` | 2 entries; first: `INHIBITOR`, "Mitochondrial complex I (NADH dehydrogenase) inhibitor", 50 target symbols |
| `candidates` | 10 entries (below) |
| `summary` | 3–4 sentences |

A candidate keeps text context only; scores and direction labels are dropped after selection.

```json
{
  "target_symbol": "GPD2",
  "action_type": "INHIBITOR",
  "disease_name": "diabetes mellitus",
  "disease_id": "MONDO_0005015",
  "disease_description": "A metabolic disorder characterized by abnormally high blood sugar levels due to diminished production of insulin or insulin resistance/desensitization.",
  "target_function": "Calcium-responsive mitochondrial glycerol-3-phosphate dehydrogenase which seems to be a key component of the pancreatic beta-cell glucose-sensing device."
}
```

Summary text from the same run:

> Metformin acts primarily by inhibiting Mitochondrial Complex I (NADH dehydrogenase) and mitochondrial glycerol-3-phosphate dehydrogenase (GPD2), both of which reduce hepatic gluconeogenesis and lower blood glucose. […] GPD2 shows its strongest association with type 2 diabetes mellitus (overall score 0.709) […] and also surfaces associations with prostate cancer and thyroid cancer.

The approved-indication filter that removes diseases the drug already treats runs after the loop.
