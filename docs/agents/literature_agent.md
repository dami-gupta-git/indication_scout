# Literature Agent

Judges the published evidence for one drug × disease pair. Sample data below is metformin × insulin resistance from `test_reports/metformin_2026-12-02_21-27-29.json`; long lists are shortened with `…`.

## Input

Start message: `Analyze metformin in insulin resistance`. The builder also receives the drug's FDA-approved indications (so the strength judge can exclude papers about approved sub-indications) and an optional drug profile.

| Tool | Data it receives or returns |
|---|---|
| `build_drug_profile` | ChEMBL ID, target gene symbols, mechanisms, ATC codes, drug type, label warnings, adverse events |
| `expand_search_terms` | LLM-generated PubMed queries (10 in this run) |
| `fetch_and_cache` | PMIDs matching those queries, abstracts cached and embedded (5,557 for this drug) |
| `semantic_search` | Top-k abstracts by embedding similarity to the disease (25 here) |
| `safety_search` | Safety literature and indication-specific harm |
| `synthesize` | Per-paper checks, then a structured `EvidenceSummary` |

Queries from `expand_search_terms`:

```
metformin AND "Insulin Resistance"
biguanides AND skeletal muscle
mitochondrial complex I inhibition AND skeletal muscle
NDUFS2 AND "Insulin Resistance"
GPD2 AND "Insulin Resistance"
Glucophage AND "Insulin Resistance"
metformin hydrochloride AND "Insulin Resistance"
… (10 total)
```

One abstract returned by `semantic_search`:

```json
{
  "pmid": "32601731",
  "title": "Metformin use in prediabetes: is earlier intervention better?",
  "abstract": "AIM: The aim of this study was to investigate the effectiveness of metformin in diabetes prevention in a prediabetic population across a range of fasting plasma glucose (FPG) levels at baseline. …",
  "similarity": 0.8065,
  "pubtype": ["Journal Article", "Randomized Controlled Trial"],
  "selected_by": ["relevance"],
  "pub_year": 2020
}
```

## Output

`LiteratureOutput` holds the queries, PMIDs, ranked abstracts, an `EvidenceSummary`, and a one-paragraph summary.

| Field | Sample |
|---|---|
| `search_results` | the 10 queries above |
| `pmids` | 5,557 PMIDs |
| `semantic_search_results` | 25 abstracts |
| `summary` | "Evidence synthesis complete for metformin in insulin resistance. Strong evidence with mixed direction retrieved from 25 top-ranked abstracts (top cosine similarity: 0.81) out of 5,557 cached PMIDs. Safety signal includes FDA black-box warning for lactic acidosis and FAERS pharmacovigilance signals." |

Key fields of the `EvidenceSummary`:

| Field | Sample |
|---|---|
| `strength` | `strong` |
| `direction` | `mixed` |
| `study_count` | 5 |
| `evidence_basis` | `drug_specific` |
| `is_observational` / `is_animal_only` | `false` / `false` |
| `supporting_pmids` | 20639355, 16595599, … (5) |
| `contradicting_pmids` | 20639355, 16595599, … (5) |
| `contradicting_trial_pmids` | 41285865 |
| `contaminated_pmids` | 32601731, 12502670, … (20) |
| `safety_severity` | `black_box` |
| `indication_harm` | `false` |
| `pharmacovigilance_summary` | "Open Targets/FAERS pharmacovigilance signals: lactic acidosis (logLR 27700.7; 7697 reports), acute kidney injury (logLR 10192.8; 5387 reports), …" |

`summary` (the prose in the evidence summary) begins: "The evidence on metformin for insulin resistance is mixed across populations and study designs. In obese adolescents, one RCT showed significant improvements in fasting insulin and HOMA-IR versus placebo (PMID: 18556965) …"

One of the five `key_findings`:

> In a 26-week randomized placebo-controlled trial in adults with type 1 diabetes, metformin 1500 mg had no significant effect on endogenous glucose production (mean difference 0.2 µmol/kgFFM/min, 95%CI -0.4 to 0.8, p=0.53), not supporting its use for hepatic insulin resistance in this population (PMID: 41285865).

The same PMID can appear in both the supporting and contradicting lists; this is intended (see CLAUDE.md, Report Conventions).
