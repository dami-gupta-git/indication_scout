# Supervisor Agent

Runs the other three agents, ranks the candidate diseases, and writes the final report. Sample data below is the metformin run saved as `test_reports/metformin_2026-12-02_21-27-29.json`; long lists are shortened with `…`.

## Input

Start message: `Find repurposing opportunities for metformin`. The supervisor gets only the drug name. Tools return:

| Tool | Data returned |
|---|---|
| `find_candidates` | merged candidate disease list, each line tagged `[competitor]`, `[mechanism]` or `[both]`; also seeds ChEMBL aliases and FDA-approved indications |
| `analyze_mechanism` | `MechanismOutput` (see [mechanism_agent.md](mechanism_agent.md)) |
| `analyze_literature` | `LiteratureOutput` per disease (see [literature_agent.md](literature_agent.md)) |
| `analyze_clinical_trials` | `ClinicalTrialsOutput` per disease (see [clinical_trials_agent.md](clinical_trials_agent.md)) |
| `get_drug_briefing` | aliases, approved indications, mechanism targets and disease associations |
| `critique_ranking` | a second reviewer checks the order and corrects blurb fields that contradict the Phase 3 facts |
| `finalize_supervisor` | ends the run with the ranked summary and blurbs |

Candidates come from competitor drugs that share the metformin targets and from the mechanism agent. Diseases the drug is already approved for are dropped before the list is returned. In this run the list held 16 diseases:

| Disease | Source |
|---|---|
| insulin resistance | both |
| polycystic ovary syndrome | both |
| inherited lipid metabolism disorder | both |
| infertility, miscarriage, preeclampsia, heart failure, type 1 diabetes mellitus, hyperandrogenism, sepsis, atherosclerosis, medulloblastoma, prostate cancer, breast cancer, endothelial dysfunction, duchenne muscular dystrophy | competitor |

## Output

`SupervisorOutput`.

| Field | Sample |
|---|---|
| `drug_name` | metformin |
| `candidate_diseases` | 63 diseases |
| `mechanism` | the `MechanismOutput` |
| `disease_findings` | 16 `CandidateFindings` (disease, disease ID, source, `approval_relationship`, literature, clinical trials, blurb) |
| `top_diseases` | 14 ranked diseases |
| `drug_safety_summary` etc. | drug-level boxed-warning, FAERS and literature safety text, shown once at the top of the report |
| `mechanism_graph` | drug → 51 targets → 14 candidates, each link carrying the target's overall score and per-datatype scores |
| `is_investigate` / `date_before` | `false` / `null` |

Each ranked candidate has a blurb. Two examples from this run:

| Field | insulin resistance | prostate cancer |
|---|---|---|
| `stage` | Phase 3 completed for this indication | Phase 3 on record, status unknown |
| `literature` | strong, mixed, RCT-backed / controlled | strong, contradicts, RCT-backed / controlled |
| `blocker` | Not approved for insulin resistance; evidence is mixed across populations with no clear regulatory pathway established. | Phase 3 reached but current programme status is unconfirmed; no approved indication for prostate cancer exists |
| `active_programs` | 3 Phase 3 active (NCT07297290, NCT06763328, NCT04578652) | 1 Phase 2/Phase 3 active (NCT00268476) |
| `key_risk` | Inconsistent efficacy signals across RCTs, particularly the failure to improve hepatic insulin resistance in type 1 diabetes | Consistent null results from well-powered RCTs effectively disprove efficacy for this indication |
| `verdict` | Live but bottlenecked | Closed signal |

Prostate cancer `prose`:

> Metformin has been studied in prostate cancer through multiple randomized controlled trials, including two large Phase 3 studies, and the evidence consistently fails to demonstrate clinical benefit — the MAST trial showed no reduction in progression on active surveillance and the STAMPEDE trial found no overall survival advantage in metastatic hormone-sensitive disease. The signal is closed: high-quality controlled trial evidence contradicts the hypothesis, and no active development programme is sufficient to reopen it.

Top of the ranked `summary`:

```
Candidates assessed for metformin:

1. insulin resistance — strong RCT-level evidence, mixed; Phase 3 completed, no dedicated approval
2. polycystic ovary syndrome — strong RCT-level evidence, mixed; safety signal present; Phase 3+ completed (Phase 4 highest)
3. infertility — strong RCT-level evidence, mixed; Phase 3 completed (Phase 4 highest)
4. miscarriage — strong RCT-level evidence, supports; Phase 3 completed
…
12. prostate cancer — strong RCT-level evidence, contradicts (drug failed); Phase 3 on record (status unknown), Phase 2 completed
13. breast cancer — strong RCT-level evidence, contradicts (drug failed); Phase 3 completed
Closed signals: prostate cancer, breast cancer
Evidence gate exclusions: duchenne muscular dystrophy — 0 relevant trials and no usable literature signal …
```
