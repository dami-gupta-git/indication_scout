# Clinical Trials Agent

Describes the ClinicalTrials.gov record for one drug × disease pair and decides whether the indication is live or closed. Sample data below is metformin × insulin resistance from `test_reports/metformin_2026-12-02_21-27-29.json`; long lists are shortened with `…`.

## Input

Start message:

```
Analyze metformin in insulin resistance
DRUG FACT — first_approval (year first approved anywhere): 1995
DRUG FACT — FDA-approved indications of this drug: <list from the FDA label, or "(none)">
```

The first-approval year comes from ChEMBL; it is "unknown" when missing. Tools return:

| Tool | Data returned |
|---|---|
| `search_trials` | all-status registry query: total, per-status counts, top 50 trials by enrollment plus every ongoing trial |
| `get_completed` | completed trials: total, Phase 3 count, top 50 by enrollment |
| `get_terminated` | terminated trials with `why_stopped` text |
| `get_landscape` | competitors, phase distribution and recent starts for the indication |
| `check_fda_approval` | FDA label check for the pair |

A trial as the agent receives it:

```json
{
  "nct_id": "NCT00366301",
  "title": "The LANCET Trial: A Trial of Long-acting Insulin Injection to Reduce C-reactive Protein in Patients …",
  "study_type": "INTERVENTIONAL",
  "phase": "Phase 4",
  "overall_status": "TERMINATED",
  "why_stopped": "Interim analyses demonstrated futility. Thus, recruitment curtailed 10/08.",
  "mesh_conditions": [{"id": "D003924", "term": "Diabetes Mellitus, Type 2"}, …],
  "interventions": [{"intervention_type": "Drug", "intervention_name": "Insulin glargine injection", …}, …],
  "sponsor": "Brigham and Women's Hospital",
  "enrollment": 500,
  "start_date": "2006-08",
  "primary_outcomes": [{"measure": "Percentage Reduction in C-reactive Protein (CRP)", "time_frame": "14 weeks"}]
}
```

Landscape entry:

```json
{"sponsor": "Washington State University", "drug_name": "Metyrapone And Hydrocortisone", "max_phase": "Phase 4",
 "trial_count": 1, "statuses": ["RECRUITING"], "total_enrollment": 48, "most_recent_start": "2026-07-16"}
```

After the loop, services classify each retrieved trial (relevant, contaminated, combination-only) and compute the signals below.

## Output

`ClinicalTrialsOutput`.

| Field | Sample |
|---|---|
| `search` / `completed` / `terminated` | registry totals (219 / 144 / 13) with trial lists |
| `search_coverage` | 219 registry matches, 66 retrieved and classified, 12 relevant, 54 contaminated, 153 unreviewed, `coverage_complete: false` |
| `terminated_coverage` | 13 matches, all reviewed, 4 relevant, `coverage_complete: true` |
| `approval` | `is_approved: false`, `label_found: true`, `matched_indication: null` |
| `relevant_nct_ids` | 17 IDs (NCT00015626, NCT00682890, …) |
| `contaminated_nct_ids` | 76 IDs |
| `exclusion_reasons` | one reason per excluded trial |
| `closure` | `live` |
| `closure_reason` | "No relevant Phase 3 trial was terminated for safety or benefit–risk reasons; all terminations were due to operational factors such as low enrollment, funding …" |

Exclusion reasons seen: "does not test the drug as a treatment for this disease", "drug only background treatment", "drug only the comparator", "drug not given", "not an interventional trial".

`signals` (computed from relevant trials only):

```json
{
  "highest_completed_phase": "Phase 3",
  "has_completed_phase3": true,
  "completed_phase3_nct_ids": ["NCT01999686", "NCT04264897"],
  "has_active_phase3": true,
  "active_phase3_nct_ids": ["NCT07297290", "NCT06763328", "NCT04578652"],
  "phase3_terminated_for_cause": false,
  "dev_stage": "completed_phase3",
  "active_programs": "3 Phase 3 active (NCT07297290, NCT06763328, NCT04578652)"
}
```

`summary` (excerpt):

> Metformin has an extensive clinical trial history in insulin resistance and related metabolic conditions. Among the completed studies, NCT00015626 (Phase 2, completed) examined prevention of complications of insulin resistance including type-2 diabetes, and NCT01999686 (Phase 3, completed) evaluated metformin alongside DLBS3233 and their combination in PCOS. […] Three Phase 3 trials are currently recruiting: NCT07297290 […], NCT06763328 […], and NCT04578652 […].
