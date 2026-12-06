# Roadmap

Open ideas. Bugs, small fixes and deferred items are in `for_me/todo.md`. Finished plans live in
`plans/done/`; open plans in `plans/open/`.

## 1. Integrate with TxGNN to provide drug priors

## 3. Preserve class-level evidence direction

`judge_literature_strength` flattens direction to "none" whenever `evidence_basis != "drug_specific"`
(enforced in `_parse_strength`), so a meaningful class-level negative — e.g. the whole GLP-1 class
failed in Parkinson's (NLY01 negative) — is discarded. Safe (omission over inaccuracy) but
informative for a repurposing tool. Fix additively: a SEPARATE `class_direction` field on
`LiteratureStrength` / `EvidenceSummary`, populated only for `class_level`, rendered as distinct
prose ("class-level signal: GLP-1 class failed in PD") and kept OUT of `es.strength` /
`es.direction` so the supervisor ranking path stays clean.

## 4. Clinical trials query quality

- Expand drug synonyms before querying. ChEMBL/DrugBank already have synonym lists. Pass the top N
  synonyms as an OR query (e.g. `metformin OR glucophage OR dimethylbiguanide`) to `query.intr`.
  This addresses false whitespace signals caused by trials registered under brand names or salt
  forms rather than the INN.

## 5. Literature agent — adaptive search

The literature tools run a fixed call sequence with no retry logic. Possible additions:

- **Low hit count broadening**: if `fetch_and_cache` returns fewer than ~20 PMIDs, call
  `expand_search_terms` again with a broader disease term (e.g. `"non-alcoholic steatohepatitis"`
  → `"liver disease"`) before proceeding to `semantic_search`.
- **Low similarity retry**: if `semantic_search` returns all similarity scores below ~0.6,
  try `fetch_and_cache` with different queries before calling `synthesize`.

## 7. Match curated approval lists on Open Targets IDs, not names (2026-12-05)

The hand-curated approval lists (approved, rejected, contaminated, combination-only) match a candidate by its exact
name. Open Targets renames diseases between releases, so an entry silently stops matching: bupropion's "obesity"
missed the candidate "obesity disorder", and obesity was labelled as having no approval relationship. The names were
brought up to date on 2026-12-05; the fix is to store Open Targets IDs and match them against each candidate's IDs.

- The approval check needs each candidate's IDs as an input; four callers and about 30 test calls change.
- The single-pair command has no disease ID; it would look up the typed name in Open Targets and use the top result.
- Four entries have no exact Open Targets record and need a decision: premenstrual dysphoric disorder (fluoxetine,
  sarafem) and scabies (ivermectin) have none; heart failure with reduced and with preserved ejection fraction
  (empagliflozin) are closest to systolic and diastolic heart failure.
- Tests have the same weakness: integration tests and the regression specs (`candidate_set_contains`,
  `required_in_ranked`, `forbidden_in_ranked`, their `aliases` lists) match diseases by name, so a rename can hide a
  regression. Semaglutide's candidate-list test forbade "obesity" while the candidate is now "obesity disorder". Move
  them to Open Targets IDs taken from real candidates, not from search alone. The semaglutide pipeline-stage candidate
  test is the first (branch `pipeline-stage-ids`).

## 11. Mechanism plausibility per drug-disease pair

The mechanism tool surfaces candidates from the drug's targets but does not judge biological plausibility for a given
drug and disease. A plausibility check would use target-level Open Targets data (disease associations, pathways,
safety liabilities, genetic constraint) and could act as a cheap filter before literature and trial work.

## 12. Regulatory data beyond openFDA labels

Withdrawn drugs are caught through Open Targets drug warnings, and approvals come from openFDA labels. Drugs@FDA and
FDA Drug Safety Communications are not used.
