# FDA Approval Mapping

Before candidates are investigated, each candidate disease is compared with the drug's FDA label and given one approval label. The label decides whether the candidate is dropped as an existing use, demoted, or kept. [approval_awareness.md](approval_awareness.md) describes how the labels are used further down the pipeline. This document covers how the labels are produced.

## Labels

| Label | Meaning | Effect |
|---|---|---|
| approved | The candidate is an approved indication or a narrower form of one | Dropped |
| combination_only | Approved only inside a fixed-dose combination product | Demoted |
| contaminated | A broader candidate that contains an approved narrower indication | Kept, overlap disclosed |
| none | A distinct disease the label does not cover | Kept |
| unresolved | The lookup could not judge the candidate | Kept, reported as unresolved |

## Look up

The drug name is expanded to all its known names (generic, brand, and salt forms) through ChEMBL, and every matching openFDA label is fetched. One LLM call judges all candidates against the combined label text. For each candidate, the model first writes a one-sentence reason that quotes the closest label indication, says why it could or could not cover the candidate, and quotes any explicit label restriction. It writes the label last. All candidate labels are stored, not only the ones that cause a drop.

If openFDA returns no label text, the curated approvals table is turned into label-style text and judged by the same prompt. This happened when openFDA dropped baricitinib's Olumiant label from its name index. Verdicts from the table are not cached, so the real label is used again once openFDA serves it.

## Fail

A failure produces "unresolved" and never "none". Failures include a ChEMBL failure, an FDA fetch error, no label text and no table entry, and a model answer that is unparseable or leaves out a candidate. If the salt-form lookup fails, the candidates also stay unresolved. A bare-name lookup can miss labels (sildenafil without Revatio misses pulmonary arterial hypertension), and a "none" judged from that partial label set would be cached as if it were conclusive. Unresolved labels are never cached.

## Combination products

Approvals-table entries can name a combination partner, such as bupropion with naltrexone for obesity. These entries never count as approvals of the drug alone and produce combination_only.

## Consistency

Candidates added after the first check, through the mechanism route or a competitor merge, are labelled before the allowlist is published, and any labelled approved are dropped. The clinical-trials step receives the same label for the pair instead of looking up approval again, so the trials card and the candidate drop cannot disagree. Open Targets WITHDRAWAL status ranks alongside APPROVAL when competitor drugs are selected.
