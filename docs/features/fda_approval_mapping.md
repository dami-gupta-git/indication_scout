# FDA Approval Mapping

Before candidates are investigated, each candidate disease is compared with the drug's FDA label and given one approval label. This document covers how the labels are produced. [approval_awareness.md](approval_awareness.md) covers how the rest of the pipeline uses them.

## Labels

| Label | Meaning | Effect |
|---|---|---|
| approved | An approved indication or a narrower form of one | Dropped |
| combination_only | Approved only inside a fixed-dose combination product | Demoted |
| contaminated | A broader disease that contains an approved narrower one | Kept, overlap disclosed |
| none | A distinct disease the label does not cover | Kept |
| unresolved | The lookup could not judge it | Kept, reported as unresolved |

## Look up

1. ChEMBL expands the drug to all of its names: generic, brand, and salt forms.
2. Every matching openFDA label is fetched.
3. One model call judges every candidate against the combined label text. For each candidate it first writes a reason that quotes the closest indication and any restriction on the label, then the label.
4. All candidate labels are stored.

If openFDA returns no label text, the curated approvals table is turned into label-style text and judged by the same prompt. Verdicts made from the table are not cached, so the real label is used again once openFDA serves it.

## Fail

Any failure produces "unresolved", never "none". Unresolved labels are not cached. Failures include:

- the ChEMBL name lookup fails (a bare-name lookup can miss labels, such as sildenafil without Revatio);
- the FDA fetch errors;
- there is no label text and no table entry;
- the model's answer can't be parsed or leaves out a candidate.

## Combination products

An approvals-table entry can name a combination partner (bupropion with naltrexone for obesity). Such an entry produces combination_only and never counts as an approval of the drug alone.

## Consistency

- Candidates added later, through the mechanism route or a competitor merge, are labelled before the allowlist is published. Any labelled approved are dropped.
- The trials step reuses the pair's label instead of looking up approval again.
- When competitor drugs are selected, a withdrawn drug ranks alongside an approved one.
