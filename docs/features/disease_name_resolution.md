# Disease-Name Resolution

Candidate disease names come from Open Targets and other sources, but the trial registry search needs a MeSH descriptor. If a name does not resolve, the pair gets no trial search. This document covers how names are resolved and how unresolved candidates are handled.

## Resolve

The resolver tries three routes in order and reports which one succeeded.

| Route | What is tried | Example |
|---|---|---|
| label | The candidate name itself, against MeSH | — |
| canonical | The name the curated synonym table maps it to | "cocaine use disorder" resolves as "cocaine dependence" |
| ot_synonym | Each exact Open Targets synonym, in order; the first hit wins | "methamphetamine dependence" resolves through "amphetamine-related disorders" |

The Open Targets route uses exact synonyms only. Related, narrower, and broader synonyms and parent terms would change the disease's scope, so they are never tried. Open Targets measurement traits skip this route. When a trial search falls back to a broader term, the report says so. Misses are not cached, so the extra routes cost nothing when the first route succeeds.

## Rank unresolved candidates

When every route fails, the candidate's trial status is unknown, which is not the same as zero trials. An unresolved candidate stays in the ranked list after every candidate whose search ran, and its card says the trial status is unknown. If the model leaves such a candidate out of the ranking, it is added back.

If an unresolved candidate also has no usable literature signal (literature direction "none" or a study count of zero), the evidence gate excludes it. With no trials and no literature, there is nothing to rank it on. An example is "multiple sclerosis symptom measurement" for bupropion.
