# Disease-Name Resolution

The trial registry search needs a MeSH descriptor for each candidate disease. A candidate whose name does not resolve gets no trial search.

## Resolve

The resolver tries three routes in order and records which one succeeded.

| Route | Tries | Example |
|---|---|---|
| label | The candidate name itself | — |
| canonical | The name the curated synonym table maps it to | "cocaine use disorder" → "cocaine dependence" |
| ot_synonym | Each exact Open Targets synonym, first hit wins | "methamphetamine dependence" → "amphetamine-related disorders" |

- Only exact synonyms are tried. Related, narrower, and broader synonyms and parent terms would change the disease's scope.
- Open Targets measurement traits skip the synonym route.
- Misses are not cached.
- When a trial search falls back to a broader term, the report says so.

## Rank unresolved candidates

An unresolved candidate has unknown trial status, which is not the same as zero trials.

- It is ranked after every candidate whose search ran, and its card says the trial status is unknown.
- If the model leaves it out of the ranking, it is added back.
- If it also has no usable literature signal (direction "none" or zero studies), the evidence gate excludes it.
