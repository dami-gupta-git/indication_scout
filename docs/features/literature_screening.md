# Literature Screening and Grading

For each drug–disease candidate, the literature step fetches PubMed abstracts, filters them, grades the ones that remain, and rolls the grades up into a direction, a strength, and a summary.

## Screen

Each abstract goes through three checks in order: two filters that can reject it, then a grade for the abstracts that remain. Each check is a separate cached model call.

1. **Drug identity.** The paper studies this drug, not another drug or the drug class.
2. **Treats the disease.** The candidate disease was an efficacy target of the study.
3. **Grade.** Described below.

The treats-disease filter admits a paper when either of these holds:

- **Prevention.** The drug was given on purpose, and the abstract reports a comparative result for the disease's onset as a possible benefit.
- **Treatment.** The drug was given to treat the candidate disease, and the abstract reports an outcome for it.

It rejects:

- adverse-event and drug-risk studies;
- Mendelian randomization studies;
- results for a different disease;
- abstracts that describe a trial without reporting its result;
- papers where the candidate is only the patient population (a smoking-cessation trial in people with depression);
- any paper the model is unsure about.

## Grade

The grade records the following for each paper:

| Field | Values |
|---|---|
| Verdict | supporting, contradicting, mixed, or neutral (no efficacy result: pharmacokinetics, safety-only, mechanism, review, cost model) |
| Design | human, controlled, interventional, pilot (each yes or no) |
| Relevance | 1–10, for how directly the result answers whether the drug works for the disease |
| Report type | primary (first report of a study's main results), secondary (further analysis of one study), or pooled (review, meta-analysis, or pooling of trials already reported) |
| Trials | Each trial the paper reports, by registry number or name |

A paper that first reports parallel trials, such as EVOKE and EVOKE+, is primary and lists each trial. A grade with no report type or trial list is unusable.

## Roll up

- Only supporting, contradicting, and mixed papers count as studies. Neutral papers are kept as context.
- If every paper is neutral, direction and strength are both "none".
- If at least one efficacy paper studied people, only human papers decide the direction. Animal and lab papers stay listed but cannot offset human trials.

## Cap strength

The synthesis model proposes a strength, and code lowers it to what the number of independent trials allows. The cap only ever lowers strength, and it applies only to drug-specific evidence.

| Strength | Requires |
|---|---|
| strong | 2 independent controlled trials |
| moderate | 1 controlled trial, a meta-analysis of controlled trials only, or 3 independent interventional human studies |
| weak | less than that |

Independent trials are counted this way:

- Every graded human efficacy paper counts, including papers outside the synthesis sample.
- Papers that share a registry number or trial name are the same trial.
- A paper that reports several trials adds each one.
- A primary report with no named trial counts as its own trial.
- A secondary report with no named trial counts as nothing.
- Pooled, pilot, and non-interventional papers never count as trials.

## Write the summary

The summary is written after the direction and strength are set, so it cannot contradict them.

- **One-sided verdict:** a separate call writes the summary and key findings from the decided verdict. If that call returns nothing usable, the summary is left empty.
- **No efficacy paper:** the summary is a fixed statement and there are no key findings.
- **Conflicting papers:** the direction judgment writes its own matching text.

## Cache

Each cached model answer is keyed on the model and the exact prompt text, so editing a prompt invalidates its answers. Derived results such as the rollup and the strength cap are recomputed on every run.
