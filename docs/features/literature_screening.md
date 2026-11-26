# Literature Screening and Grading

For each drug–disease candidate, the literature step retrieves PubMed abstracts, decides which ones are evidence, grades each one, and rolls the grades up into an overall direction and strength.

## Screen

Each abstract passes three per-paper checks, each a separate cached LLM call. The first confirms the paper studied this drug rather than another drug or the drug class. The second, the treats-disease gate, confirms the candidate disease was an efficacy target of the study. The third grades the paper.

The treats-disease gate admits a paper in two cases. A prevention study qualifies when the drug was given on purpose and the abstract reports a comparative result for the disease's incidence or onset, measured as a possible benefit. A treatment study qualifies when the condition the drug was given to treat is the candidate disease and the abstract reports an outcome for it. The gate rejects adverse-event and drug-risk studies, Mendelian randomization studies, results for a different disease, and abstracts that describe a trial's design without a result. It also rejects papers where the candidate is only the patient population (a smoking-cessation trial in people with depression treats nicotine dependence, not depression) or a physiological measure used to explain another treatment. When the model is unsure, the paper is rejected.

## Grade

The grading call labels each admitted paper as supporting, contradicting, mixed, or neutral for this drug in this disease. Neutral covers papers with no efficacy result, such as pharmacokinetics, safety-only, mechanism, narrative reviews, and cost models. The same call records the study design (human or not, controlled or not, interventional or not, pilot or not) and a 1–10 relevance score for how directly the result answers whether the drug works for the disease.

## Roll up

Only papers with an efficacy result (supporting, contradicting, or mixed) count toward the study count. Neutral papers are kept as context. A pair whose papers are all neutral gets direction "none" and strength "none".

When at least one efficacy paper studied people, only human papers decide the overall direction. Animal and in-vitro papers stay in the supporting and contradicting lists and in the summary, but they do not offset human trials. This catches cases like sildenafil for acute kidney injury, which read "mixed" because four rat studies were set against two negative human RCTs. When no human efficacy paper exists, every paper counts.

## Cache

The synthesis cache key includes the version of each per-paper check. Changing any of the three checks invalidates cached syntheses that were built from papers the old check admitted.

## Report

The report writer receives literature findings labelled by source and is told that the trial registry and the literature can disagree. The recent-papers pass reads 10 papers per pair.
