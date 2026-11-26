# Clinical Trial Relevance

For each drug–disease candidate, the registry search returns trials that mention the drug and the disease. Each trial is then classified on its own as relevant, excluded, or combination-only. This replaces a single batch classification whose per-trial verdicts depended on the other trials in the batch and changed between runs. Every check is cached per trial, so a trial's verdict does not depend on which other trials were in the run.

## Classify

A trial runs through four checks in order. Each check sees only the trials that passed the previous one.

| # | Check | Passes when |
|---|---|---|
| 1 | Drug role | The drug is being studied, not used as a comparator, given as background care, or absent |
| 2 | Treats the disease | The trial set out to treat or prevent the candidate disease, as measured by its primary outcome |
| 3 | Approved subtype | The trial does not study an approved indication of the drug or a narrower form of one |
| 4 | Drug isolation | Some arm or pair of arms shows the drug's own effect |

A trial that fails checks 1–3, or gets an unusable answer from one of them, is excluded and records which check excluded it. A trial that fails check 4 goes to the combination-only list.

**Drug role.** The model reads the title, summary, and arms to name the agent the trial evaluates. If the drug appears only as a comparator arm, as a tracer, or in a withdrawal study, it is not being studied. If an arm lets the clinician choose one of several drugs, each of those drugs counts as studied.

**Treats the disease.** The model names the condition from the title, summary, and primary outcomes, not from the enrolled population. It rejects complications in patients who have the disease, pharmacokinetic and safety studies, related but distinct diseases, and arms that belong to a separate cohort aimed at a different condition.

**Approved subtype.** This check matches the conditions measured by the trial's primary outcomes against the approved indications, ignoring severity and stage qualifiers. A sibling disease, a broader parent disease, or a bare disease set against a minority-biomarker approval does not count as approved. A prevention trial in people who do not yet have the approved condition does not count either.

**Drug isolation.** Two independent checks have to agree. One model reads the arms and judges whether any arm or pair of arms isolates the drug. A second model lists the active ingredients of each intervention, and code compares the ingredient sets across arms. Each check alone was wrong on about one in six of its combination-only calls, in different trials. On the 26 trials both flagged across four drugs, both were correct. If they disagree or a call fails, the trial is kept. Placebo, behavioral interventions, and standard background therapy given to every arm do not count as active agents. That means a regimen of the drug plus one other agent, compared against that agent alone, still isolates the drug.

## Report

Combination-only trials do not count as evidence for the drug alone. Trial rows show up to 15 interventions and the registry description of each primary outcome. When an arm in an active pivotal trial is shared by three or more agents, it is flagged. Registrations of the same protocol, linked through EU trial numbers, are collapsed into one so they are not counted twice. The FDA approval line on the trials card uses the candidate's label from the approval mapping ([fda_approval_mapping.md](fda_approval_mapping.md)).
