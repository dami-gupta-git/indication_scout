# Clinical Trial Relevance

For each drug–disease candidate, the registry search returns trials that mention the drug and the disease. Each trial is then judged on its own as relevant, excluded, or combination-only. Every check is cached per trial, so a trial's verdict does not depend on which other trials were in the run.

## Classify

A trial goes through five checks in order, and each check sees only the trials that passed the previous one.

| # | Check | Passes when |
|---|---|---|
| 0 | Study type | The registry lists the trial as interventional (field check, no model call) |
| 1 | Drug role | The drug is under study, not a comparator, background care, or absent |
| 2 | Treats the disease | The trial aims to treat or prevent the candidate disease, as measured by its primary outcome |
| 3 | Approved subtype | For this candidate, the trial does not study an approved use of the drug or a narrower form of one |
| 4 | Drug isolation | Some arm, or pair of arms, shows the drug's own effect |

- Failing checks 0–3, or an unusable answer from checks 1–3, excludes the trial.
- Failing check 4 moves the trial to the combination-only list, which does not count as evidence for the drug alone.

## Check rules

**Study type**
- An observational record is excluded.
- A record with no study type listed is not excluded on this check.

**Drug role**
- The model reads the title, summary, arms, and the registry's other names for each intervention. A generic intervention such as "Antidepressant" may name the drug only in its other names.
- A drug used only as a comparator, as a tracer, or in a withdrawal study is not under study.
- If an arm lets the clinician choose one of several drugs, each option counts as under study.
- Known gap: such a trial can set the candidate's development stage.

**Treats the disease**
- The condition is read from the title, summary, and primary outcomes, not from who was enrolled.
- Rejects trials of complications in patients who have the disease.
- Rejects pharmacokinetic and safety studies.
- Rejects trials of related but distinct diseases.
- Rejects drug arms that belong to a separate cohort with a different aim.

**Approved subtype** (judged per candidate)
- The model finds the primary-outcome condition through which the trial studies the candidate, then matches it against the approved indications. Severity and stage qualifiers are ignored.
- A separate primary outcome for an approved condition does not decide the verdict for a different candidate.
- If no primary outcome measures the candidate and one measures an approved condition, the trial counts as approved use (for example, an osteoarthritis trial that measures only weight, where obesity is approved).
- These do not count as approved use: a sibling disease, a broader parent disease, a bare disease compared against a minority-biomarker approval, and prevention in people who don't yet have the approved condition.

**Drug isolation**
- Two independent checks must agree before a trial is marked combination-only:
  - a model reads the arms;
  - a model lists each intervention's ingredients, and code compares the arms.
- If the two disagree, or a call fails, the trial is kept.
- Placebo, behavioral interventions, and standard background therapy given to every arm are not counted as active agents. The drug plus one agent, compared against that agent alone, still isolates the drug.

## Report

The markdown report and the React trials tab group excluded trials by reason.

| Reason | From check |
|---|---|
| Not an interventional trial | Study type |
| Drug not given | Drug role |
| Drug only the comparator | Drug role |
| Drug only background treatment | Drug role |
| Drug given for a different condition | Treats the disease |
| Studies an approved use | Approved subtype |
| No usable answer | Any model check |

Payloads saved before reasons were recorded show "reason not recorded". Other report details:

- Trial rows show up to 15 interventions and the registry description of each primary outcome.
- An arm shared by three or more agents in an active pivotal trial is flagged.
- Registrations of the same protocol, linked by EU trial number, are merged into one.
- The FDA approval line uses the candidate's label from the approval mapping ([fda_approval_mapping.md](fda_approval_mapping.md)).
