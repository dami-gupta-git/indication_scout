# Target Assessment on the Mechanism Tab

The Mechanism tab shows how a drug's targets connect to the run's top candidate diseases, and profiles those targets
the way a target-assessment team would: genetic evidence, tolerance to loss of function, known safety liabilities and
tissue expression. Every value on the page comes from Open Targets, which the page states in its heading.

## Page layout

| Section | Content |
|---|---|
| How it works | One line per mechanism of action, with the mechanism's genes behind a collapsed toggle. The mechanism agent's summary follows. |
| Drug → mechanism → disease | A graph linking the drug to its mechanisms and each mechanism to the top ranked diseases it reaches. Disease nodes are outlined in their therapeutic-area color, with a legend. |
| Evidence behind each candidate | A heatmap with one row per top disease and one column per Open Targets evidence type. |
| Target profile | One card per profiled target: loss-of-function tolerance and safety liabilities. |
| Where the targets are expressed | An organ × target heatmap of GTEx expression. |

Clicking a disease in the graph or the evidence heatmap focuses it in the other tabs.

## Select diseases

The page uses the run's top 10 ranked diseases, in ranking order, whether they came from the mechanism agent or the
competitor path. Their target links come from the mechanism graph the supervisor saves after ranking: for each ranked
disease, every Open Targets association between one of the drug's targets and that disease, ordered by overall score.
A ranked disease with no associated target appears in the evidence heatmap as "No target link" and is left out of the
graph.

## Group targets by mechanism

Targets are grouped under the drug's mechanism-of-action rows, and the graph's middle column is the mechanism, not the
gene. Open Targets lists every subunit of a multi-protein target as a separate target, so metformin's single complex I
mechanism carries 51 genes, each associated with nearly every candidate at similar scores. Grouping turns that into one
node and one edge per disease. Where a disease links to several genes of the same mechanism, the strongest association
represents the mechanism.

## Color by therapeutic area

Each disease takes the first specific therapeutic area Open Targets lists for it. "Phenotype" and "genetic, familial or
congenital disease" are catch-alls that often come first, so they are skipped when a more specific area exists;
otherwise preeclampsia would be colored as a genetic disease. A disease with only a catch-all keeps it. Colors are
assigned in order of first appearance, and the graph and the heatmap share them.

## Show evidence types

Each heatmap cell is the strongest score of that evidence type across all of the drug's targets, and the Overall column
is the strongest overall association. Darker cells are stronger; empty cells mean Open Targets has no evidence of that
type. Only evidence types present in at least one row get a column. The overall score is Open Targets' weighted
combination, not a sum of the columns.

| Column | Open Targets source |
|---|---|
| Genetic | Human genetics, in practice GWAS credible sets for these candidates |
| Clinical | Drugs acting on the target that reached trials for the disease (ChEMBL); this can include the drug's own trials |
| Literature | Europe PMC text mining of target–disease co-mentions, separate from the Literature tab |
| Expression, Animal model, Pathways, Somatic | Expression changes in disease, mouse models, pathway and cancer evidence |

## Profile targets

The profiled targets are each top disease's strongest-linked target, deduplicated, at most 8. Each card names the gene,
its mechanism and the diseases it leads, then shows:

- **Tolerance to loss of function (gnomAD).** LOEUF, the upper bound of the observed-to-expected ratio of
  loss-of-function variants, drawn on a gauge from less to more tolerant, with its decile (1 = least tolerant). Low
  tolerance means people rarely carry a broken copy, which can flag on-target safety risk for an inhibitor. Genes encoded
  in mitochondrial DNA have no gnomAD constraint and say so.
- **Safety liabilities (Open Targets).** Distinct safety events recorded for the target, up to six, shown as Open
  Targets words them.

Open Targets returns the LOEUF decile as 0–9, with the 0–5 bin in a separate field; the backend model comment that says
0–5 is wrong.

## Show tissue expression

Expression comes from Open Targets' baseline expression for each target, filtered to GTEx: 51 healthy tissues grouped
into 25 organs, in transcripts per million (TPM). Each cell is the highest tissue within the organ; hovering names the
tissue. Shading is relative within each target's column, because absolute levels differ by thousands-fold between
genes (GLP1R against the mitochondrial genes).

Open Targets ignores the page index on baseline expression and caps page size at 3000, so the client fetches all rows in
one request. Targets carry about 1,400–1,500 rows across all sources. If the returned rows fall short of the reported
count, the client raises an error rather than showing partial data. Results are cached like the other target data.

## Load data

The graph and evidence heatmap read the saved run. The target cards and expression heatmap fetch on demand from the
drill-down endpoints when the tab opens, so existing runs and examples show them without a pipeline rerun. Each card and
each heatmap column loads and fails independently.

| Endpoint | Returns |
|---|---|
| `GET /api/targets/{ensembl_id}` | Full target record, including genetic constraint and safety liabilities |
| `GET /api/targets/{ensembl_id}/expression` | GTEx expression per tissue: tissue, organ, median TPM, specificity score |

## Tests

Frontend unit tests cover disease selection, mechanism grouping, evidence columns, area colors, target selection,
LOEUF reading, safety-event deduplication and the organ roll-up. Backend unit tests cover GTEx filtering and the
truncation error; an integration test checks PDE5A's expression against the live API.
