// TS mirror of the backend Pydantic contracts. Sources of truth:
//   - api/schemas/analyses.py
//   - agents/supervisor/supervisor_output.py
//   - agents/{mechanism,clinical_trials,literature}/*_output.py
//   - models/model_clinical_trials.py, model_evidence_summary.py, model_open_targets.py
// Optional/None fields on the backend are `T | null` here. Pydantic defensive
// defaults mean list/dict/str/int fields are always present (never null).

export type JobStatus = "pending" | "running" | "done" | "error" | "cancelled";

export type EvidenceStrength = "strong" | "moderate" | "weak" | "none";

// ----- Mechanism -----

export interface MechanismOfAction {
  mechanism_of_action: string;
  action_type: string | null;
  target_ids: string[];
  target_symbols: string[];
}

export interface MechanismCandidate {
  target_symbol: string;
  action_type: string;
  disease_name: string;
  disease_id: string | null;
  disease_description: string;
  target_function: string;
}

export interface MechanismOutput {
  drug_targets: Record<string, string>; // gene symbol → Ensembl ID
  mechanisms_of_action: MechanismOfAction[];
  candidates: MechanismCandidate[];
  summary: string;
}

// Mirror of graph/model_graph.py. Absent on runs saved before the graph existed, so the field on
// SupervisorOutput is optional.
export interface GraphTarget {
  symbol: string;
  target_id: string;
  action_types: string[];
}

export interface TargetLink {
  target_symbol: string;
  overall_score: number | null;
  datatype_scores: Record<string, number>;
}

export interface CandidateExplanation {
  candidate: string;
  disease_id: string | null;
  disease_name: string;
  therapeutic_areas: string[];
  links: TargetLink[]; // ordered by overall_score, descending
}

export interface MechanismGraph {
  drug_name: string;
  targets: GraphTarget[];
  candidates: CandidateExplanation[]; // the run's ranking order
}

// Subset of models/model_open_targets.py TargetData read by the Mechanism tab's target profile.
export interface GeneticConstraint {
  constraint_type: string; // "syn", "mis", "lof"
  oe: number | null;
  oe_lower: number | null;
  oe_upper: number | null; // for "lof", this is LOEUF
  upper_bin: number | null; // LOEUF decile, 0 = least tolerant of loss of function
}

export interface SafetyLiability {
  event: string | null;
  datasource: string | null;
}

// Mirror of models/model_open_targets.py TissueExpression (GTEx, one row per tissue).
export interface TissueExpression {
  tissue: string;
  organ: string; // "" when Open Targets gives no parent biosample
  median_tpm: number | null;
  specificity_score: number | null;
}

export interface TargetDetail {
  target_id: string;
  symbol: string;
  name: string;
  genetic_constraint: GeneticConstraint[];
  safety_liabilities: SafetyLiability[];
}

// ----- Clinical trials -----

export interface Trial {
  nct_id: string;
  title: string;
  brief_summary: string | null;
  phase: string;
  overall_status: string;
  why_stopped: string | null;
  sponsor: string;
  // Registry class of the lead sponsor (INDUSTRY, NIH, FED, OTHER_GOV, OTHER, ...). Absent in results saved before it was kept.
  sponsor_class?: string;
  enrollment: number | null;
  start_date: string | null;
  completion_date: string | null;
}

export interface SearchTrialsResult {
  total_count: number;
  by_status: Record<string, number>;
  trials: Trial[];
}

export interface CompletedTrialsResult {
  total_count: number;
  trials: Trial[];
}

export interface TerminatedTrialsResult {
  total_count: number;
  trials: Trial[];
}

export interface TrialRelevanceCoverage {
  registry_query_matches: number;
  retrieved_records: number;
  classified_records: number;
  relevant_records: number;
  contaminated_records: number;
  unreviewed_records: number;
  coverage_complete: boolean;
  relevant_by_status: Record<string, number>;
}

export interface CompetitorEntry {
  sponsor: string;
  drug_name: string;
  drug_type: string | null;
  max_phase: string;
  trial_count: number;
  total_enrollment: number;
  most_recent_start: string | null;
}

export interface IndicationLandscape {
  total_trial_count: number | null;
  competitors: CompetitorEntry[];
  phase_distribution: Record<string, number>;
}

// Why the relevance checks excluded a trial; mirrors TrialExclusionReason in models/model_clinical_trials.py.
export const TRIAL_EXCLUSION_REASONS = [
  "not an interventional trial",
  "a different product registered under the drug's research code",
  "drug not given",
  "drug only the comparator",
  "drug only background treatment",
  "drug only one of several options or optional",
  "does not test the drug as a treatment for this disease",
  "studies an approved use",
] as const;
export type TrialExclusionReason = (typeof TRIAL_EXCLUSION_REASONS)[number];

// Matches between a pair's graded papers and its trials, each keyed by NCT number with the PMIDs behind it.
export interface TrialLiteratureLinks {
  // Relevant trials whose own primary paper reports a negative result for this drug in this indication.
  negative_results: Record<string, string[]>;
  // Trials the relevance checks excluded although a relevant graded paper reports them.
  excluded_with_paper: Record<string, string[]>;
  // Trials a relevant graded paper names that the registry search never returned.
  not_returned: Record<string, string[]>;
}

export interface ClinicalTrialsOutput {
  search: SearchTrialsResult | null;
  completed: CompletedTrialsResult | null;
  terminated: TerminatedTrialsResult | null;
  search_coverage: TrialRelevanceCoverage | null;
  completed_coverage: TrialRelevanceCoverage | null;
  terminated_coverage: TrialRelevanceCoverage | null;
  landscape: IndicationLandscape | null;
  summary: string;
  relevant_nct_ids: string[];
  contaminated_nct_ids: string[];
  exclusion_reasons?: Record<string, TrialExclusionReason>;
  disease_check_failed_nct_ids?: string[];
  trial_check_failures?: Record<string, "drug role" | "disease treatment" | "approved subtype">;
  // Rule-built trial-status label from the development stage and closure (e.g. "Phase 3 active"); "" when there is
  // no trial signal. Absent on results saved before the label existed.
  status?: string;
  // Null when the trial summary was written without the literature result; absent on results saved before the field.
  literature_links?: TrialLiteratureLinks | null;
}

// ----- Literature -----

export interface EvidenceSummary {
  summary: string;
  study_count: number;
  strength: EvidenceStrength;
  // Rule-built literature-status label from strength, direction and evidence basis (e.g. "Strong · supports").
  // Absent on results saved before the label existed.
  status?: string;
  key_findings: string[];
  supporting_pmids: string[];
  contradicting_pmids: string[];
  paper_check_failures?: Record<string, "drug identity" | "disease treatment" | "evidence grade">;
  // Relevant non-efficacy (PK/safety/mechanism) studies — cited as context, no direction.
  neutral_pmids: string[];
  safety_summary: string;
  regulatory_safety_summary: string;
  pharmacovigilance_summary: string;
  literature_safety_summary: string;
  label_safety_available: boolean | null;
  safety_pmids: string[];
  safety_severity: "withdrawn" | "black_box" | "serious" | "moderate" | "none" | null;
  indication_harm: boolean | null;
  indication_harm_summary: string;
  indication_harm_pmids: string[];
  // One entry per paper behind indication_harm_summary.
  indication_harm_findings: IndicationHarmFinding[];
}

export interface IndicationHarmFinding {
  pmid: string;
  adverse_outcome: string;
  evidence_quote: string;
}

export interface LiteratureOutput {
  pmids: string[];
  evidence_summary: EvidenceSummary | null;
  summary: string;
}

// ----- Supervisor (top-level) -----

export interface CandidateBlurb {
  stage: string;
  literature: string;
  blocker: string;
  active_programs: string;
  key_risk: string;
  watch: string;
  prose: string;
}

export interface CandidateFindings {
  disease: string;
  internal_id?: string | null;
  ot_ids?: string[];
  source: "competitor" | "mechanism" | "both";
  literature: LiteratureOutput | null;
  clinical_trials: ClinicalTrialsOutput | null;
  blurb: CandidateBlurb | null;
}

export interface SupervisorOutput {
  drug_name: string;
  candidate_diseases: string[];
  mechanism: MechanismOutput | null;
  disease_findings: CandidateFindings[];
  top_diseases: string[];
  summary: string;
  drug_safety_summary: string;
  drug_regulatory_safety_summary: string;
  drug_pharmacovigilance_summary: string;
  drug_literature_safety_summary: string;
  drug_safety_pmids: string[];
  mechanism_graph?: MechanismGraph | null;
}

export interface AppConfig {
  demo_mode: boolean;
  demo_drugs: string[];
}

export interface AnalysisCreated {
  job_id: string;
  status: JobStatus;
}

// One of the five fixed pipeline phases (see services/progress.py PHASES).
export type ProgressPhase =
  | "candidates"
  | "mechanism"
  | "trials"
  | "literature"
  | "summary";

export interface ProgressEvent {
  phase: ProgressPhase;
  message: string;
}

export interface AnalysisStatus {
  job_id: string;
  drug_name: string;
  status: JobStatus;
  result: SupervisorOutput | null;
  error: string | null;
  progress: ProgressEvent[];
}

export const TERMINAL_STATUSES: JobStatus[] = ["done", "error", "cancelled"];
