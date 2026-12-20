"""Project-wide constants.

Tunable numeric limits (timeouts, retries, top-k, max results, concurrency,
etc.) live in config.py Settings and are overridable via environment variables
or alternate .env files (ENV_FILE=.env.test).

This file holds values that are structurally fixed: URLs, lookup maps,
keyword lists, and directory paths.
"""

import os
from pathlib import Path

# -- LLM defaults -----------------------------------------------------------
DEFAULT_LLM_MODEL: str = "claude-sonnet-4-6"
# Models that reject temperature (400 "temperature is deprecated for this model"). Requests to them leave it out.
MODELS_WITHOUT_SAMPLING_PARAMS: frozenset[str] = frozenset(
    {"claude-sonnet-5-5", "claude-opus-5-5"}
)
# The thinking setting that turns reasoning off, for models that think by default. Without it these models can put a
# thinking block before the answer text. Models not listed here do not think unless asked, so nothing is sent.
THINKING_OFF_BY_MODEL: dict[str, dict[str, str]] = {
    "claude-sonnet-5-5": {"type": "between_tools"},
}

# Third-party clients emit one INFO record for every successful HTTP request. Keep warnings and
# failures while omitting successful request chatter from application logs.
NOISY_THIRD_PARTY_LOGGERS: tuple[str, ...] = (
    "httpx",
    "httpx2",
    "httpcore",
    "urllib3",
    "openai",
    "anthropic",
)

# Analysis-duration histogram boundaries used by the 30-minute internal SLO and
# 45-minute proposed SLA. The final finite bucket preserves visibility for slow runs.
ANALYSIS_DURATION_BUCKETS_SECONDS: tuple[float, ...] = (
    30.0,
    60.0,
    120.0,
    300.0,
    600.0,
    900.0,
    1200.0,
    1800.0,
    2700.0,
    3600.0,
)

# -- Embedding --------------------------------------------------------------
# Chunk size for embed_async's lock-release loop. A large bulk embed (hundreds
# of abstracts) is encoded in chunks of this size, releasing the shared model
# lock between chunks so a concurrent caller's small query-embed can slip in
# rather than waiting for the whole batch (the `embed_query: 130s` stall). Total
# encode compute is unchanged — this only removes head-of-line blocking.
EMBED_LOCK_CHUNK_SIZE: int = 64

# Memory monitor cadence (memory_monitor.py): seconds between process-memory log samples while an analysis job is
# pending/running, and while the API is idle.
MEMORY_SAMPLE_ACTIVE_SECONDS: float = 5.0
MEMORY_SAMPLE_IDLE_SECONDS: float = 300.0

# -- Cache ------------------------------------------------------------------
# (cache dir resolution below; see SCOUT_CACHE_DIR override note)
# Anchored to the project root (two levels above this package's src/ dir) so
# that a single cache/ directory is used regardless of the working directory
# from which tests or scripts are launched.
_PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
# Defaults to <root>/cache; override via SCOUT_CACHE_DIR so the cache can live
# on a mounted persistent volume (e.g. Railway) instead of inside the image. When the
# env var is set it wins outright, so the local rename does not affect prod (Railway
# uses SCOUT_CACHE_DIR=/cache).
DEFAULT_CACHE_DIR: Path = (
    Path(os.environ["SCOUT_CACHE_DIR"])
    if os.environ.get("SCOUT_CACHE_DIR")
    else _PROJECT_ROOT / "cache"
)
TEST_CACHE_DIR: Path = _PROJECT_ROOT / "cache_test"
CACHE_TTL: int = 30 * 86400  # 30 days (relaxed: portfolio project, save time/tokens)

# Isolated LLM JUDGMENT calls (dev_stage, ct_summary, judge_interpretive).
# Equal to CACHE_TTL — a separate name is kept for call-site clarity at the judgment services.
# (Literature strength is no longer a separate judgment call — synthesize now grades it inline in
# its own cache entry.) The purpose-tuned source
# caches (CLINICAL_TRIALS_CACHE_TTL, PUBMED_PUBDATE_TTL, the approval-absence TTL) keep their own
# deliberately-set values below.
JUDGMENT_CACHE_TTL: int = CACHE_TTL

# -- Landing-page example cache ---------------------------------------------
# Drugs shown as one-click examples on the landing page. Each is run once and
# its full SupervisorOutput is cached on the persistent volume; a cached run
# older than EXAMPLE_CACHE_TTL_SECONDS is re-run lazily on the next request.
EXAMPLE_DRUGS: tuple[str, ...] = ("metformin", "semaglutide", "bupropion", "sildenafil")
EXAMPLE_CACHE_TTL_SECONDS: int = 60 * 86400  # 60 days
EXAMPLE_CACHE_DIR: Path = DEFAULT_CACHE_DIR / "examples"
# Committed seed snapshots copied into EXAMPLE_CACHE_DIR on startup when the
# persistent volume is empty (e.g. a fresh Railway deploy). captured_at.json
# holds {drug: epoch_seconds} so the seeded cache mtime reflects capture date.
EXAMPLE_SEED_DIR: Path = _PROJECT_ROOT / "seed_examples"

# -- Seed-report shortcut on analyse ----------------------------------------
# When a user analyses a drug, a committed seed report under EXAMPLE_SEED_DIR that
# is younger than SEED_REPORT_TTL_SECONDS (per captured_at.json) is loaded instead
# of running the agents.
SEED_REPORT_TTL_SECONDS: int = 30 * 86400  # 30 days

# -- Hardcoded FDA approvals (used during temporal holdouts) ----------------
# When the pipeline is run with --date-before, the live FDA-label lookup is
# replaced with a hardcoded {drug: [{disease, approved}]} table loaded from
# this JSON file. See PLAN_date_before.md for context.
DRUG_APPROVALS_PATH: Path = _PROJECT_ROOT / "drug_approvals.json"

# -- Open Targets -----------------------------------------------------------
# Pinned to the 26.12 release host; the default host was still serving 26.09 on 2026-12-03.
OPEN_TARGETS_BASE_URL: str = "https://api.2612.platform.opentargets.org/graphql"
# From 26.12, list fields are pages that default to 10 rows and give no error when cut off. "Complete" sizes must cover
# every row (the client raises when count exceeds rows); "capped" sizes deliberately keep only the top rows.
# Largest counts seen on 26.12: drug indications 204 (metformin), target candidates 99 (EGFR), disease candidates 1,398
# (neoplasm), drug warnings 5, mouse phenotypes 253 (TP53). The target query is rejected as "too complex" above 2,000.
OPEN_TARGETS_COMPLETE_PAGE_SIZE: int = 2000
OPEN_TARGETS_EVIDENCES_PAGE_SIZE: int = 200  # capped, per target-disease pair
OPEN_TARGETS_ADVERSE_EVENTS_PAGE_SIZE: int = 100  # capped
# 26.12 server error for evidences on some broad diseases (opentargets/issues#4770). Such a pair is skipped, not raised.
OPEN_TARGETS_EVIDENCES_QUERY_SIZE_ERROR: str = "Max query size exceeded"
# baselineExpression ignores the page index and caps size at 3000, so all rows must come in one request. Targets carry
# about 1,400-1,500 rows (mostly single-cell); a target above the cap raises rather than silently truncating.
OPEN_TARGETS_BASELINE_EXPRESSION_SIZE: int = 3000
OPEN_TARGETS_GTEX_DATASOURCE: str = "gtex"

# -- Open Targets overall-score recomputation (holdout leak removal) ---------
# OT's overall association score is a weighted harmonic sum over per-datasource
# scores, normalized by the harmonic sum of OT_PLATFORM_DATASOURCE_COUNT ones.
# We recompute it locally to drop the clinical_precedence datasource in holdout
# mode (it encodes current trials/approvals and leaks post-cutoff information).
# Default datasource weight is 1.0; only the entries below are downweighted.
# Source: https://platform-docs.opentargets.org/associations
OT_DATASOURCE_WEIGHTS: dict[str, float] = {
    "europepmc": 0.2,
    "expression_atlas": 0.2,
    "impc": 0.2,
    "cancer_biomarkers": 0.5,
}
OT_DEFAULT_DATASOURCE_WEIGHT: float = 1.0
# Fixed number of datasources OT normalizes the harmonic sum against. Empirically
# reproduces published overall_score to ~0.01 mean abs error.
OT_PLATFORM_DATASOURCE_COUNT: int = 29
# Datasources excluded from the recomputed score in holdout mode. clinical_precedence
# is the ChEMBL/known_drug channel (trials + approvals) — current data, hence leaky.
OT_LEAKY_DATASOURCES: set[str] = {"clinical_precedence"}

# -- ChEMBL -----------------------------------------------------------------
CHEMBL_BASE_URL: str = "https://www.ebi.ac.uk/chembl/api/data"
# A ChEMBL research code is sent to the trial registry only with a letter and at least this many digits; shorter codes
# match unrelated trials (tofacitinib "550", adalimumab "sb-5").
DRUG_RESEARCH_CODE_MIN_DIGITS: int = 3
# ChEMBL's molecule_type for a small molecule, and the registry intervention types a small molecule is not.
CHEMBL_SMALL_MOLECULE: str = "Small molecule"
REGISTRY_NON_SMALL_MOLECULE_TYPES: frozenset[str] = frozenset({"Biological", "Genetic"})
# A drug name shorter than this, letters and digits only, is not used to decide whether a trial names the drug.
DRUG_NAME_MATCH_MIN_CHARS: int = 5

# -- ClinicalTrials.gov -----------------------------------------------------
CLINICAL_TRIALS_BASE_URL: str = "https://clinicaltrials.gov/api/v2/studies"
CLINICAL_TRIALS_RECENT_START_YEAR: str = "2024"
# Top-N exemplar fetch cap for the pair-scoped trial query tools
# (search_trials / get_completed_trials / get_terminated_trials). Sorted by
# enrollment desc; counts that need the full population go through
# _count_trials_total (cheap countTotal API path) instead of a record fetch.
CLINICAL_TRIALS_FETCH_MAX: int = 50
# Number of literature shortlist positions reserved for publications linked from a relevant
# ClinicalTrials.gov record after the publication passes the exact-drug and disease-treatment gates.
LITERATURE_TRIAL_REFERENCE_RESERVE: int = 1
# The literature step screens the drug-named pool in relevance order (query similarity x publication-type
# boost), LITERATURE_SCREEN_BATCH papers at a time through the exact-drug and disease-treatment gates, and
# stops once LITERATURE_SCREEN_TARGET_PASSERS papers have passed both or LITERATURE_SCREEN_MAX_DEPTH papers
# have been read. The depth sweeps in scripts/validation/compare_literature_shortlist.py (bupropion,
# semaglutide) showed lightly studied pairs stop gaining passers by 30-50 while heavily studied pairs keep
# gaining to 120, so no fixed depth fits both (PLAN_literature_screening, Phase 1).
LITERATURE_SCREEN_MAX_DEPTH: int = 120
# Fixed window read when the LITERATURE_DEEP_SCREENING setting is off: the top-15 cutoff used before the adaptive screen.
LITERATURE_SHALLOW_DEPTH: int = 15
LITERATURE_SCREEN_BATCH: int = 20
# Most graded, same-trial-merged papers whose abstracts are sent to the synthesis call; above it, select_synthesis_set
# samples by direction. Set from the Phase 4 cap measurement (caps 15/25/40); table in for_me/findings.md.
LITERATURE_SYNTHESIS_MAX: int = 40
# The adaptive screen stops once synthesis can be filled.
LITERATURE_SCREEN_TARGET_PASSERS: int = LITERATURE_SYNTHESIS_MAX
# Literature strength cap (PLAN_strength_by_independent_trials): "strong" needs this many independent controlled trials;
# "moderate" needs one controlled trial, a meta-analysis of controlled trials, or this many independent interventional
# human studies.
STRENGTH_STRONG_MIN_CONTROLLED_TRIALS: int = 2
STRENGTH_MODERATE_MIN_CONTROLLED_TRIALS: int = 1
STRENGTH_MODERATE_MIN_INTERVENTIONAL_STUDIES: int = 3
# Slots each direction that has papers keeps when the synthesis sample is cut to LITERATURE_SYNTHESIS_MAX, so a minority
# direction (e.g. 5 supporting against 30 contradicting) is still read.
LITERATURE_DIRECTION_FLOOR: int = 2
# selected_by tags of the extra passes kept in the screening window; select_synthesis_set keeps at least one passer from
# each per direction when it has to cut.
LITERATURE_EXTRA_PASS_TAGS: tuple[str, ...] = ("recent",)
# Over-fetch multiplier for the publication-type rerank: this many times the depth are pulled by
# similarity before the boost reorders them, so a 2x RCT boost deep in the list can still reach the top.
LITERATURE_RERANK_HEADROOM: int = 10
# Recent pass: after the adaptive window, add up to this many rerank candidates published in the last
# LITERATURE_RECENT_YEARS (of the run year, or of date_before's year in holdout runs) that the window missed, in
# relevance order. Kept by the PLAN_literature_screening Phase 3 ablation; the other passes tested were rejected.
# Cut from 20 to 10 on 2026-11-17 for cost: in the semaglutide run of that day the recent pass read 312 of 552 papers,
# and 27 cited papers sat at recent ranks 11-20, all in pairs with deep evidence (stroke, heart failure, myocardial
# infarction, Alzheimer disease, hyperglycemia).
LITERATURE_RECENT_BUDGET: int = 10
LITERATURE_RECENT_YEARS: int = 3
# Output-token limit for the literature synthesis call. The model writes a per-abstract classification before its JSON
# (about 150 output tokens per abstract: semaglutide x heart failure, 54 abstracts, 8,207 tokens), so the output grows
# with the window, which can reach LITERATURE_SCREEN_MAX_DEPTH + LITERATURE_TRIAL_REFERENCE_RESERVE +
# LITERATURE_RECENT_BUDGET abstracts (about 21k tokens). At the shared 8,192 limit that pair was cut off mid-JSON.
SYNTHESIS_MAX_TOKENS: int = 32000
# Operational chunk size for batched PubMed Secondary Source ID queries. This limits URL length;
# results from every chunk still form one evidence lane.
PUBMED_NCT_QUERY_BATCH_SIZE: int = 50
# Ongoing statuses fetched in full for pair-scoped analysis. The enrollment-ranked exemplar slice
# can omit small active studies and make a live programme appear inactive.
CLINICAL_TRIALS_ACTIVE_STATUSES: tuple[str, ...] = (
    "RECRUITING",
    "ACTIVE_NOT_RECRUITING",
    "NOT_YET_RECRUITING",
    "ENROLLING_BY_INVITATION",
    "SUSPENDED",
)
# Per-source cache TTL for ClinicalTrials.gov pair-scoped queries
# (get_completed_trials / get_terminated_trials). Longer than the global
# CACHE_TTL because trial status transitions are slow.
CLINICAL_TRIALS_CACHE_TTL: int = (
    60 * 86400
)  # 60 days (relaxed: portfolio project, save time/tokens)
# Registry intervention types that cannot be a therapeutic agent. A trial whose interventions are
# ALL of these types is studying the diagnostic/device/tracer/procedure itself — the drug may be
# administered, but no arm delivers it as treatment and no clinical outcome is registered. Stored
# title-cased to match ClinicalTrialsClient's normalization of the API's SCREAMING_SNAKE types.
NON_THERAPEUTIC_INTERVENTION_TYPES: frozenset[str] = frozenset(
    {"Diagnostic Test", "Device", "Radiation", "Procedure"}
)

# -- PubMed / NCBI ----------------------------------------------------------
NCBI_BASE_URL: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_SEARCH_URL: str = f"{NCBI_BASE_URL}/esearch.fcgi"
PUBMED_FETCH_URL: str = f"{NCBI_BASE_URL}/efetch.fcgi"
PUBMED_SUMMARY_URL: str = f"{NCBI_BASE_URL}/esummary.fcgi"

# Process-wide cap on concurrent in-flight requests to NCBI eutils. With a
# valid NCBI api_key the per-IP rate ceiling is 10 req/sec; 8 leaves headroom
# for retry/backoff traffic and for the MeSH resolver, which uses the same IP.
PUBMED_MAX_CONCURRENT_REQUESTS: int = 8

# PubMed ESearch exposes at most the first 10,000 matching PMIDs. A complete
# direct-query search must fail above this limit instead of returning a partial set.
PUBMED_ESEARCH_MAX_RESULTS: int = 10_000

# Pre-call sleep on every uncached PubMed search.
PUBMED_SEARCH_SLEEP_SECONDS: float = 1.0

# NCBI efetch intermittently returns a truncated/error body under an HTTP 200, which fails XML
# parsing. Re-fetch the batch a few times with backoff before surfacing the error.
PUBMED_EFETCH_PARSE_RETRIES: int = 3
PUBMED_EFETCH_PARSE_BACKOFF_SCHEDULE: list[float] = [1.0, 2.0, 4.0]

# NCBI eutils reports transient backend failures as HTTP 400 with an <ERROR> body that starts with
# "Error" ("Error occurred: cannot get document summary", "Error: External viewer error: Empty
# Response ... Status: Timeout"). Request errors do not ("ID list is empty!", "Invalid uid ...",
# "API key invalid"). Bodies with this prefix are retried like a 429; every other 400 stays fatal.
NCBI_TRANSIENT_ERROR_PREFIX: str = "Error"

# -- MeSH resolver ----------------------------------------------------------
NCBI_ESEARCH_URL: str = f"{NCBI_BASE_URL}/esearch.fcgi"
NCBI_ESUMMARY_URL: str = f"{NCBI_BASE_URL}/esummary.fcgi"
MESH_RESOLVER_TTL_SECONDS: int = (
    60 * 60 * 24 * 60
)  # 60 days (relaxed: portfolio project, save time/tokens)
MESH_RESOLVER_MAX_CONCURRENT: int = 5

# -- Clinical stage ranking (Open Targets) ----------------------------------
# Maps maximumClinicalStage / maxClinicalStage string values to numeric ranks
# for comparison. Higher rank = further in pipeline. PHASE_4 is post-approval: target drug rows report it in place of
# APPROVAL for approved drugs with phase 4 trials. WITHDRAWAL ranks with APPROVAL: on a target drug row it is the
# highest stage across the drug's clinical reports, and Open Targets orders it above APPROVAL, so one withdrawal record
# from any regulator sets it. Metformin carries it for four EMA type 2 diabetes authorisations, as do sildenafil,
# celecoxib and aspirin, alongside drugs pulled from the market (rofecoxib, cerivastatin). A withdrawal follows an
# approval, so the drug reached approval either way.
CLINICAL_STAGE_RANK: dict[str, int] = {
    "UNKNOWN": 0,
    "PRECLINICAL": 1,
    "IND": 2,
    "EARLY_PHASE_1": 3,
    "PHASE_1": 4,
    "PHASE_1_2": 5,
    "PHASE_2": 6,
    "PHASE_2_3": 7,
    "PHASE_3": 8,
    "PREAPPROVAL": 9,
    "APPROVAL": 10,
    "WITHDRAWAL": 10,
    "PHASE_4": 11,
}
# Cache-key version for the Open Targets competitor lists (raw, and the merged lists built from them). Bump when the
# competitor selection logic changes, e.g. CLINICAL_STAGE_RANK, so cached lists built under the old rule are not reused.
OPEN_TARGETS_COMPETITOR_LOGIC_VERSION: str = "own_trial_diseases_v3"

# Cache of "same disease" decisions: per Open Targets disease ID, the IDs the merge model has put in one group with it.
# Only "same" is stored; two diseases never grouped are undecided, not different.
SAME_DISEASE_NS: str = "same_disease"

# -- Interaction type mapping (Open Targets) --------------------------------
INTERACTION_TYPE_MAP: dict[str, str] = {
    "intact": "physical",
    "signor": "signalling",
    "reactome": "enzymatic",
    "string": "functional",
}

# -- Overly broad disease terms (used for filtering in competitors and normalization) --
BROADENING_BLOCKLIST: frozenset[str] = frozenset(
    {
        "cancer",
        "carcinoma",
        "tumor",
        "tumour",
        "neoplasm",
        "malignancy",
        "disease",
        "disorder",
        "syndrome",
        "indication",
        "pain",
        "arthritis",
        "inflammation",
    }
)
# -- Candidate disease synonym groups --------------------------------------
# Lowercased alias → canonical disease name. Two candidate-list entries that map to the same canonical
# name are the same disease under two names and collapse to one entry. Synonyms ONLY: a name here must
# denote the same disease with the same trial population. Parent/child pairs (diabetes mellitus vs type
# 2 diabetes mellitus) and disease/symptom pairs (chronic fatigue syndrome vs fatigue) do NOT belong —
# they have different populations and merging them would move evidence between them.
DISEASE_SYNONYM_CANONICAL: dict[str, str] = {
    "obesity": "obesity",
    "obesity disorder": "obesity",
    "infertility": "infertility",
    "infertility disorder": "infertility",
    "lipid metabolism disorder": "lipid metabolism disorder",
    "disorder of lipid metabolism": "lipid metabolism disorder",
    "non-small cell lung cancer": "non-small cell lung cancer",
    "non-small cell lung carcinoma": "non-small cell lung cancer",
    "nsclc": "non-small cell lung cancer",
    "chronic fatigue syndrome": "chronic fatigue syndrome",
    "myalgic encephalomyelitis": "chronic fatigue syndrome",
    "me/cfs": "chronic fatigue syndrome",
    "myalgic encephalomeyelitis/chronic fatigue syndrome": "chronic fatigue syndrome",
    "myalgic encephalomyelitis/chronic fatigue syndrome": "chronic fatigue syndrome",
    "covid-19": "COVID-19",
    "coronavirus disease 2019": "COVID-19",
    "chronic obstructive pulmonary disease": "chronic obstructive pulmonary disease",
    "copd": "chronic obstructive pulmonary disease",
    "polycystic ovary syndrome": "polycystic ovary syndrome",
    "pcos": "polycystic ovary syndrome",
    "autosomal dominant polycystic kidney disease": "autosomal dominant polycystic kidney disease",
    "adpkd": "autosomal dominant polycystic kidney disease",
    "benign prostatic hyperplasia": "benign prostatic hyperplasia",
    "bph": "benign prostatic hyperplasia",
    "coronary artery disease": "coronary artery disease",
    "coronary artery disorder": "coronary artery disease",
    "stroke": "stroke",
    "stroke disorder": "stroke",
    "plasma cell myeloma": "plasma cell myeloma",
    "multiple myeloma": "plasma cell myeloma",
    "atopic dermatitis": "atopic dermatitis",
    "atopic eczema": "atopic dermatitis",
    "graft versus host disease": "graft versus host disease",
    "graft vs host disease": "graft versus host disease",
    "graft-versus-host disease": "graft versus host disease",
    "gvhd": "graft versus host disease",
    "obstructive sleep apnea": "obstructive sleep apnea",
    "obstructive sleep apnea syndrome": "obstructive sleep apnea",
    "osa": "obstructive sleep apnea",
    "pseudotumor cerebri": "pseudotumor cerebri",
    "idiopathic intracranial hypertension": "pseudotumor cerebri",
    "alzheimer disease": "alzheimer disease",
    "alzheimer's disease": "alzheimer disease",
    "parkinson disease": "parkinson disease",
    "parkinson's disease": "parkinson disease",
    "cocaine dependence": "cocaine dependence",
    "cocaine abuse": "cocaine dependence",
    "cocaine use disorder": "cocaine dependence",
    "cocaine-related-disorder": "cocaine dependence",
}

# MeSH resolution: a candidate label ending in this suffix is an Open Targets measurement trait, not a disease, and is
# not resolved through its Open Targets synonyms ("multiple sclerosis symptom measurement" would otherwise resolve to
# Multiple Sclerosis). The Open Targets "measurement" therapeutic area is not used instead: it also tags Miscarriage.
MESH_FALLBACK_SKIP_SUFFIX: str = "measurement"

# -- Stop-reason keywords → category (ClinicalTrials.gov) ------------------
# Order matters: _classify_stop_reason takes the first match, so more specific
# phrases must appear before broader ones. Examples observed in real CT.gov
# stop-reason text that motivated each entry are noted inline.
STOP_KEYWORDS: dict[str, str] = {
    # -- Disambiguate "futility" variants (specific → general) ---------------
    # "enrollment futility" = operational futility, not efficacy
    "enrollment futility": "enrollment",
    "recruitment futility": "enrollment",
    # otherwise "futility" is an efficacy stop
    "futility": "efficacy",
    # -- Efficacy: explicit-phrase forms ------------------------------------
    "lack of efficacy": "efficacy",
    "no benefit": "efficacy",
    "no significant difference": "efficacy",
    # seen on solanezumab Phase 3s; common phrasing for endpoint misses
    "did not meet the primary endpoint": "efficacy",
    "did not meet the study's primary endpoint": "efficacy",
    "did not meet the target efficacy": "efficacy",
    "primary endpoint was not met": "efficacy",
    "primary endpoint not met": "efficacy",
    "not meet its primary endpoint": "efficacy",
    # seen on metformin × diabetes (NCT02111096) and similar benefit/risk phrasing
    "benefit-risk profile did not support": "efficacy",
    "positive benefit: risk": "efficacy",  # "insufficient evidence to support a positive benefit: risk profile"
    "positive benefit-risk": "efficacy",
    "positive benefit/risk": "efficacy",
    "not support continued development": "efficacy",
    "insufficient scientific evidence": "efficacy",
    "meaningful benefit": "efficacy",
    "insufficient target engagement": "efficacy",
    # -- Safety: explicit-phrase forms (hepatic is the dominant real-world form)
    "liver safety": "safety",
    "hepatic safety": "safety",
    "liver enzyme": "safety",  # covers "liver enzymes", "liver enzyme elevations"
    "transaminase": "safety",  # covers "transaminases", "transaminase elevations"
    "hepatotoxicity": "safety",
    "nonclinical safety": "safety",
    "safety finding": "safety",  # covers "safety findings"
    # seen on atabecestat × AD (NCT02569398) — canonical hepatotoxicity stop
    "change in benefit-risk profile": "safety",
    "side effect": "safety",
    "adverse event": "safety",
    "toxicity": "safety",
    "safety concern": "safety",
    "safety signal": "safety",
    "clinical hold": "safety",
    # -- Broader terms (these fire if nothing above matched) -----------------
    "efficacy": "efficacy",
    "enrollment": "enrollment",
    "accrual": "enrollment",
    "recruitment": "enrollment",
    "business": "business",
    "strategic": "business",
    "funding": "business",
    "commercial": "business",
}

NEGATION_PREFIXES: list[str] = ["no ", "not ", "unrelated to ", "without ", "non-"]

# -- Vaccine name keywords (for landscape competitor filtering) -------------
# Biologicals whose names match any of these substrings are classified as
# vaccines and excluded from the competitive landscape — they are not
# mechanism competitors for small-molecule or biologic drugs.
VACCINE_NAME_KEYWORDS: frozenset[str] = frozenset(
    {
        "vaccine",
        "vax",
        "immuniz",
        "immunis",
        "toxoid",
        "vacuna",
    }
)

MECHANISM_SIGNAL_KEYS: frozenset[str] = frozenset(
    {"genetic_association", "literature", "affected_pathway"}
)

# Drug action types that produce loss-of-function on the target.
LOF_ACTION_TYPES: frozenset[str] = frozenset(
    {
        "INHIBITOR",
        "ANTAGONIST",
        "NEGATIVE ALLOSTERIC MODULATOR",
        "NEGATIVE MODULATOR",
        "BLOCKER",
    }
)

# Drug action types that produce gain-of-function on the target.
GOF_ACTION_TYPES: frozenset[str] = frozenset(
    {
        "AGONIST",
        "ACTIVATOR",
        "POSITIVE ALLOSTERIC MODULATOR",
        "POSITIVE MODULATOR",
        "PARTIAL AGONIST",
    }
)

# -- Supervisor top-N evidence gate -----------------------------------------
# A candidate is excluded from the supervisor's top-N ranking (summary +
# blurbs) when it has both zero clinical trials AND fewer than this many
# PubMed PMIDs. Investigated candidates that fail this gate still appear in
# disease_findings (per-disease Candidate Findings section) but are dropped
# from top_diseases and from the blurbs list.
SUPERVISOR_MIN_PMIDS_NO_TRIALS: int = 5

# Random per-candidate delay before a fanned-out investigation starts (before the semaphore is
# acquired), so N candidates do not all begin their heavy embedding/LLM calls in the same instant.
# Spreads CPU/memory load within one run and across concurrently running drug processes (e.g. two
# regression drugs sharing a runner); does not change per-candidate analysis logic.
SUPERVISOR_CANDIDATE_JITTER_MAX_SECONDS: float = 3.0

# -- openFDA ----------------------------------------------------------------
OPENFDA_BASE_URL: str = "https://api.fda.gov/drug/label.json"
OPENFDA_LABEL_LIMIT: int = 5
# Short TTL for empty/404 label lookups (an alias openFDA doesn't index). Far
# shorter than CACHE_TTL because an absence can flip to a real label (new
# approval / new indexing); a found label is stable and keeps CACHE_TTL.
# Caching the absence kills the per-run re-fetch of obscure aliases that 404
# (the dominant openFDA cost) while bounding staleness of the flip-to-approved
# case to a week — an acceptable error of omission.
OPENFDA_EMPTY_LABEL_TTL: int = 7 * 86400  # 7 days

# TTL for per-PMID publication dates from esummary. A real sortpubdate is
# immutable; an empty result (abstract-less / not-yet-indexed PMID) is the
# absence-can-flip case, so a 30-day bound caps staleness while killing the
# per-run esummary re-fetch of those PMIDs (the residual holdout date-filter
# cost). One TTL for both keeps the cache simple.
PUBMED_PUBDATE_TTL: int = 30 * 86400  # 30 days

# How many top FAERS adverse events (by log_likelihood_ratio) to include as the authoritative OT
# signal in the summarize_safety prompt (production only).
SAFETY_TOP_ADVERSE_EVENTS: int = 5

# --- Adverse-event literature search (agents/literature/pubmed_ae.py) ------------------------
# Disease-independent, drug-agnostic adverse-event PubMed query. Uses the drug's MeSH
# "adverse effects" SUBHEADING as a MAJOR topic ([Majr]) — PubMed's own curated tag for "this
# paper is primarily about this drug's harms" — so the pool is precise (no 500-cap saturation) and
# catches specific-named signals (agranulocytosis, bladder cancer) without knowing the event name.
# Holdout-clean: no drug-specific / future knowledge in the query itself.
AE_MAJR_QUERY_TEMPLATE: str = '"{drug}/adverse effects"[Majr]'
# Fallback when MeSH indexing is sparse (recent / less-studied drugs) and [Majr] returns < 3 hits.
AE_FALLBACK_QUERY_TEMPLATE: str = (
    '"{drug}"[tiab] AND ("adverse effects"[sh] OR toxicity[tiab] OR "adverse event*"[tiab])'
)
AE_FALLBACK_MIN_HITS: int = 3
# Cap on PMIDs fetched for the AE query before citation reranking.
AE_SEARCH_MAX_RESULTS: int = 500
# How many top-cited AE abstracts to return (fed to summarize_safety).
AE_TOP_CITED: int = 20

# DISEASE-SCOPED AE query — for the disease-specific safety signal (is this drug unsafe FOR this
# candidate indication, vs the drug-level [Majr] query above). Drug leg (nm/mh/tiab covers
# newer/withdrawn/established/unindexed) AND an adverse-event vocabulary leg AND a disease leg
# (mh/tiab, relying on PubMed Automatic Term Mapping — no per-disease synonym list). Recovers
# indication-specific safety papers the drug-level pool misses (e.g. rofecoxib×colorectal → APPROVe).
AE_DISEASE_DRUG_LEG: str = '("{drug}"[nm] OR "{drug}"[mh] OR "{drug}"[tiab])'
AE_DISEASE_AE_LEG: str = (
    '("chemically induced"[Subheading] OR "adverse effects"[Subheading] '
    'OR "toxicity"[Subheading] OR "poisoning"[Subheading] '
    'OR "adverse event*"[tiab] OR "adverse reaction*"[tiab] OR "adverse effect*"[tiab] '
    'OR "side effect*"[tiab] OR toxicity[tiab] OR safety[tiab])'
)
AE_DISEASE_DISEASE_LEG: str = '("{disease}"[mh] OR "{disease}"[tiab])'

# Europe PMC — used to rank AE literature by citation count. PubMed's relevance sort is
# term-frequency-based and buries landmark safety papers whose abstract says "cardiovascular
# events" rather than "toxicity" (e.g. the APPROVe trial that got rofecoxib withdrawn ranks
# outside PubMed's top 300 despite 1,600+ citations). Europe PMC's citedByCount draws on a broader
# citation graph than NCBI esummary's pmcrefcount (which is blank for exactly those papers).
EUROPE_PMC_BASE_URL: str = "https://www.ebi.ac.uk/europepmc/webservices/rest"
EUROPE_PMC_SEARCH_URL: str = f"{EUROPE_PMC_BASE_URL}/search"
# Batch size for the EXT_ID:pmid OR-query citation lookup.
EUROPE_PMC_CITATION_BATCH: int = 40

# Europe PMC literature sourcing — drug-scoped candidate-indication retrieval. Separate from the
# citation-count use above: this pulls the full literature pool for a drug so indications that
# exist only as literature signal (case reports, off-label use, hypotheses) can be extracted.
# Drug name matched in title or abstract; HAS_ABSTRACT:Y because extraction reads the abstract and
# a record without one carries no signal. {drug} is the drug name, {year_clause} is either empty
# or a publication-year bound appended under a temporal holdout.
EUROPE_PMC_DRUG_QUERY: str = (
    '(TITLE:"{drug}" OR ABSTRACT:"{drug}") AND HAS_ABSTRACT:Y{year_clause}'
)
# Appended to EUROPE_PMC_DRUG_QUERY under a temporal holdout to exclude post-cutoff papers.
EUROPE_PMC_YEAR_CLAUSE: str = " AND (FIRST_PDATE:[1900-01-01 TO {date_before}])"
# resultType=core is required for the abstract and for journalInfo.journal.title; the lite
# result type returns neither.
EUROPE_PMC_RESULT_TYPE: str = "core"
# Max records per search page. 1000 is Europe PMC's documented ceiling for cursor pagination.
EUROPE_PMC_PAGE_SIZE: int = 1000
# Europe PMC paginates by opaque cursor rather than offset; "*" requests the first page and each
# response carries the next cursor.
EUROPE_PMC_CURSOR_PARAM: str = "cursorMark"
EUROPE_PMC_CURSOR_START: str = "*"
# Cache namespace for retrieval, keyed on the query (drug + any date bound).
EUROPE_PMC_SEARCH_NS: str = "europepmc_drug_search"
# Citation counts are keyed on the individual PMID, not on the batch: the batch composition varies
# per run, so a batch-keyed entry would miss whenever the ranked PMID set shifted by one.
EUROPE_PMC_CITATION_NS: str = "europepmc_citation_count"

# A confirmed-harm verdict is only trusted when its evidence quote appears verbatim in the source
# title or abstract, so the quote must be able to hold a whole sentence. Results sections state the
# harm in one long sentence that also carries comparator arms; a tighter cap forces the model to
# elide the middle, which breaks the verbatim match and silently downgrades the harm to
# "undetermined". Observed worst case ran to 73 words.
SAFETY_QUOTE_MAX_WORDS: int = 100

# Europe PMC Annotations API (SciLite) — pre-tagged entity annotations (disease, gene/protein,
# etc.) per article, text-mined by Europe PMC. Separate host from the search/webservices REST API.
EUROPE_PMC_ANNOTATIONS_URL: str = (
    "https://www.ebi.ac.uk/europepmc/annotations_api/annotationsByArticleIds"
)
# Max article IDs per annotationsByArticleIds request (EBI-documented limit).
EUROPE_PMC_ANNOTATIONS_BATCH: int = 8

# Drug-anchored search. TITLE_ABS restricts the drug term to title/abstract, where the drug is the
# subject of the paper rather than an incidental mention. The alternatives were compared on
# duloxetine: CHEM (MeSH substance) 2079 hits, TITLE_ABS 3654, CHEBITERM (text-mined, fulltext
# reach) 11496, bare free text 16661. The two fulltext-reaching fields surface papers where the
# drug appears only in a comparator table or reference list, so TITLE_ABS is the precision/recall
# balance for drug-anchored retrieval. SRC:MED restricts to PubMed-indexed records, so every hit
# carries a PMID.
EUROPE_PMC_DRUG_TITLE_ABS_QUERY: str = 'TITLE_ABS:"{drug}" AND SRC:MED'
# Max records per search request (Europe PMC caps pageSize at 1000).
EUROPE_PMC_SEARCH_PAGE_SIZE: int = 100
# Valid `sort` values. Omitting sort entirely gives Europe PMC's relevance order — note that the
# literal string "RELEVANCE" is NOT accepted by the API and errors, hence None rather than a value.
EUROPE_PMC_SORT_CITED: str = "CITED desc"
EUROPE_PMC_SORT_RECENT: str = "P_PDATE_D desc"

# Curated per-drug list of candidate disease phrasings to short-circuit as
# FDA-approved (return True without calling the LLM). Acts strictly as an
# LLM backstop: only add candidate phrasings the LLM-against-label flow
# misses (narrower subsets, lay synonyms, unusual phrasings, label coverage
# gaps, etc.) for a given drug. When a candidate disease string EXACTLY
# matches (case-sensitive, no normalization) any string in the drug's list,
# the approval check short-circuits to True without calling the LLM.
# Candidates not in the list fall through to the LLM-against-label flow.
CURATED_FDA_APPROVED_CANDIDATES: dict[str, list[str]] = {
    # Semaglutide — morbid obesity is a clinical subset of approved obesity;
    # CKD lives in the FLOW indication, which the LLM reads ambiguously.
    # MASH (Wegovy, approved 2025-08-15) is on the current manufacturer label
    # (DailyMed set id ee06186f-2aa3-4990-a760-757579d8f77b), but that
    # document's `openfda` block is empty, so the brand/generic name search
    # in data_sources/fda.py never returns it and falls back to a 2024
    # repackager copy with no MASH text. See for_me/todo.md.
    "semaglutide": [
        "morbid obesity",
        "chronic kidney disease",
        "metabolic dysfunction-associated steatohepatitis",
    ],
    # Atorvastatin — CHD/CAD appear on the label as risk-reduction qualifier
    # populations; the prompt's risk-reduction rule rejects them.
    "atorvastatin": ["coronary artery disorder"],
    # Fluoxetine — PMDD is on a Sarafem-era label that doesn't surface in
    # the top-N generic fluoxetine labels openFDA returns. Bipolar I
    # depression is on the Symbyax combination label.
    "fluoxetine": ["premenstrual dysphoric disorder", "bipolar disorder"],
    "sarafem": ["premenstrual dysphoric disorder"],
    # Amoxicillin — pneumonia indication doesn't surface in the top-N labels.
    "amoxicillin": ["pneumonia"],
    # Levothyroxine — goiter approval doesn't surface in top-N labels.
    "levothyroxine": ["goiter"],
    # Rivaroxaban — COMPASS CAD/PAD risk-reduction; the label phrases CAD/PAD
    # as "in patients with CAD/PAD", which the LLM reads as qualifier-only.
    "rivaroxaban": ["coronary artery disorder", "peripheral arterial disease"],
    # Doxycycline — Lyme disease is on Vibramycin/Acticlate labels but not
    # the top-N generic doxycycline labels openFDA returns.
    "doxycycline": ["lyme disease"],
    # Metronidazole — giardiasis and pseudomembranous colitis (C. diff) are
    # on the full Flagyl label but not the top-N generic labels openFDA
    # returns (only the Flagyl 375 capsules trichomoniasis label appears).
    "metronidazole": ["giardiasis", "clostridium difficile infection"],
    # Empagliflozin — Jardiance label approves bare "heart failure" (covers
    # both HFrEF and HFpEF after EMPEROR-Preserved). The LLM treats
    # narrower-EF candidates as unsupported sub-indications and rejects.
    "empagliflozin": [
        "heart failure with reduced ejection fraction",
        "heart failure with preserved ejection fraction",
    ],
    # Aspirin — cardio-prevention and Kawasaki indications live on specific
    # aspirin product labels (Bayer Cardio, Ecotrin); openFDA's top-N
    # returns generic OTC pain-relief labels that lack these.
    "aspirin": [
        "myocardial infarction",
        "stroke disorder",
        "rheumatoid arthritis",
        "osteoarthritis",
        "kawasaki disease",
    ],
    # Liraglutide — same morbid-obesity → obesity case as semaglutide.
    "liraglutide": ["morbid obesity"],
    # Acetaminophen — Tylenol Arthritis approves OA; openFDA top-N returns
    # generic pain/fever acetaminophen labels that don't mention OA.
    "acetaminophen": ["osteoarthritis"],
    # Ondansetron — Zofran's CINV/PONV/post-radiotherapy indications always
    # qualify nausea/vomiting; the LLM rejects the bare candidates as broad.
    "ondansetron": ["nausea", "vomiting"],
    # Ivermectin — Stromectol's scabies indication is on the topical/cream
    # formulations; generic ivermectin labels openFDA returns are
    # strongyloidiasis-only.
    "ivermectin": ["scabies"],
    # Risperidone — label approves "irritability associated with autistic
    # disorder"; bare "autistic disorder" reads as approved by clinical
    # convention. The LLM is overly strict on the population qualifier.
    "risperidone": ["autism"],
    # Baricitinib — JIA approval (Sept 2024) is a recent label expansion;
    # openFDA's top-N often returns older Olumiant labels that pre-date it.
    "baricitinib": ["juvenile idiopathic arthritis"],
    # Bupropion — smoking-cessation lives on Bupropion Hydrochloride SR
    # labels (the discontinued Zyban brand has been pulled from openFDA).
    # The SR labels share generic_name with XL/IR labels, so per-alias top-5
    # queries return MDD-only XL labels and miss SR. "depressive disorder" is the umbrella of approved MDD in practice;
    # Opus 5.5 reads it as a broader category (dysthymia) and keeps it.
    "bupropion": ["smoking cessation", "nicotine dependence", "depressive disorder"],
    # Mebendazole — pinworm (enterobiasis) is on Vermox/Emverm; openFDA's
    # top-N may return formulations that don't carry the indication text.
    "mebendazole": ["enterobiasis"],
    # Colchicine — pericarditis is standard-of-care globally (CORE/COPE/
    # ICAP/CORP trials) but no current US colchicine label carries the
    # indication; treated here as clinical-truth-over-openFDA-truth.
    "colchicine": ["pericarditis"],
    # Rituximab — WM and MCL fall under the broader CD20-positive B-cell NHL
    # umbrella in the Rituxan/Truxima/Riabni/Ruxience labels, but openFDA's
    # indications_and_usage snippets only enumerate FL and DLBCL by name and
    # never spell out "Waldenström" or "mantle cell". WM is also clinical
    # standard-of-care (NCCN) treated here as clinical-truth-over-openFDA-truth.
    "rituximab": ["waldenstrom macroglobulinemia", "mantle cell lymphoma"],
}


# Curated per-drug list of candidate disease phrasings to short-circuit as
# NOT FDA-approved (return False without calling the LLM). Mirrors
# CURATED_FDA_APPROVED_CANDIDATES but for the rejection direction. Use
# sparingly: only when the LLM over-matches because the label phrases an
# etiology, qualifier, or combination-product context as an indication that
# isn't actually a standalone approval. When a candidate string EXACTLY
# matches (case-sensitive, no normalization) any string in the drug's list,
# the approval check short-circuits to False without calling the LLM.
CURATED_FDA_REJECTED_CANDIDATES: dict[str, list[str]] = {
    # Acetaminophen labels list "the common cold" as a *cause* of "minor
    # aches and pains," not as a treatment indication. The LLM reads the
    # phrase as an approval.
    "acetaminophen": ["common cold"],
    # Semaglutide labels list "non-fatal stroke" as a component of the
    # MACE composite endpoint ("reduce the risk of major adverse cardiovascular
    # events (cardiovascular death, non-fatal myocardial infarction, or
    # non-fatal stroke)..."). The prompt's risk-reduction rule treats stroke
    # as a target, but clinically semaglutide is not a stroke drug — stroke
    # is just one component of the composite endpoint.
    "semaglutide": ["ischemic stroke"],
}


# Curated per-drug list of candidate phrasings to short-circuit as "contaminated"
# (a real repurposing target whose trial counts are polluted by the approved
# narrower subset — KEEP and rank, but suppress trial tables). Use for minority-
# biomarker approvals and verified query-specific collisions that are not clinical
# parent-child relationships. Exact, case-sensitive match skips the LLM.
CURATED_FDA_CONTAMINATED_CANDIDATES: dict[str, list[str]] = {
    # Lumakras has a CRC approval but only for KRAS G12C-mutated mCRC in
    # combination with panitumumab (~3-4% of mCRC patients). The bare candidate
    # "colorectal cancer" is a real, much-broader target whose registry counts
    # inherit the approved-subset trials → contaminated, not dropped.
    "sotorasib": ["colorectal cancer"],
}


# Curated per-drug list of candidate phrasings to short-circuit as "combination_only"
# (approved for this disease ONLY as a component of a combination product, never as
# monotherapy — demote, not a monotherapy repurposing opportunity). Needed because the
# bare single-drug FDA label often does NOT mention the combination product, so the
# label-grounded LLM check cannot detect the combo approval on its own. Exact,
# case-sensitive match skips the LLM.
CURATED_FDA_COMBINATION_ONLY_CANDIDATES: dict[str, list[str]] = {
    # Bupropion is approved for chronic weight management ONLY via the fixed-dose
    # combination naltrexone/bupropion (Contrave). The bare bupropion label does not
    # list obesity, so the standalone-label check returns "none". Curate it as
    # combination_only so it is correctly demoted, not surfaced as a monotherapy lead.
    "bupropion": ["obesity disorder"],
}

# -- Supervisor: mechanism-sourced candidate threshold -----------------------
# Minimum Open Targets overall_score for a mechanism-surfaced disease
# association to be promoted into the supervisor's investigation allowlist.
MECHANISM_ASSOCIATION_MIN_SCORE: float = 0.3

# -- API: frontend integration -----------------------------------------------
# Origins allowed by CORS — the Vite dev server (dev) and same-origin (prod).
CORS_ALLOW_ORIGINS: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
# Built React bundle served by FastAPI in prod (Vite `npm run build` output).
FRONTEND_DIST_DIR: Path = _PROJECT_ROOT / "frontend" / "dist"

# -- API: visitor-location logging -------------------------------------------
# Substrings (matched case-insensitively) that mark a User-Agent as a known
# crawler / link-preview fetcher rather than a human browser.
BOT_USER_AGENT_MARKERS: list[str] = [
    "bot",
    "crawler",
    "spider",
    "slurp",
    "facebookexternalhit",
    "twitterbot",
    "slackbot",
    "discordbot",
    "telegrambot",
    "whatsapp",
    "linkedinbot",
    "embedly",
    "pinterest",
    "redditbot",
    "applebot",
    "headlesschrome",
    "python-requests",
    "httpx",
    "curl",
    "wget",
    "go-http-client",
    "axios",
]
# ip-api.com response fields requested for visitor geolocation. `hosting` and `proxy`
# flag data-center / VPN IPs, which mark automated (non-human) traffic.
GEO_API_FIELDS: str = "status,city,regionName,country,proxy,hosting"
# Request headers logged on each page (document) load. Sec-Fetch-User is "?1" only for a user-initiated
# navigation (click / typed URL); link scanners and preview fetchers usually omit it.
PAGE_VIEW_HEADERS: list[str] = [
    "user-agent",
    "referer",
    "accept-language",
    "sec-fetch-user",
    "sec-fetch-mode",
    "sec-fetch-dest",
    "sec-fetch-site",
    "sec-ch-ua",
    "sec-ch-ua-platform",
    "sec-ch-ua-mobile",
    "sec-purpose",
    "purpose",
]
# Max length of any string field in a browser-sent visit report.
VISIT_REPORT_MAX_STR_LEN: int = 200

# Per-attempt backoff (seconds) for timeout / connection-error retries in BaseClient.
# Attempts beyond the list reuse the last (largest) value.
RETRY_BACKOFF_SCHEDULE: list[int] = [1, 2, 4]
# Characters of a non-XML error body kept in a DataSourceError message.
HTTP_ERROR_BODY_MAX_CHARS: int = 200
# ChEMBL (EBI) is slower and times out more often, so it backs off harder.
CHEMBL_RETRY_BACKOFF_SCHEDULE: list[int] = [2, 8, 16]

# Trial-status label shown for each development-stage tier (ClinicalTrialsOutput.status).
TRIAL_STATUS_LABELS: dict[str, str] = {
    "phase3_terminated_for_cause": "Stopped for safety/efficacy",
    "active_phase3": "Phase 3 active",
    "completed_phase3": "Phase 3 completed",
    "phase3_unknown_status": "Phase 3, status unknown",
    "completed_phase2": "Phase 2 completed",
    "early_phase": "Early-phase only",
    "exploratory_phase4_only": "Post-approval studies only",
    "withdrawn_only": "Withdrawn before enrolling",
    "untested": "No relevant trials",
}
# completed_phase3 backed only by a combined Phase 2/Phase 3 trial.
TRIAL_STATUS_PHASE23_COMPLETED: str = "Phase 2/3 completed"
# active_phase3 where every active Phase 3 is not yet recruiting.
TRIAL_STATUS_PHASE3_NOT_YET_RECRUITING: str = "Phase 3 not yet recruiting"
TRIAL_STATUS_SEARCH_FAILED: str = "Search failed"
TRIAL_STATUS_CLOSED_SUFFIX: str = " · closed"

# Literature-status labels (EvidenceSummary.status).
LITERATURE_STATUS_APPROVED: str = "Already-approved sub-indication"
LITERATURE_STATUS_CLASS_LEVEL: str = "Drug class only"
LITERATURE_STATUS_NONE: str = "None"
LITERATURE_STATUS_DIRECTION: dict[str, str] = {
    "supports": "supports",
    "mixed": "mixed",
    "contradicts": "against",
}
LITERATURE_STATUS_ANIMAL_SUFFIX: str = " · animal only"

# Short sponsor badge per ClinicalTrials.gov lead-sponsor class. NETWORK, UNKNOWN and a missing class get no badge.
# Mirrored in frontend/src/tabs/sponsor.ts.
SPONSOR_CLASS_BADGE: dict[str, str] = {
    "INDUSTRY": "Industry",
    "NIH": "Gov",
    "FED": "Gov",
    "OTHER_GOV": "Gov",
    "OTHER": "Academic",
}
