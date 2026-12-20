"""Application configuration.

Two env files are loaded in order:
  1. .env                — secrets, DB credentials, API keys, model names
  2. .env.constants      — tunable numeric limits (top-k, max results, etc.)

Later files override earlier ones; actual environment variables override both.

To swap the constants file at runtime:
    CONSTANTS_FILE=.env.constants.test pytest
    CONSTANTS_FILE=.env.constants.experiment scout find -d "metformin"
"""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

# Project root (config.py -> indication_scout -> src -> root).
# Env files are anchored here so they resolve regardless of the current working
# directory (e.g. when pytest is run from a subdirectory).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Database
    database_url: str
    db_password: str
    # Separate DB used by integration tests — same Postgres instance as
    # database_url but pointing to scout_test. Set in .env for local dev;
    # must be migrated separately before running integration tests.
    test_database_url: str | None = None

    @field_validator("database_url", "test_database_url")
    @classmethod
    def _pin_psycopg2_driver(cls, v: str | None) -> str | None:
        # A bare "postgresql://" scheme (e.g. Railway's managed Postgres URL) lets
        # SQLAlchemy pick the driver. SQLAlchemy 2.1 changed that default from
        # psycopg2 to psycopg (v3), which this project does not install (only
        # psycopg2-binary is a dependency), breaking every DB connection at
        # startup. Pin the driver explicitly so the resolved dialect always
        # matches the installed driver, regardless of SQLAlchemy's default.
        if v is not None and v.startswith("postgresql://"):
            return "postgresql+psycopg2://" + v[len("postgresql://") :]
        return v

    # API Keys
    openai_api_key: str = ""
    pubmed_api_key: str = ""
    anthropic_api_key: str = ""
    ncbi_api_key: str = ""
    openfda_api_key: str = ""

    # LLM Settings
    llm_model: str = "claude-sonnet-4-6"
    small_llm_model: str = "claude-sonnet-4-6"
    big_llm_model: str = "claude-opus-4-6"
    llm_model_opus_5_5: str = "claude-opus-5-5"
    # The approved-use trial check runs on this model, not small_llm_model: Sonnet 4.6 flipped its verdict on STEP-HFpEF
    # between runs; Opus 5.5 answered the same on every repeat over the cached cases (2026-12-03).
    approved_subtype_llm_model: str = "claude-opus-5-5"
    # The per-candidate FDA approval mapping runs on this model: Sonnet 4.6 labelled semaglutide's myocardial infarction
    # and stroke "none" against the MACE risk-reduction indication; Opus 5.5 applied the prompt's risk-reduction rule
    # (2026-12-06).
    approval_llm_model: str = "claude-opus-5-5"
    # The Clinical Trials section prose runs on this model: Sonnet 4.6 described semaglutide x heart failure's completed
    # Phase 2 NCT07610174 as a recruiting Phase 4 while listing it correctly two sentences earlier; Opus 5.5 described
    # every trial in the same prompt correctly (2026-12-07, one run).
    ct_summary_llm_model: str = "claude-opus-5-5"
    # The candidate card's interpretive fields (blocker, key risk, prose) run on this model: on semaglutide x heart failure
    # Sonnet 4.6 and Sonnet 5.5 both wrote a key risk resting on the SOUL subgroup alone despite a SELECT finding of
    # benefit across heart-failure subtypes; Opus 5.5 named the actual weakness (hard outcomes rest on pooled analyses)
    # (2026-12-07, one run each).
    interpretive_llm_model: str = "claude-opus-5-5"
    # The per-trial treats-disease check runs on this model: Sonnet 4.6 read endometrioid intraepithelial neoplasia as
    # endometrial cancer (semaglutide x atypical endometrial hyperplasia, NCT07107334) and, with a bare verdict, kept the
    # TAVR trial for heart failure; Sonnet 5.5 got both right (2026-12-07, one run each).
    trial_treats_llm_model: str = "claude-sonnet-5-5"
    # The literature summary and key findings (the one-sided writer and the conflicting-evidence direction judge) run on
    # this model: on metformin x gestational diabetes Sonnet 4.6 reported MiG's comparable neonatal outcomes for
    # metformin without the 46.3% who also needed insulin, even when told to keep co-treatment; Opus 5.5 kept it in the
    # summary and the finding (2026-12-07, one run each).
    evidence_text_llm_model: str = "claude-opus-5-5"
    # The conflicting-evidence direction judge (it writes the summary AND decides supports / contradicts / mixed) stays on
    # Sonnet 4.6: on Opus 5.5, bupropion x cocaine dependence flipped from "mixed" to "contradicts" on the same six papers
    # and the literature closure rule then closed it (2026-12-07). Revisit after checking directions across drugs.
    evidence_direction_llm_model: str = "claude-sonnet-4-6"
    embedding_model: str = "FremyCompany/BioLORD-2023"

    # App Settings
    debug: bool = False
    log_level: str = "INFO"

    # When true, an analyse request serves a fresh committed seed report (see
    # services/seed_reports.py) instead of running the agents. Set
    # SEED_REPORTS_ENABLED=false to force every request through the live pipeline.
    seed_reports_enabled: bool = True

    # Master switch for the demo version of the app. Off by default; set DEMO_MODE=true to enable.
    demo_mode: bool = False

    # Tracing (OpenTelemetry -> Langfuse). Opt-in; all optional so absence never
    # breaks startup. tracing_enabled is the master switch; the langfuse_* values
    # come from .env. See tracing.py.
    tracing_enabled: bool = False
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://us.cloud.langfuse.com"

    # -- Tunable limits (values come from .env.constants) ----------------------
    # No defaults here — if .env.constants is missing a field, startup fails
    # immediately so you know what to add.

    # LLM token limits
    llm_max_tokens: int
    small_llm_max_tokens: int

    # Base client
    default_timeout: float
    default_max_retries: int

    # Database connection pool. Must comfortably exceed the run's peak concurrent DB
    # sessions: 1 run-level session plus supervisor_investigation_concurrency literature
    # sessions. Too small and the fan-out times out waiting for a connection.
    db_pool_size: int
    db_max_overflow: int

    # Competitor candidates: the merged competitor-disease list is cut to this many, ranked by competitor count.
    competitor_candidate_cap: int

    # Literature / RAG
    # Literature screening switches. Deep screening off reads a fixed window of LITERATURE_SHALLOW_DEPTH papers instead
    # of the adaptive screen to LITERATURE_SCREEN_MAX_DEPTH; recent pass off appends no recent papers.
    literature_deep_screening: bool
    literature_recent_pass: bool
    pubmed_max_results: int
    pubmed_search_default_max_results: int
    pubmed_esummary_batch_size: int
    pubmed_efetch_batch_size: int
    rag_llm_concurrency: int
    rag_pubmed_concurrency: int
    rag_disease_concurrency: int
    # Bound on in-flight Europe PMC condition-extraction LLM calls. Pools run to a few thousand
    # papers, so this sets the wall-clock of the extraction stage.
    europe_pmc_extraction_concurrency: int

    # Clinical trials
    clinical_trials_landscape_max_trials: int

    # Supervisor
    supervisor_candidate_cap: int
    # How many top candidates investigate_top_candidates pulls literature + clinical-trial
    # evidence for (the deep-dive fan-out). Independent of supervisor_candidate_cap, which only
    # trims the final ranked list. Raise to investigate more diseases per run (more cost/time).
    supervisor_investigation_cap: int
    # Extra investigations, on top of supervisor_investigation_cap, given to the first mechanism-only candidates
    # that fall outside the cap. Mechanism-only entries sit after every competitor in the merged list.
    supervisor_mechanism_reserved_slots: int = Field(ge=0)
    # Maximum candidate investigations active at once. Coverage remains controlled by
    # supervisor_investigation_cap.
    supervisor_investigation_concurrency: int = Field(gt=0)
    # When true, the supervisor exposes investigate_top_candidates and the prompt
    # directs the LLM to call it once instead of investigating each candidate
    # serially. Trades the per-candidate ReAct loop for a single parallel fan-out.
    # Intended for smoke testing.
    supervisor_fanout: bool

    # API rate limits on live (non-seed-report) analyses: how many may run at once in this process, and how many the API
    # may start in any rolling 24 hours.
    live_runs_max_concurrent: int = Field(gt=0)
    live_runs_max_per_day: int = Field(gt=0)

    # Mechanism
    mechanism_signal_threshold: float
    mechanism_associations_cap: int
    # Top-scored OT associations pulled per target before filtering.
    mechanism_associations_per_target: int
    # Final count of POSITIVE repurposing candidate DISEASES the mechanism agent surfaces. Counts distinct
    # diseases, not (target, disease) rows — OT lists a disease once per target.
    mechanism_top_candidates: int

    # Disease helper
    disease_pubmed_min_results: int

    # Open Targets
    open_targets_page_size: int
    open_targets_competitor_prefetch_max: int
    open_targets_association_min_score: float

    class Config:
        env_file = (
            str(_PROJECT_ROOT / ".env"),
            str(_PROJECT_ROOT / os.environ.get("CONSTANTS_FILE", ".env.constants")),
        )
        env_file_encoding = "utf-8"
        frozen = True
        # Ignore env keys that aren't Settings fields (e.g. SCOUT_CACHE_DIR, which
        # constants.py reads directly via os.environ).
        extra = "ignore"


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
