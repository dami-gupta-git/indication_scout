# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.


Note: Do not examine or suggest minute items. But main functionality should work.

## Design
When asked to propose a design for a task, make sure that the design should be as simple as appropriate. For writing or editing any markdown document, follow `.claude/skills/writedocs/SKILL.md`.

## Communication
Be brief by default. Judge for yourself what level of detail the moment calls for — a quick fix gets a quick answer, a design question gets real discussion. Cut preamble, recaps, and narration of your own process regardless of length.

## Session Startup

At the start of every session, for context, first read these files
- README.md
- docs/OVERVIEW.md
- PROJECT_STATE.md
- for_me/findings.md
- session_2026-09-09_00-52.md
- session_archive/session_2026-06-10_19-05.md

## Findings Workflow

- When a non-obvious finding is confirmed (API behaviour, naming discrepancy, architectural decision, pattern, project rule), add it as the next numbered entry under the appropriate section with a date, in two places: a one- or two-sentence version in `for_me/findings.md`, and the full text under the same number and title in `for_me/findings_details.md`. Numbers run across the whole file and are never reused.
- The test is that it must be expensive to rediscover *and* invisible from the code. Gotchas, decisions whose reasoning leaves no trace (including decisions not to build something), and standing rules qualify. Anything the code or git history already tells you does not.
- Write only what is settled. A hypothesis that survived one test is not a finding — it needs verification across many cases, not one.
- `for_me/findings.md` and `for_me/findings_details.md` are the single source of truth for findings, decisions, and patterns — not `MEMORY.md`.

## Project State Workflow

- `PROJECT_STATE.md` is a chronological list of features. When a major new feature is implemented (a new agent, service, data source, gate, CI check, persistence or observability layer — not tweaks or bug fixes), append a bullet to the current dated entry, or start a new `## Update (YYYY-MM-DD)` entry if the last one is from an earlier day.
- One bullet per feature, in the order added, with key files (Partial / Not started marked, Complete implied). Each entry also has `### New Patterns / Decisions` and `### Known Issues / Caveats` sections; keep them short and point to `for_me/findings.md` / `for_me/todo.md` for detail.

## Session File Workflow

- Session files are named `session_{datetime}.md` (e.g. `session_2026-02-28_14-31.md`) and live in the project root, one per rotation rather than one per session.
- Entries are **appended** to the current session file, never rewritten. See `skills/session.md` for the format and rules.
- A context-threshold hook asks for an entry at 50 and 80 percent of the window. Write when asked, and at natural milestones without waiting.

## Weekly Goals

- The current week's goals live in `goals/GOALS_FOR_<ISO week>.md` (e.g. `goals/GOALS_FOR_2026-W38.md`).
- Before implementing any `PLAN_*.md`, read that file and check which goal the work serves.
- If it serves a goal, or isn't plan work (a bug fix, a one-off edit), state that in one line, naming the slug or saying "not
  plan work", and carry on. Make the statement even when the work is clearly in scope. A silent session is then recognisable as
  a missed check rather than a pass.
- If it serves NO current goal and IS work from a `PLAN_*.md`, stop and give a prominent, unmissable warning before proceeding —
  not a passing one-liner — naming the work and that it falls outside this week's goals, and ask the user to confirm if they
  really want to implement it. Do not phrase this as "want me to proceed anyway?"
- If the current week has no goals file, say so and ask whether to write one. Never infer the week's goals from an earlier week
  or from the work in progress.
- This is a warning, not a gate. Work that serves no current goal still proceeds once it has been clearly flagged.

## Build & Development Commands

```bash
# Install (editable)
pip install -e .            # runtime only
pip install -e ".[dev]"     # with dev tools (pytest, black, ruff, mypy)

# Run tests
pytest                              # all tests (unit + integration)
pytest tests/unit/                  # unit tests only
pytest tests/unit/test_pubmed.py    # single file
pytest tests/unit/test_pubmed.py::test_parse_article  # single test

# Lint & format
black src/ tests/
ruff check src/ tests/              # lint
ruff check --fix src/ tests/        # lint + autofix
mypy src/                           # type checking

# Run the API
uvicorn indication_scout.api.main:app --reload

# CLI
scout find -d "metformin"
```
## Testing
When writing or modifying any test files, first read skills/testing.md. Never run the full unit test suite, ask the user to do it. Targeted tests are fine.

## Code Review
Before reviewing code (including via `/code-review`), first read skills/code-review.md.

## Architecture

IndicationScout is an agentic drug repurposing system. A drug name goes in; coordinated AI agents query multiple biomedical data sources and produce a repurposing report.

### Layered structure (`src/indication_scout/`)

- **data_sources/** — Async API clients for external biomedical databases. Each extends `BaseClient` (async context manager with retry/backoff). Current clients: `OpenTargetsClient` (GraphQL), `ClinicalTrialsClient` (REST), `PubMedClient` (REST+XML), `EuropePMCClient` (REST; citation counts for safety ranking, plus drug-scoped literature search), `ChEMBLClient`, `FDAClient` (openFDA labels). Errors surface as `DataSourceError`.
- **models/** — Pydantic `BaseModel` contracts between data sources and agents. Organized per source: `model_open_targets.py` (TargetData, DrugData, RichDrugData and their nested models), `model_clinical_trials.py` (Trial, Intervention, MeshTerm, PrimaryOutcome, SearchTrialsResult, CompletedTrialsResult, TerminatedTrialsResult, IndicationLandscape, CompetitorEntry, RecentStart, ApprovalCheck), `model_pubmed_abstract.py` (PubmedAbstract), `model_europe_pmc.py` (EuropePMCArticle), `model_chembl.py` (MoleculeData, ATCDescription), `model_drug_profile.py` (DrugProfile), `model_evidence_summary.py` (EvidenceSummary). Agents never see raw API responses.
- **agents/** — AI agents that each own a slice of analysis. Agents: `supervisor`, `literature`, `clinical_trials`, `mechanism`. Each lives in its own subpackage (`<name>_agent.py`, `<name>_tools.py`, `<name>_output.py`). The `supervisor` coordinates the specialist sub-agents via LangGraph's prebuilt `create_react_agent`. `agents/base.py` defines a `BaseAgent` ABC that is currently unused by the active ReAct-style agents.
- **services/** — Business logic layer. Implemented: `llm.py` (Anthropic SDK), `embeddings.py` (BioLORD-2023), `disease_helper.py` (LLM disease normalization + MeSH descriptor resolver), `pubmed_query.py` (query building), `retrieval.py` (RAG pipeline), `drug_safety.py` (adverse-event search, drug-wide safety assessment, indication-specific harm), `approval_check.py` (openFDA label + LLM approval extraction). Candidate indications from Europe PMC abstracts live on the `europe-pmc-condition-candidates` branch, not in main.
- **api/** — FastAPI app (`api/main.py`). Routes in `api/routes/`, request/response schemas in `api/schemas/`.
- **config.py** — `pydantic_settings.BaseSettings` loaded from `.env`. Access via `get_settings()`.
- **constants.py** — All magic numbers, URLs, and lookup maps.

### Data flow

```
CLI/API → Supervisor → specialist agents → data source clients → external APIs
                                        ↕
                                  Pydantic models (models/)
```


### Key patterns

- **BaseClient** (`data_sources/base_client.py`): All clients use `async with Client() as c:` for session lifecycle. Provides `_rest_get()`, `_graphql()`, `_rest_get_xml()` with retry. Subclasses set `_source_name` property.
- **File-based caching** (`cache/` dir, config-driven TTL via `CACHE_TTL`, currently 60 days) is used by all data source clients via the shared `utils.cache` helper (`cache_get`/`cache_set`) to avoid redundant API calls: Open Targets (GraphQL), ClinicalTrials (`ct_search`/`ct_landscape`/`ct_completed`/`ct_terminated`), PubMed, ChEMBL, and FDA. Europe PMC caches its drug-scoped search per query and its condition extraction per article. Open Targets additionally keeps a bespoke per-target evidences cache.
- **ChEMBL ID is the sole drug identifier.** `DrugData` and `DrugProfile` carry only `chembl_id`. Get names via
  `get_all_drug_names(chembl_id)` in `data_sources/chembl.py`: element `[0]` is the preferred name, the rest are synonyms
  and trade names.
- **pytest-asyncio** is set to `asyncio_mode = "auto"` — async test functions run automatically without `@pytest.mark.asyncio`.

## Test Layout

Tests mirror the source tree: a test for `services/<module>.py` belongs in `<unit|integration>/services/`,
one for `data_sources/<module>.py` in `<unit|integration>/data_sources/`, and so on. Some older tests
still sit directly under `unit/` or `integration/`.

```
tests/
├── conftest.py              # shared fixtures (sample_drug, sample_indication)
├── unit/                    # no network, no external deps
│   ├── agents/
│   ├── data_sources/
│   ├── services/
│   └── test_<module>.py
├── integration/             # hits real external APIs
│   ├── conftest.py          # client fixtures (open_targets_client, pubmed_client, etc.)
│   ├── agents/
│   ├── data_sources/
│   ├── services/
│   └── test_<source>.py
└── regression/              # snapshot/cassette harness; `regression` + `live` markers, excluded by default
```

## Project Rules
- Always use the **logging** module; never use `print()` (including in tests).
- Use `logging.getLogger(__name__)` or follow the existing `indication_scout.<module>` naming convention.
- Do not remove existing code unless explicitly asked.
- When a change replaces code, delete the old version. Do not keep it alongside the new one as a wrapper, alias, or
  compatibility path for old callers; move every caller to the new code instead.
- Do not refactor or "clean up" code unless explicitly asked.
- Prioritize **correctness** and safety over speed or brevity of implementation.
- Prefer small, incremental changes over large rewrites, unless explicitly requested.
- Change existing logic when it is part of what I asked for; report what behaviour changed. Ask first if the change is outside the ask, or alters scientific/clinical output or a public interface.
- Once I say implement, finish without checking in. Resolve ambiguity yourself and report the assumption at the end.
- Only make the specific changes I request - no "while I'm here" improvements.
- If you see potential bugs or improvements, list them separately rather than fixing automatically.
- When asked to make changes, only make those changes, do not introduce new functionality without getting approval.
- Do not delete commented code.
- Never remove existing TODO comments during review, cleanup, or refactor.
- For a bug, the first reply states the underlying cause and why the current approach is wrong. Do not propose a fix
  until asked. A change that makes the failing case pass is not evidence that the cause is understood.
- A lint, type-check or SDK-compatibility fix must not change runtime behaviour. Never remove model parameters (e.g. `temperature=0`) as part of such a fix; if a parameter is no longer accepted, find the supported way to pass it and say so in the commit message.
- Wrap docstrings and comments at a maximum of 130 characters per line. Preserve exact wording when reflowing — only adjust line breaks, never change words.
- Keep a method's or function's top-level docstring short: one to three lines saying what it does and what it returns.
  Put no design history, rationale, or step-by-step walkthrough in it; a short inline comment at the line that needs it
  is the place for that.
- When developing UI, if there are any NCT or Pubmed ids being shown, they should be clickable - url should redirect.

## Planning & Implementation Rules

Before implementing any feature that depends on external data:

1. **Verify API endpoints exist** - Check the actual API documentation or make a test request
2. **Confirm field names** - Don't assume field names; inspect actual response shapes
3. **Document assumptions** - List any assumptions made and how they were validated

Before proposing any fix or feature that relies on a heuristic or data signal (a field, score,
label, or classifier input), first PROVE the signal holds across a broad sample of real data — not
just the one failing case. Query the actual data (test_reports, cache, live API) and check coverage
and correctness across many drugs/diseases/trials. A signal that resolves the failing example is not
validated; report where it breaks before recommending it.

When creating a plan:
- [ ] Identify all external dependencies (APIs, databases, services)
- [ ] Verify each dependency's schema/contract before writing code
- [ ] If you can't verify, explicitly flag it as an assumption that needs human confirmation
- [ ] Suggest changes that need to be made to the unit and integration tests

## Plan Tracking Workflow
- When asked to design, plan, spec, or scope a feature, first read `.claude/skills/plan/SKILL.md` and follow it.
- When asked to design or plan a feature, write the plan to `docs/plans/open/PLAN_<something>.md` as a checklist (`- [ ]` items) before touching any code. Never write a plan to the project root.
- Every phase of the plan states how it will be verified — the tests to write, CI changes needed, and what "working" looks like.
- While implementing, mark each step complete (`- [x]`) in the plan file as it is finished.
- When every item in a plan is ticked, move it to `docs/plans/done/`. A plan in `open/` with unticked items is the work still outstanding.

## Design & Implementation Guidelines
- Favor clear, explicit control flow over clever patterns.
- When refactoring, preserve existing behavior; avoid changing public interfaces unless requested.
- Before introducing new abstractions (classes, services, helpers), explain:
  - The current pain point or duplication it addresses.
  - How the change will be tested and validated.
- Prefer dependency injection and pure functions where feasible, to simplify testing and reasoning.
- Keep domain logic (clinical/genomic reasoning) separate from I/O, UI, and orchestration code.
- When modifying or adding configuration, avoid implicit defaults that might affect scientific outputs.
- Magic numbers and other constants should be in `constants.py`.
- Do not include any fallback values, default cases, or 'TODO' comments. If a required value is missing, ask me, I will decide on outcome.
- Use Python 3.10+ type hint syntax (`dict[str, Any]`, `int | None`). All function parameters and return types must be annotated.
- All external data contracts must use Pydantic `BaseModel`. Do not use raw dicts for structured data crossing module boundaries.
- All data source clients must extend `BaseClient` (async context manager, lazy session via `_get_session()`).
- Raise `DataSourceError` (not generic exceptions) from data source clients. Include source name and context in the error.
- When making changes to the cli, flag that corresponding changes need to be made in the React UI.
- The cache is disposable, do not write code to be backward compatible on the cache. Correct cache design is more important.

## Pydantic Defensive Defaults

**Every** Pydantic model that ingests external data (APIs, DBs, parsed JSON) must include this `model_validator`
— it does not inherit to nested models, so add it to every model in the hierarchy:
```
@model_validator(mode="before")
@classmethod
def coerce_nones(cls, values):
    for field_name, field_info in cls.model_fields.items():
        if values.get(field_name) is None and field_info.default is not None:
            values[field_name] = field_info.default
    return values
```

This keeps factory methods and downstream code clean — no `or []` / `or ""` guards needed.

**Factory classmethods** should still:
- Guard comprehensions with `if value` to exclude empty strings from output lists.
- Use `list(dict.fromkeys(...))` for order-preserving dedup.
- Build fields inline in the constructor.

### Example
```
# API returns: {"name": null, "synonyms": null, "year_approved": null}

class Drug(BaseModel):
    name: str = ""
    synonyms: list[str] = []
    year_approved: int | None = None  # genuinely optional — stays None

    @model_validator(mode="before")
    @classmethod
    def coerce_nones(cls, values):
        for field_name, field_info in cls.model_fields.items():
            if values.get(field_name) is None and field_info.default is not None:
                values[field_name] = field_info.default
        return values

drug = Drug(**{"name": None, "synonyms": None, "year_approved": None})
# drug.name == ""
# drug.synonyms == []
# drug.year_approved == None  (default is None, so left alone)
```

## Architecture Rules
- If a change touches more than one of these layers, clearly separate:
  - Prompt-level changes.
  - Service/orchestration changes.
  - Evidence or data-processing changes.

## CRITICAL RULES
- NEVER create fallback or default values for scientific or clinical data (e.g. IC50, prevalence, scores, probabilities, clinical labels).
- If required data is unavailable, return `None`/null/empty structures as appropriate; do not fabricate or guess values.
- This is a clinical genomics tool. Fake or inferred data not explicitly supported by upstream sources can harm patients.
- If any code is changed:
  - Remove associated dead code, unused variables, and unused constants that are now provably unreachable.
  - Do not remove code that might still be used indirectly without first verifying usage (e.g. via search, tests, or references).
  - Listen carefully to what the client says. If she asks for a list of things, make sure to implement them all

## Accuracy vs. Coverage
- **Error by omission is acceptable. Inaccurate output is not.** It is fine for the system to miss a
  legitimate candidate (e.g. mechanism-agent threshold filters out a real association, LLM doesn't
  propose a known opportunity). It is NOT fine for the system to surface an analysis that wasn't
  grounded in the upstream data sources.
- Do not loosen reject paths, allowlist guards, or candidate filters to "rescue" diseases that were
  excluded upstream. If something is missing, fix it at the source (mechanism scoring, candidate
  surfacing, data ingestion) — never by relaxing the integrity check.
- When the supervisor or any agent proposes a disease/drug/target that isn't in the upstream
  allowlist, the correct behavior is to REJECT and log. Don't add fallbacks that "try anyway."
- Prefer a smaller, correct report over a larger one that includes hallucinated or unverified
  entries.
- Try to not lie. In conversation, it is easy to manufacture an easy solution based on incomplete information.
It's ok to say - I don't know. Don't make up stuff.

## Report Conventions (not bugs)

- A PMID may appear in BOTH the supporting and contradicting lists for the same indication. One
  paper can report a supportive result on one endpoint and a contradicting one on another (e.g. a
  trial that improves depression scores but shows a switch-to-mania rate). This is intended — do not
  report it as a bug or "fix" it by forcing each PMID to one side.

### Caches
Caches can be deleted when needed. Complicated logic to circumvent this is not needed.