// Layout shell + run flow. Sidebar drives the analysis; the main panel shows
// progress / error / the result tabs rendered from the final payload.

import { useEffect, useState } from "react";
import { useAnalysis } from "./useAnalysis";
import { getAppConfig, getReportMarkdown, getExampleReportMarkdown, getExample } from "./api";
import type { AppConfig, SupervisorOutput } from "./types";
import { OverviewTab } from "./tabs/OverviewTab";
import { reportView } from "./visitReport";
import { MechanismTab } from "./tabs/MechanismTab";
import { ClinicalTrialsTab } from "./tabs/ClinicalTrialsTab";
import { LiteratureTab } from "./tabs/LiteratureTab";
import { LandingHero, EXAMPLES } from "./LandingHero";
import { LoadingState } from "./LoadingState";
import sampleOutput from "./fixtures/sample-output.json";

const TABS = ["Overview", "Mechanism", "Clinical Trials", "Literature"] as const;
type Tab = (typeof TABS)[number];

// Surfacing-scope disclaimer shown under the drug title (desktop + mobile).
const SCOPE_NOTE = (
  <>
    Candidates are new repurposing opportunities found through the drug's known molecular targets.
    <br />
    Approved uses and off-target indications are out of scope. Combination drugs are not well supported. This is a proof of concept; results are illustrative.
  </>
);

export function App() {
  const { state, run, stop, loadSample, reset } = useAnalysis();
  const [drug, setDrug] = useState("semaglutide");
  const [tab, setTab] = useState<Tab>("Overview");
  const [focusDisease, setFocusDisease] = useState<string | null>(null);
  // Null until /api/config answers; the drug picker renders only once the mode is known.
  const [config, setConfig] = useState<AppConfig | null>(null);

  useEffect(() => {
    getAppConfig()
      .then(setConfig)
      .catch(() => setConfig({ demo_mode: false, demo_drugs: [] }));
  }, []);

  const viewedDrug = result?.drug_name ?? null;
  useEffect(() => {
    if (viewedDrug) reportView(viewedDrug, tab, focusDisease);
  }, [viewedDrug, tab, focusDisease]);

  const busy = state.status === "pending" || state.status === "running";
  const result = state.data?.result ?? null;
  // The .md report is formatted backend-side. Real runs serve it from their job;
  // chip examples serve it from the example cache. Only the dev "sample" job has
  // no server-side source, so it alone can't download.
  const canDownload =
    state.status === "done" && state.jobId !== null && state.jobId !== "sample";

  const goHome = () => {
    reset();
    setDrug("semaglutide");
    setTab("Overview");
    setFocusDisease(null);
  };

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const name = drug.trim();
    if (name) run(name);
  };

  const pickExample = async (name: string) => {
    setDrug(name);
    // Serve the backend's cached example run; on a corrupt/error response,
    // fall back to a live run.
    try {
      const status = await getExample(name);
      if (status.result) {
        loadSample(status.result, `example:${name}`);
        return;
      }
    } catch {
      // fall through to a live run
    }
    run(name);
  };

  const downloadReport = async () => {
    if (!state.jobId) return;
    const md = state.jobId.startsWith("example:")
      ? await getExampleReportMarkdown(state.jobId.slice("example:".length))
      : await getReportMarkdown(state.jobId);
    const drugName = state.data?.drug_name ?? "report";
    const url = URL.createObjectURL(new Blob([md], { type: "text/markdown" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `indication_scout_${drugName.replace(/\s+/g, "_")}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="layout">
      <aside className="sidebar">
        <button type="button" className="home-btn" onClick={goHome} title="Home" aria-label="Home">
          <svg viewBox="0 0 24 24" width="20" height="20" aria-hidden="true">
            <path
              fill="currentColor"
              d="M12 3 2 12h3v8h6v-6h2v6h6v-8h3z"
            />
          </svg>
          <span>Home</span>
        </button>
        <h1>IndicationScout</h1>
        <p className="disclaimer disclaimer-mobile">
          Not for clinical use; for research purposes only
        </p>
        <div className="poc-banner poc-banner-side">Proof of Concept</div>
        {config?.demo_mode && <div className="poc-banner poc-banner-side demo-banner">Demo</div>}
        {config === null ? null : config.demo_mode ? (
          <form
            className="demo-picker"
            onSubmit={(e) => {
              e.preventDefault();
              pickExample(drug);
            }}
          >
            <label htmlFor="demo-drug">Pick a drug</label>
            <select
              id="demo-drug"
              className="demo-drug-select"
              value={drug}
              onChange={(e) => setDrug(e.target.value)}
              disabled={busy}
            >
              {config.demo_drugs.map((name) => (
                <option key={name} value={name}>
                  {name.charAt(0).toUpperCase() + name.slice(1)}
                </option>
              ))}
            </select>
            <button type="submit" disabled={busy}>
              {busy ? "Analyzing…" : "Analyze"}
            </button>
            <p className="demo-picker-note">This demo is limited to these drugs.</p>
          </form>
        ) : (
        <>
        <form onSubmit={submit}>
          <label htmlFor="drug">Pick a drug</label>
          <input
            id="drug"
            value={drug}
            onChange={(e) => setDrug(e.target.value)}
            placeholder="e.g. metformin"
            disabled={busy}
          />
          <button type="submit" disabled={busy || !drug.trim()}>
            {busy ? "Analyzing…" : "Analyze"}
          </button>
          {busy && (
            <button type="button" className="stop" onClick={stop}>
              Stop
            </button>
          )}
        </form>

        <div className="sidebar-examples">
          <span className="sidebar-examples-label">Or load an example</span>
          <div className="sidebar-examples-chips">
            {EXAMPLES.map((name) => (
              <button
                key={name}
                type="button"
                className="sidebar-example"
                onClick={() => pickExample(name)}
                disabled={busy}
              >
                {name}
              </button>
            ))}
          </div>
        </div>
        </>
        )}

        {import.meta.env.DEV && (
          <button
            type="button"
            className="dev-sample"
            onClick={() => loadSample(sampleOutput as unknown as SupervisorOutput)}
            disabled={busy}
          >
            Load sample data (dev)
          </button>
        )}

        {result && (
          <>
            <h1 className="drug-title drug-title-mobile">
              {(state.data?.drug_name ?? "").toUpperCase()}
            </h1>
            <p className="caption drug-title-mobile" style={{ fontStyle: "italic", fontWeight: "bold" }}>
              {SCOPE_NOTE}
            </p>
          </>
        )}

        {result && (
          <fieldset className="focus">
            <legend>Focus disease</legend>
            <label>
              <input
                type="radio"
                name="focus"
                checked={focusDisease === null}
                onChange={() => setFocusDisease(null)}
              />
              All
            </label>
            {result.disease_findings.map((f) => (
              <label key={f.disease}>
                <input
                  type="radio"
                  name="focus"
                  checked={focusDisease === f.disease}
                  onChange={() => setFocusDisease(f.disease)}
                />
                {f.disease}
              </label>
            ))}
          </fieldset>
        )}

        {canDownload && (
          <button type="button" className="download" onClick={downloadReport}>
            Download report (.md)
          </button>
        )}

        <p className="disclaimer">
          Not for clinical use; for research purposes only
        </p>

        <footer className="credit">
          Built by{" "}
          <a
            href="https://www.linkedin.com/in/dami-gupta/"
            target="_blank"
            rel="noopener noreferrer"
          >
            Dami Gupta
          </a>
        </footer>
      </aside>

      <main className="main">
        <div className="poc-banner poc-banner-main">Proof of Concept</div>
        {config?.demo_mode && <div className="poc-banner poc-banner-main demo-banner">Demo</div>}
        {state.status === "idle" && <LandingHero demoMode={config?.demo_mode ?? false} />}
        {busy && <LoadingState drug={drug} progress={state.data?.progress ?? []} />}
        <StatusBanner status={state.status} error={state.error} />
        {result && (
          <>
            <h1 className="drug-title">
              {(state.data?.drug_name ?? "").toUpperCase()}
            </h1>
            <p className="caption scope-note-main" style={{ fontStyle: "italic", fontWeight: "bold" }}>
              {SCOPE_NOTE}
            </p>
            <KpiBand result={result} />
            <nav className="tabs" role="tablist" aria-label="Analysis sections">
              {TABS.map((t) => (
                <button
                  key={t}
                  id={`tab-${t}`}
                  role="tab"
                  aria-selected={tab === t}
                  aria-controls="tabpanel"
                  tabIndex={tab === t ? 0 : -1}
                  className={tab === t ? "active" : ""}
                  onClick={() => setTab(t)}
                  onKeyDown={(e) => {
                    // Arrow keys move between tabs (WAI-ARIA tabs pattern).
                    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
                    e.preventDefault();
                    const i = TABS.indexOf(tab);
                    const next =
                      e.key === "ArrowRight"
                        ? TABS[(i + 1) % TABS.length]
                        : TABS[(i - 1 + TABS.length) % TABS.length];
                    setTab(next);
                    document.getElementById(`tab-${next}`)?.focus();
                  }}
                >
                  {t}
                </button>
              ))}
            </nav>
            <section
              id="tabpanel"
              role="tabpanel"
              aria-labelledby={`tab-${tab}`}
              className="tabpanel"
            >
              <TabContent
                tab={tab}
                result={result}
                focusDisease={focusDisease}
                onFocus={setFocusDisease}
              />
            </section>
          </>
        )}
      </main>
    </div>
  );
}

function StatusBanner({ status, error }: { status: string; error: string | null }) {
  if (status === "idle") return null; // landing hero covers the idle state
  if (status === "pending" || status === "running") return null; // LoadingState covers it
  if (status === "error")
    return (
      <>
        <p className="banner error" role="alert">
          Analysis failed: {error ?? "unknown error"}
        </p>
        <p className="caption scope-note-error" style={{ fontStyle: "italic", fontWeight: "bold" }}>
          {SCOPE_NOTE}
        </p>
      </>
    );
  if (status === "cancelled")
    return <p className="banner cancelled">Analysis cancelled.</p>;
  return null;
}

function KpiBand({ result }: { result: SupervisorOutput }) {
  // Mirrors app.py's top-band metrics.
  const totalTrials = result.disease_findings.reduce(
    (sum, f) => sum + (f.clinical_trials?.search_coverage?.relevant_records ?? 0),
    0,
  );
  const totalStudies = result.disease_findings.reduce(
    (sum, f) => sum + (f.literature?.evidence_summary?.study_count ?? 0),
    0,
  );
  return (
    <div className="kpis">
      <Kpi label="Candidate diseases" value={String(result.candidate_diseases.length)} />
      <Kpi label="Investigated" value={String(result.disease_findings.length)} />
      <Kpi label="Confirmed relevant trials" value={String(totalTrials)} />
      <Kpi label="Total studies" value={String(totalStudies)} />
    </div>
  );
}

function Kpi({ label, value }: { label: string; value: string }) {
  return (
    <div className="kpi">
      <span className="kpi-value">{value}</span>
      <span className="kpi-label">{label}</span>
    </div>
  );
}

function TabContent({
  tab,
  result,
  focusDisease,
  onFocus,
}: {
  tab: Tab;
  result: SupervisorOutput;
  focusDisease: string | null;
  onFocus: (disease: string) => void;
}) {
  switch (tab) {
    case "Overview":
      return <OverviewTab result={result} focusDisease={focusDisease} onFocus={onFocus} />;
    case "Mechanism":
      return <MechanismTab result={result} focusDisease={focusDisease} onFocus={onFocus} />;
    case "Clinical Trials":
      return <ClinicalTrialsTab result={result} focusDisease={focusDisease} />;
    case "Literature":
      return <LiteratureTab result={result} focusDisease={focusDisease} />;
  }
}
