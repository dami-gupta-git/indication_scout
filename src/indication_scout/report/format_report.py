"""Format a SupervisorOutput as a Markdown report."""

import re
from datetime import datetime
from typing import get_args

from indication_scout.agents.clinical_trials.clinical_trials_output import (
    ClinicalTrialsOutput,
    TrialRelevanceCoverage,
)
from indication_scout.agents.clinical_trials.clinical_trials_tools import (
    _classify_stop_reason,
)
from indication_scout.agents.literature.literature_output import LiteratureOutput
from indication_scout.agents.supervisor.supervisor_output import (
    CandidateFindings,
    SupervisorOutput,
)
from indication_scout.constants import SPONSOR_CLASS_BADGE
from indication_scout.models.model_clinical_trials import Trial, TrialExclusionReason
from indication_scout.services.dev_stage import dev_stage_phrase

# Max example trials enumerated per scope (completed / terminated). When the relevant
# (non-contaminated) list exceeds this, the body shows the first N and discloses the
# truncation so the rendered count can't read as the full list.
_TRIAL_RENDER_CAP = 10
_NEGATIVE_RESULT_LABEL = "negative result reported for this drug"


def _sponsor_badge(trial: Trial) -> str:
    """Short sponsor label (Industry / Academic / Gov) from the lead-sponsor class; empty when it has none."""
    return SPONSOR_CLASS_BADGE.get(trial.sponsor_class, "")


def _development_context(ct: ClinicalTrialsOutput) -> str:
    """Industry-sponsorship line over the relevant trials; empty when no relevant trial carries a sponsor class."""
    relevant = set(ct.relevant_nct_ids)
    by_id: dict[str, Trial] = {}
    for result in (ct.search, ct.completed, ct.terminated):
        for t in result.trials if result else []:
            if t.nct_id in relevant:
                by_id.setdefault(t.nct_id, t)
    trials = list(by_id.values())
    if not any(t.sponsor_class for t in trials):
        return ""
    industry = sum(t.sponsor_class == "INDUSTRY" for t in trials)
    if industry == 0:
        return "No industry-sponsored trials identified"
    return f"Industry-sponsored ({industry} {'trial' if industry == 1 else 'trials'})"


def _trial_coverage_text(coverage: TrialRelevanceCoverage | None) -> str:
    """Render relevant evidence separately from raw registry query coverage."""
    if coverage is None:
        return "Relevance coverage unavailable"
    if coverage.coverage_complete:
        return (
            f"{coverage.relevant_records} relevant trial(s); "
            f"{coverage.contaminated_records} excluded"
        )
    return (
        f"at least {coverage.relevant_records} relevant among "
        f"{coverage.classified_records} reviewed; "
        f"{coverage.registry_query_matches} registry query matches, "
        f"{coverage.unreviewed_records} not reviewed"
    )


def _title_case_disease(name: str) -> str:
    """Capitalize the first letter of each whitespace-separated word, leaving the
    rest of each word untouched so acronyms (e.g. NSCLC) and possessives (e.g.
    Alzheimer's) are preserved."""
    return " ".join(w[:1].upper() + w[1:] if w else w for w in name.split(" "))


# Match "PMID: 12345678" / "PMID 12345678" / "PMIDs 123, 456" mentions in LLM prose and turn each
# id into a clickable PubMed link, preserving surrounding punctuation.
_PMID_INLINE = re.compile(r"\b(PMIDs?)[:\s]*((?:\d+)(?:\s*,\s*\d+)*)", re.IGNORECASE)


def _linkify_pmids(text: str) -> str:
    """Replace inline 'PMID: 12345' mentions in prose with clickable PubMed links."""

    def _repl(m: re.Match) -> str:
        label = m.group(1)
        ids = [i.strip() for i in m.group(2).split(",") if i.strip()]
        links = ", ".join(f"[{i}](https://pubmed.ncbi.nlm.nih.gov/{i}/)" for i in ids)
        return f"{label}: {links}"

    return _PMID_INLINE.sub(_repl, text)


def _fmt_literature(lit: LiteratureOutput) -> str:
    lines: list[str] = []

    if lit.evidence_summary:
        es = lit.evidence_summary
        lines.append(f"**Literature status:** {es.status}")
        lines.append(f"**Relevant studies:** {es.study_count}")
        if es.summary:
            lines.append(f"\n{es.summary}")
        if es.key_findings:
            lines.append("\n**Key findings:**")
            for finding in es.key_findings:
                lines.append(f"- {finding}")
        # A mixed paper is in both stored lists (supporting = supporting+mixed, contradicting = contradicting+mixed). Show it
        # once under its own heading so a supportive-on-balance paper does not read as contradicting.
        contradicting = set(es.contradicting_pmids)
        mixed = [p for p in es.supporting_pmids if p in contradicting]
        for label, pmids in (
            ("Supporting", [p for p in es.supporting_pmids if p not in contradicting]),
            ("Contradicting", [p for p in es.contradicting_pmids if p not in mixed]),
            ("Mixed (supporting on some outcomes, contradicting on others)", mixed),
        ):
            if pmids:
                pmid_links = ", ".join(
                    f"[{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
                    for pmid in pmids
                )
                lines.append(f"\n**{label} PMIDs:** {pmid_links}")
        if es.paper_check_failures:
            lines.append("\n**Papers excluded because a check failed:**")
            for pmid, check in sorted(es.paper_check_failures.items()):
                lines.append(
                    f"- [{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/) — {check}"
                )
        # Context (non-efficacy) PMIDs: relevant PK/safety/mechanism studies that are cited as
        # context but carry no efficacy direction — shown so a reader does not see them as dropped.
        if es.neutral_pmids:
            pmid_links = ", ".join(
                f"[{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
                for pmid in es.neutral_pmids
            )
            lines.append(f"\n**Context (non-efficacy) PMIDs:** {pmid_links}")
        # Same-trial secondary reports and passers left out by the synthesis cap: evidence that exists but was not read.
        if es.secondary_report_pmids:
            groups = "; ".join(
                f"[{lead}](https://pubmed.ncbi.nlm.nih.gov/{lead}/) ← "
                + ", ".join(
                    f"[{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
                    for pmid in secondaries
                )
                for lead, secondaries in es.secondary_report_pmids.items()
            )
            lines.append(
                f"\n**Secondary reports of the same trial (not read):** {groups}"
            )
        if es.screened_not_selected_pmids:
            pmid_links = ", ".join(
                f"[{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
                for pmid in es.screened_not_selected_pmids
            )
            lines.append(
                f"\n**Passed screening, not read (synthesis cap):** {pmid_links}"
            )
        # DISEASE-SPECIFIC safety only (the drug-wide blurb is rendered ONCE at the top of the
        # report — see format_report). This flags a harm reported for THIS drug IN THIS
        # indication's context (validated concrete question). Absent when the indication's safety
        # literature is efficacy-only or empty — NOT "confirmed safe".
        if es.indication_harm and es.indication_harm_findings:
            # One bullet per paper, each with its own PMID link.
            lines.append("\n⚠️ **Indication-specific safety:**\n")
            for harm in es.indication_harm_findings:
                lines.append(
                    f'- **{harm.adverse_outcome}** — "{harm.evidence_quote}" '
                    f"([{harm.pmid}](https://pubmed.ncbi.nlm.nih.gov/{harm.pmid}/))"
                )
        elif es.indication_harm and es.indication_harm_summary:
            lines.append(
                f"\n⚠️ **Indication-specific safety:** "
                f"{_linkify_pmids(es.indication_harm_summary)}"
            )
            if es.indication_harm_pmids:
                pmid_links = ", ".join(
                    f"[{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
                    for pmid in es.indication_harm_pmids
                )
                lines.append(f"\n**Indication-specific safety PMIDs:** {pmid_links}")
    else:
        lines.append("_No evidence summary available._")

    return "\n".join(lines)


def _pmid_links(pmids: list[str]) -> str:
    return ", ".join(f"[{p}](https://pubmed.ncbi.nlm.nih.gov/{p}/)" for p in pmids)


def _trial_paper_lines(links: dict[str, list[str]]) -> list[str]:
    """One bullet per trial: its linked NCT number and the linked PMIDs matched to it."""
    return [
        f"- [{nct}](https://clinicaltrials.gov/study/{nct}) — PMID {_pmid_links(pmids)}"
        for nct, pmids in sorted(links.items())
    ]


def _fmt_clinical_trials(
    ct: ClinicalTrialsOutput,
    indication: str = "",
    approval_relationship: str = "none",
) -> str:
    lines: list[str] = []
    query_unresolved = (
        ct.search is not None and ct.search.resolution_status == "unresolved"
    )
    if ct.status:
        lines.append(f"**Trial status:** {ct.status}")

    # Authoritative development-stage line — the SINGLE source of the phase-tier judgment
    # (from judge_dev_stage). The CT sub-agent prose describes trials but must NOT judge the
    # tier (see clinical_trials.txt), so the tier is stated here once and cannot contradict it.
    stage_line = dev_stage_phrase(ct.signals) if ct.signals else None
    if stage_line:
        lines.append(f"**Development stage:** {stage_line}")

    if ct.summary:
        lines.append(_linkify_pmids(ct.summary))

    # One list for every labelled trial: the rows below show only completed and terminated trials, up to a cap.
    if ct.literature_links is not None and ct.literature_links.negative_results:
        lines.append(f"\n**{_NEGATIVE_RESULT_LABEL.capitalize()}:**")
        lines.extend(_trial_paper_lines(ct.literature_links.negative_results))

    # Excluded trials grouped by the check that excluded them, in TrialExclusionReason order. A payload saved before the
    # reasons were recorded has none; its excluded trials are listed as such, not given a reason.
    by_reason: dict[str, list[str]] = {}
    for nct in ct.contaminated_nct_ids:
        reason = ct.exclusion_reasons.get(nct, "reason not recorded")
        by_reason.setdefault(reason, []).append(nct)
    for reason in [*get_args(TrialExclusionReason), "reason not recorded"]:
        if reason in by_reason:
            lines.append(f"\n_Excluded — {reason}: {', '.join(by_reason[reason])}._")

    trial_check_failures = {
        **dict.fromkeys(ct.disease_check_failed_nct_ids, "disease treatment"),
        **ct.trial_check_failures,
    }
    if trial_check_failures:
        lines.append("\n**Trials excluded because a check failed:**")
        for nct, check in sorted(trial_check_failures.items()):
            lines.append(f"- [{nct}](https://clinicaltrials.gov/study/{nct}) — {check}")

    if ct.combination_nct_ids:
        lines.append(
            f"\n_{len(ct.combination_nct_ids)} trial(s) give the drug only together with another drug, with no "
            f"arm isolating it; not counted as evidence for the drug alone: "
            f"{', '.join(ct.combination_nct_ids)}._"
        )

    if ct.approval:
        a = ct.approval
        if a.inconclusive:
            lines.append(
                "**FDA approval:** Could not be checked (label text unavailable or unreadable)"
            )
        elif a.label_found:
            if a.is_approved:
                target = a.matched_indication or "this indication"
                lines.append(f"**FDA approval:** Approved ({target})")
            elif approval_relationship == "combination_only":
                lines.append(
                    "**FDA approval:** Approved for this indication only as part of a combination "
                    "product, not as this drug alone"
                )
            elif approval_relationship == "contaminated":
                # The verbatim candidate term isn't itself on the label, but the candidate
                # OVERLAPS the drug's approved indications. An approved sub-indication may sit
                # inside this broader candidate (e.g. NAFLD contains approved MASH), or an exact
                # curated entry may record a verified query collision. A bare "Not found"
                # reads as a self-contradiction against the literature block's "already-
                # approved" verdict, so we surface the overlap without asserting a specific
                # parent/child relationship (the label alone does not tell us which it is).
                lines.append(
                    "**FDA approval:** This exact term is not itself on the FDA label, but "
                    "the candidate overlaps the drug's approved indications"
                )
            else:
                # Name the queried indication so this line can't read as denying an approval the
                # exclusion note mentions for a DIFFERENT indication (e.g. sildenafil approved for
                # PAH, but not for the queried systemic hypertension).
                for_ind = (
                    f"for {_title_case_disease(indication)}"
                    if indication
                    else "for this indication"
                )
                lines.append(f"**FDA approval:** Not found on FDA label {for_ind}")
        else:
            names = ", ".join(a.drug_names_checked) if a.drug_names_checked else "drug"
            lines.append(
                f"**FDA approval:** No FDA label found for {names} — status undetermined"
            )

    if ct.search:
        s = ct.search
        if query_unresolved:
            lines.append(
                "\n**Trial activity:** Not searched — the disease name could not be "
                "resolved to a MeSH descriptor. Trial status is unknown."
            )
        else:
            # The per-query lines below overlap (a completed trial can match both the all-status and the completed
            # query); the exclusion lists above are combined across queries. State the combined counts once so the two
            # reconcile.
            combined = (
                f"\n**All registry queries combined:** {len(ct.relevant_nct_ids)} relevant, "
                f"{len(ct.contaminated_nct_ids) + len(ct.combination_nct_ids)} excluded"
            )
            # The per-query tallies count combination-only trials as excluded, so the combined line does too.
            if ct.combination_nct_ids:
                combined += f" ({len(ct.combination_nct_ids)} combination-only)"
            lines.append(
                combined
                + ". The lines below count each registry query separately, and a trial can match more than one."
            )
            lines.append(
                f"\n**All-status query:** {_trial_coverage_text(ct.search_coverage)}"
            )
            if ct.search_coverage is None:
                lines.append(f"- **Registry query matches:** {s.total_count}")
            elif ct.search_coverage.coverage_complete:
                lines.append(
                    f"- **Registry query matches:** {ct.search_coverage.registry_query_matches}"
                )
            if s.resolution_route == "ot_synonym" and not ct.relevant_nct_ids:
                # The term came from an Open Targets synonym and can be broader than the indication, so an empty result
                # is not evidence that the exact indication has no trials.
                lines.append(
                    f"- _No trials found under the broader term {s.resolution_term}; the exact indication was not "
                    "searchable._"
                )
            elif (
                ct.search_coverage
                and ct.search_coverage.coverage_complete
                and s.total_count == 0
            ):
                lines.append(
                    "- _Whitespace: no trials found for this drug × indication pair._"
                )

    # Rendered examples include only trials the relevance gate accepted for this candidate.
    relevant = set(ct.relevant_nct_ids)

    if ct.completed and not query_unresolved:
        c = ct.completed
        shown = [t for t in c.trials if t.nct_id in relevant]
        lines.append(
            f"\n**Completed-trial query:** {_trial_coverage_text(ct.completed_coverage)}"
        )
        for trial in shown[:_TRIAL_RENDER_CAP]:
            details = ", ".join(
                d
                for d in (
                    trial.phase or "Unknown phase",
                    trial.overall_status,
                    _sponsor_badge(trial),
                )
                if d
            )
            lines.append(
                f"- [{trial.nct_id}](https://clinicaltrials.gov/study/{trial.nct_id}) — {trial.title} ({details})"
            )
        if len(shown) > _TRIAL_RENDER_CAP:
            lines.append(
                f"- _…and {len(shown) - _TRIAL_RENDER_CAP} more relevant completed "
                f"trial(s) not listed (showing first {_TRIAL_RENDER_CAP} of "
                f"{len(shown)})._"
            )

    # NOTE: a separate "Active / ongoing trials" registry list was removed. It rendered active
    # trials from a status-only filter (_is_active over the search slice), which diverged from
    # the card's authoritative `active_programs` (the LLM judgment, which includes unknown-status
    # pivotal trials and is relevance/pivotal-curated) — e.g. a card could cite an unknown-status
    # Phase 3 the status-filtered list dropped. Two independent definitions of "active" produced
    # card-vs-section mismatches. Active trials are already surfaced authoritatively via the
    # card's active_programs and the CT prose; the redundant second list is gone.

    if ct.terminated and not query_unresolved:
        term = ct.terminated
        if term.total_count:
            shown = [t for t in term.trials if t.nct_id in relevant]
            lines.append(
                f"\n**Terminated-trial query:** {_trial_coverage_text(ct.terminated_coverage)}"
            )
            for t in shown[:_TRIAL_RENDER_CAP]:
                reason = f" — *{t.why_stopped}*" if t.why_stopped else ""
                title = f" {t.title}" if t.title else ""
                details = ", ".join(
                    d for d in (t.phase or "Unknown phase", _sponsor_badge(t)) if d
                )
                classified = _classify_stop_reason(t.why_stopped)
                category = f" [{classified}]" if classified != t.why_stopped else ""
                lines.append(
                    f"- [{t.nct_id}](https://clinicaltrials.gov/study/{t.nct_id}){title} ({details}){category}{reason}"
                )
            if len(shown) > _TRIAL_RENDER_CAP:
                lines.append(
                    f"- _…and {len(shown) - _TRIAL_RENDER_CAP} more relevant terminated "
                    f"trial(s) not listed (showing first {_TRIAL_RENDER_CAP} of "
                    f"{len(shown)})._"
                )

    if ct.literature_links is not None and (
        ct.literature_links.excluded_with_paper or ct.literature_links.not_returned
    ):
        lines.append("\n**Where the literature and the trial records disagree:**")
        if ct.literature_links.excluded_with_paper:
            lines.append(
                "_A paper was counted as evidence but its trial was excluded:_"
            )
            lines.extend(_trial_paper_lines(ct.literature_links.excluded_with_paper))
        if ct.literature_links.not_returned:
            lines.append("_A paper names a trial the registry search did not return:_")
            lines.extend(_trial_paper_lines(ct.literature_links.not_returned))

    if not lines:
        lines.append("_No clinical trials data available._")

    return "\n".join(lines)


def _title_case_known_diseases(text: str, disease_names: list[str]) -> str:
    """Replace every case-insensitive occurrence of each known disease name in ``text``
    with its title-cased form. Longest names first so multi-word names aren't shadowed
    by their substrings (e.g. "non-small cell lung cancer" before "lung cancer")."""
    if not text or not disease_names:
        return text
    seen: set[str] = set()
    unique_names: list[str] = []
    for name in disease_names:
        if not name:
            continue
        key = name.lower().strip()
        if not key or key in seen:
            continue
        seen.add(key)
        unique_names.append(name)
    unique_names.sort(key=len, reverse=True)
    for name in unique_names:
        pattern = re.compile(re.escape(name), re.IGNORECASE)
        text = pattern.sub(_title_case_disease(name), text)
    return text


_BLURB_TABLE_FIELDS: list[tuple[str, str]] = [
    ("stage", "Stage"),
    ("literature", "Literature"),
    ("blocker", "Constraint"),
    ("active_programs", "Active programs"),
    ("key_risk", "Key risk"),
]


def _escape_table_cell(value: str) -> str:
    """Escape characters that would break a markdown table cell.

    Pipes need backslash-escaping; embedded newlines collapse to a space (the
    LLM is instructed to keep field values on one line, but defensive).
    """
    return value.replace("|", r"\|").replace("\n", " ").strip()


def _render_blurb(finding: CandidateFindings) -> list[str]:
    """Render a finding's trial and literature status and its CandidateBlurb as markdown lines.

    Layout per candidate:
        1. A 2-column markdown table: Trial status, Literature status and Development context, then one row per
           non-empty structured field (Stage, Literature, Constraint, Active programs, Key risk). The header row is
           intentionally blank so the table reads as a label/value pair list.
        2. A single bold-prefix `**Watch:** ...` line, only if `watch` is set.
        3. The 2-sentence italicized prose, only if set.

    If every structured field AND the prose are empty, returns an empty list
    (caller falls through to the unchanged ranked line).
    """
    blurb = finding.blurb
    if blurb is None:
        return []
    table_rows: list[tuple[str, str]] = []
    trial_status = finding.clinical_trials.status if finding.clinical_trials else ""
    es = finding.literature.evidence_summary if finding.literature else None
    literature_status = es.status if es else ""
    if trial_status:
        table_rows.append(("Trial status", trial_status))
    if literature_status:
        table_rows.append(("Literature status", literature_status))
    development_context = (
        _development_context(finding.clinical_trials) if finding.clinical_trials else ""
    )
    if development_context:
        table_rows.append(("Development context", development_context))
    for attr, label in _BLURB_TABLE_FIELDS:
        value = getattr(blurb, attr, "").strip()
        if value:
            table_rows.append((label, _escape_table_cell(value)))
    watch = blurb.watch.strip()
    prose = blurb.prose.strip()
    if not table_rows and not watch and not prose:
        return []

    out: list[str] = []
    if table_rows:
        # Empty header row → CommonMark still renders a valid table; the visible
        # output looks like a label/value pair list with column alignment.
        out.append("|  |  |")
        out.append("|---|---|")
        for label, value in table_rows:
            out.append(f"| **{label}** | {value} |")
    if watch:
        if out:
            out.append("")
        out.append(f"**Watch:** {_escape_table_cell(watch)}")
    if prose:
        if out:
            out.append("")
        out.append(f"_{prose}_")
    return out


def _splice_blurbs_into_summary(summary: str, findings: list[CandidateFindings]) -> str:
    """Replace each ranked summary line's structured tail with the matching blurb.

    The supervisor's summary string is a ranked list of the form
    `N. <disease> — literature: ..., trials: ...`. For each line
    that matches a finding with a populated CandidateBlurb, the structured tail
    (everything from the em-dash onward) is stripped and the blurb is rendered
    underneath as: structured fields (only non-empty ones), then the 2-sentence
    prose. Lines that don't match any finding (e.g. the trailing "Closed signals:"
    line) and lines without an em-dash are passed through unchanged. Disease
    matching is case-insensitive on the disease name only.
    """
    blurb_by_disease: dict[str, CandidateFindings] = {}
    for f in findings:
        if not _render_blurb(f):
            continue
        blurb_by_disease[f.disease.lower().strip()] = f
    if not blurb_by_disease:
        return summary

    # Group "rank": the rank number ("1", "2", ...). Group "head": disease portion
    # (before em-dash). Any leading whitespace the LLM emitted is dropped — the rank
    # line is rebuilt flush-left so it lines up with the field/prose lines rendered
    # below it (and so CommonMark doesn't treat 4+ leading spaces as a code block).
    # The em-dash tail is OPTIONAL: finalize_supervisor rebuilds the ranked block from the validated
    # blurbs and carries over whatever tail the LLM wrote, which is "" when the LLM never emitted a
    # proper ranked line for that disease. A tail-less line ("14. hypoglycemia") must still be
    # recognized, or its blurb is never spliced and the entry renders as a bare heading. The tail is
    # discarded either way — the blurb replaces it.
    rank_line = re.compile(r"^\s*(?P<rank>\d+)\.\s+(?P<head>.+?)(?:\s+—\s+.+)?$")
    footer_line = re.compile(
        r"^\s*(?:Demoted\s+—|Closed\s+signals\s*:|Not\s+ranked\s*:|Evidence\s+gate\s+exclusions\s*:)",
        re.IGNORECASE,
    )
    out_lines: list[str] = []
    footer_separator_emitted = False
    for line in summary.splitlines():
        if not footer_separator_emitted and footer_line.match(line):
            # Separator between the blurb stack and the footer block so the
            # demoted/closed/exclusions lines don't sit flush against the last
            # blurb's prose.
            out_lines.append("---")
            out_lines.append("")
            footer_separator_emitted = True
        m = rank_line.match(line)
        if m is None:
            out_lines.append(line)
            continue
        head = m.group("head")
        head_lower = head.lower()
        match_key: str | None = None
        # Longest-match avoids "lung cancer" stealing a match meant for
        # "non-small cell lung cancer".
        for key in sorted(blurb_by_disease.keys(), key=len, reverse=True):
            if key and key in head_lower:
                match_key = key
                break
        if match_key is None:
            out_lines.append(line)
            continue
        finding = blurb_by_disease.pop(match_key)
        rank = m.group("rank")
        # Markdown collapses adjacent non-blank lines into one paragraph, so emit
        # a blank line between the ranked disease line and the blurb block (and a
        # trailing blank so the next ranked entry doesn't fold back into this one).
        out_lines.append(f"{rank}. {_title_case_disease(head)}")
        out_lines.append("")
        out_lines.extend(_render_blurb(finding))
        out_lines.append("")
    return "\n".join(out_lines)


def format_report(output: SupervisorOutput) -> str:
    """Render a SupervisorOutput as a Markdown string."""
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    drug = output.drug_name or "Unknown drug"

    lines: list[str] = [
        f"# IndicationScout Report: {_title_case_disease(drug)}",
        f"_Generated {now}_",
        "",
        "_Not for clinical use; for research purposes only_",
        "",
    ]
    if not output.is_investigate:
        lines += [
            "**_Candidates are new REPURPOSING opportunities found through the drug's known molecular targets._**",
            "",
            "**_Approved uses and off-target indications are out of scope. "
            "This is a proof of concept; results are illustrative._**",
            "",
        ]
    lines += [
        "---",
        "",
    ]

    # Summary — render the supervisor's prose intro, then each top-disease as a ranked
    # entry with its blurb pulled from disease_findings. Title-case any known disease
    # names that appear inside the LLM-generated prose.
    known_diseases = [f.disease for f in output.disease_findings] + list(
        output.candidate_diseases or []
    )
    findings_by_canonical = {
        f.disease.lower().strip(): f for f in output.disease_findings
    }

    lines += ["## Summary", ""]
    if output.summary:
        spliced = _splice_blurbs_into_summary(output.summary, output.disease_findings)
        lines.append(_title_case_known_diseases(spliced, known_diseases))
        lines.append("")
    elif output.top_diseases:
        for rank, disease in enumerate(output.top_diseases, start=1):
            finding = findings_by_canonical.get(disease.lower().strip())
            lines.append(f"{rank}. {_title_case_disease(disease)}")
            lines.append("")
            if finding is not None:
                lines.extend(_render_blurb(finding))
            lines.append("")
    else:
        lines.append("_No summary produced._")
        lines.append("")

    lines += [
        "_Note: trial counts in this summary reflect ClinicalTrials.gov only and may "
        "undercount activity registered in ex-US registries (e.g. jRCT, ChiCTR, "
        "EU-CTR, ANZCTR). Studies cited in the literature section may reference "
        "trials in those registries that are not represented in the trial counts above._",
        "",
        "---",
        "",
    ]

    # Drug-level safety — the drug-wide signal is ~identical across candidates, so collapse to the
    # first non-empty and render ONCE here (not repeated per disease). Per-candidate DISEASE-SPECIFIC
    # harm is rendered inside each Literature block. Prefer the pre-collapsed field if set, else
    # pick-first from the findings.
    # Prefer the collapsed drug-level fields the supervisor now populates. Fall back to the
    # pick-first-summary / union-PMIDs collapse for legacy payloads (e.g. frozen gold snapshots)
    # written before the supervisor carried these fields.
    drug_safety = output.drug_safety_summary
    regulatory_safety = output.drug_regulatory_safety_summary
    regulatory_full_labels = output.drug_regulatory_safety_full_labels
    pharmacovigilance = output.drug_pharmacovigilance_summary
    literature_safety = output.drug_literature_safety_summary
    drug_safety_pmids = list(output.drug_safety_pmids)
    if not drug_safety:
        for f in output.disease_findings:
            es = f.literature.evidence_summary if f.literature else None
            if es is None:
                continue
            if not drug_safety and es.safety_summary:
                drug_safety = es.safety_summary
            if not regulatory_safety and es.regulatory_safety_summary:
                regulatory_safety = es.regulatory_safety_summary
            if not regulatory_full_labels and es.regulatory_safety_full_labels:
                regulatory_full_labels = es.regulatory_safety_full_labels
            if not pharmacovigilance and es.pharmacovigilance_summary:
                pharmacovigilance = es.pharmacovigilance_summary
            if not literature_safety and es.literature_safety_summary:
                literature_safety = es.literature_safety_summary
            for pmid in es.safety_pmids:
                if pmid not in drug_safety_pmids:
                    drug_safety_pmids.append(pmid)
    if drug_safety or regulatory_safety or pharmacovigilance or literature_safety:
        lines += ["## Drug Safety", ""]
        lines.append(
            "_Drug-wide safety signal — applies to the drug generally, not to any single "
            "candidate indication below._"
        )
        lines.append("")
        if regulatory_safety:
            lines.append(f"**Regulatory label:** {_linkify_pmids(regulatory_safety)}")
        if pharmacovigilance:
            lines.append(
                f"\n**Pharmacovigilance:** {_linkify_pmids(pharmacovigilance)}"
            )
        if literature_safety:
            lines.append(f"\n**Literature:** {_linkify_pmids(literature_safety)}")
        if drug_safety and not (
            regulatory_safety or pharmacovigilance or literature_safety
        ):
            lines.append(f"**Safety:** {_linkify_pmids(drug_safety)}")
        if drug_safety_pmids:
            pmid_links = ", ".join(
                f"[{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"
                for pmid in drug_safety_pmids
            )
            lines.append(f"\n**Safety PMIDs:** {pmid_links}")
        lines += ["", "---", ""]

    # Per-disease findings
    lines += ["## Findings by Disease", ""]
    if output.disease_findings:
        for finding in output.disease_findings:
            # Each disease nests UNDER "## Findings by Disease", so it is an H3 and its
            # Literature/Clinical Trials subsections are H4 — keeps the heading hierarchy
            # nested for document navigation/TOC rather than flat at H2/H3.
            lines += [
                f"### {_title_case_disease(finding.disease)}",
                "",
            ]

            if finding.literature:
                lines += [
                    f"#### Literature — {_title_case_disease(finding.disease)}",
                    "",
                    _fmt_literature(finding.literature),
                    "",
                ]

            if finding.clinical_trials:
                lines += [
                    "#### Clinical Trials",
                    "",
                    _fmt_clinical_trials(
                        finding.clinical_trials,
                        finding.disease,
                        finding.approval_relationship,
                    ),
                    "",
                ]

            lines.append("---")
            lines.append("")
    else:
        lines.append("_No candidate findings produced._")

    lines += ["", "---", ""]

    # Candidate diseases — investigated status matches disease_findings
    investigated_diseases = {
        finding.disease.lower().strip() for finding in output.disease_findings
    }
    lines += ["## Diseases Considered", ""]
    if output.candidate_diseases:
        for c in output.candidate_diseases:
            marker = (
                "✓ investigated"
                if c.lower().strip() in investigated_diseases
                else "not investigated"
            )
            lines.append(f"- **{_title_case_disease(c)}** {marker}")
    else:
        lines.append("_No candidates surfaced._")
    lines += ["", "---", ""]

    if regulatory_full_labels:
        lines += [
            "## Appendix: Full FDA Boxed Warning Labels",
            "",
            "_Verbatim boxed-warning text per approved product label — the source of "
            "record for the LLM-summarized digest in the Drug Safety section above._",
            "",
            regulatory_full_labels,
            "",
        ]

    return "\n".join(lines)
