"""Render a MarketBrief as readable Markdown."""

from __future__ import annotations

from .processing import fmt_money
from .schemas import MarketBrief, MarketStats

_BADGE = {"High": "🟢 High", "Medium": "🟡 Medium", "Low": "🔴 Low"}


def render_markdown(b: MarketBrief, stats: MarketStats | None = None) -> str:
    r = b.recommendations
    sb = r.salary_band
    out = [f"# Talent Market Brief: {b.role}, {b.location}", "", "## Summary", b.summary, "",
           f"## Hiring outlook: **{b.hiring_outlook.label}**", b.hiring_outlook.reason, "",
           f"_{b.outlook_basis}_", "",
           "## Insights", "", "| # | Insight | Confidence | Postings | Example sources |", "|---|---|---|---|---|"]
    for i, ins in enumerate(b.insights, 1):
        src = " ".join(f"[{k}]({s.url})" if s.url else f"`{s.id}`" for k, s in enumerate(ins.sources, 1))
        out.append(f"| {i} | {ins.statement} | {_BADGE[ins.confidence]} | {ins.supporting_postings} | {src} |")
    if not b.insights:
        out[-2:] = ["_No insights: there were no relevant postings to analyse._"]
    if sb.status == "withheld":
        band = "No band suggested"
    else:
        band = (f"{fmt_money(sb.low, sb.currency)} to {fmt_money(sb.high, sb.currency)} per {sb.period} "
                f"(median {fmt_money(sb.median, sb.currency)}, from {sb.based_on_postings} postings, "
                f"{sb.confidence} confidence)")
        if sb.status == "indicative":
            band = "Indicative only: " + band
    out += ["", "## Recommendations",
            f"- **Job title:** {r.job_title}. {r.title_rationale}",
            f"- **Salary band:** {band}. {sb.rationale}",
            f"- **Lead skills:** {', '.join(r.lead_skills) or 'none (no data)'}"]
    if stats and stats.top_skills:
        out += ["", "### Most-requested skills", "", "| Skill | Postings | Share |", "|---|---|---|"]
        out += [f"| {s.skill} | {s.postings} | {round(s.share * 100)}% |" for s in stats.top_skills[:10]]
    if stats and stats.top_employers:
        out += ["", "### Top hiring employers", "", "| Employer | Postings |", "|---|---|"]
        out += [f"| {e} | {c} |" for e, c in stats.top_employers[:8]]
    n = b.run_notes
    out += ["", "## Run notes",
            f"- Postings: {n.postings_fetched} fetched (deduplicated), {n.postings_relevant} judged the "
            f"target role and analysed"
            + (f"; {stats.adjacent_excluded} adjacent-role and {stats.off_target_excluded} off-target "
               f"postings excluded after the model screened {stats.screened_postings}"
               if stats and stats.screened_postings else ""),
            "- Every insight lists the posting ids behind it in brief.json; `postings.csv` is the full audit trail",
            f"- Search broadened {n.broaden_attempts} time(s); Adzuna API calls: {n.api_calls} "
            f"(+{n.api_cache_hits} pages from cache)",
            f"- Numbers checked: {n.claims_checked} model-written texts checked against the evidence, "
            f"{n.claims_repaired} replaced with the computed fact",
            "- Queries: " + ("; ".join(f"`{q}`" for q in n.search_queries) or "none")]
    if n.questions_asked:
        out.append("- Clarifying questions:")
        out += [f"  - Q: {q}  \n    A: {a}" for q, a in zip(n.questions_asked, n.answers_given)]
    else:
        out.append("- Clarifying questions: none (request was clear)")
    if n.assumptions:
        out.append("- Assumptions:")
        out += [f"  - {a}" for a in n.assumptions]
    if n.warnings:
        out.append("- Warnings:")
        out += [f"  - {w}" for w in n.warnings]
    out += [f"- {n.confidence_rules}", "- Source: Adzuna job postings API. Salaries exclude Adzuna's "
            "model-estimated values and are normalised to annual pay."]
    return "\n".join(out) + "\n"
