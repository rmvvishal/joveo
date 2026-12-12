"""Graph nodes. Each takes the state and returns a partial update.

Routing functions (``route_*``) live here too; they only read state and
return the name of the next node, so every decision is visible in the graph.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.config import get_store
from langgraph.types import Send, interrupt

from . import claims, jobs_api, llm, prompts
from .config import SETTINGS
from .processing import (CONFIDENCE_RULES, compute_stats, canonical_skill, dedupe,
                         relevant_postings)
from .render import render_markdown
from .schemas import (ADZUNA_COUNTRIES, BatchExtraction, BriefDraft, BroadenDecision,
                      HiringRequest, Insight, MarketBrief, MarketStats, OutlookDraft, PostingRef,
                      Recommendations, RequestAssessment, RunNotes, SalaryBand, SearchPlan)
from .state import BatchInput, ScoutState

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Long-term memory helpers (LangGraph Store)
# ---------------------------------------------------------------------------
def _store():
    try:
        return get_store()
    except Exception:  # graph compiled without a store
        return None


def _load_prefs(user_id: str) -> dict:
    store = _store()
    if not store:
        return {}
    item = store.get(("preferences", user_id), "defaults")
    return dict(item.value) if item else {}


def _save_prefs(user_id: str, request: HiringRequest, currency: str) -> None:
    store = _store()
    if not store:
        return
    prefs = _load_prefs(user_id)
    prefs.update({"currency": currency, "last_country": request.country_code})
    store.put(("preferences", user_id), "defaults", prefs)


# ---------------------------------------------------------------------------
# Step 1-2: intake and the human-in-the-loop pause
# ---------------------------------------------------------------------------
def intake(state: ScoutState) -> dict:
    """Normalise the request and decide whether to ask the user anything."""
    prefs = _load_prefs(state.get("user_id", "default"))
    qa = list(zip(state.get("questions_asked", []), state.get("answers_given", [])))
    context = [f"Hiring request: {state['raw_request']}"]
    if qa:
        context.append("Clarifying Q&A so far:\n" + "\n".join(f"Q: {q}\nA: {a}" for q, a in qa))
    if prefs:
        context.append(f"Saved user preferences (use only to fill gaps): {json.dumps(prefs)}")

    a = llm.structured(RequestAssessment, [SystemMessage(prompts.INTAKE_SYSTEM),
                                           HumanMessage("\n\n".join(context))])
    req = a.request
    req.country_code = (req.country_code or "").lower()
    if not req.currency and prefs.get("currency") and \
            ADZUNA_COUNTRIES.get(req.country_code) == prefs.get("currency"):
        req.currency = prefs["currency"]
    # A remembered currency must not leak into another country's brief (e.g. USD from a Texas
    # run onto a Bangalore one): keep a foreign currency only if this conversation asked for it.
    local = ADZUNA_COUNTRIES.get(req.country_code)
    said = (state["raw_request"] + " " + " ".join(state.get("answers_given", []))).lower()
    if req.currency and local and req.currency.upper() != local and req.currency.lower() not in said:
        req.currency = local

    # Code-level checks the model can't be trusted with.
    problems = []
    if not req.role.strip():
        problems.append("What role are you hiring for?")
    if req.country_code not in ADZUNA_COUNTRIES:
        problems.append("Which country is this role in? (supported: "
                        + ", ".join(c.upper() for c in ADZUNA_COUNTRIES) + ")")
    is_clear = a.is_clear and not problems
    questions = (problems + list(a.questions))[:3] or ["Could you say more about the role and location?"]

    rounds = state.get("clarify_rounds", 0)
    update: dict[str, Any] = {"request": req}
    if is_clear or rounds >= SETTINGS.max_clarify_rounds:
        update["is_clear"] = True
        update["assumptions"] = list(a.assumptions)
        if not is_clear:
            update["warnings"] = [f"Still ambiguous after {rounds} clarification round(s); "
                                  "continued with the assumptions listed."]
            if req.country_code not in ADZUNA_COUNTRIES:
                req.country_code = prefs.get("last_country", "us")
                update["assumptions"].append(f"Country unclear; defaulted to {req.country_code.upper()}.")
            if not req.role.strip():
                req.role = state["raw_request"]
    else:
        update["is_clear"] = False
        update["pending_questions"] = questions
    return update


def route_after_intake(state: ScoutState) -> str:
    return "plan" if state.get("is_clear") else "clarify"


def _as_answers(value: Any, n: int) -> list[str]:
    """Accept a string, list or {question: answer} dict from the resume value."""
    if isinstance(value, dict):
        vals = [str(v) for v in value.values()]
    elif isinstance(value, (list, tuple)):
        vals = [str(v) for v in value]
    else:
        vals = [str(value or "")]
    if len(vals) == 1 and n > 1:
        return vals * 1 + [""] * (n - 1)  # one combined answer covers all questions
    return (vals + [""] * n)[:n]


def clarify(state: ScoutState) -> dict:
    """Pause the graph and wait for the user's answers.

    ``interrupt`` saves the state via the checkpointer and returns control to
    the caller. When the caller invokes the graph with
    ``Command(resume=answers)`` on the same thread_id, this node re-runs from
    the top and ``interrupt`` returns ``answers`` instead of pausing.
    """
    questions = state.get("pending_questions", [])
    answers = interrupt({"type": "clarify", "questions": questions})
    answers = _as_answers(answers, len(questions))
    return {
        "questions_asked": questions,
        "answers_given": [a if a.strip() else "(no answer)" for a in answers],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
        "pending_questions": [],
    }


# ---------------------------------------------------------------------------
# Step 3: plan, optional review pause, fetch, broaden
# ---------------------------------------------------------------------------
def plan(state: ScoutState) -> dict:
    req = state["request"]
    p = llm.structured(SearchPlan, [SystemMessage(prompts.PLAN_SYSTEM),
                                    HumanMessage(f"Request: {req.model_dump_json()}")])
    # Location and country come from the (clarified) request, not the model.
    p.country_code = req.country_code
    p.location = req.location
    p.title_variants = list(dict.fromkeys(t.strip() for t in p.title_variants if t.strip()))[:5] or [req.role]
    p.relevance_keywords = [k.lower() for k in p.relevance_keywords if k.strip()] or req.role.lower().split()
    return {"plan": p, "plan_approved": False}


def route_after_plan(state: ScoutState) -> str:
    return "review_plan" if state.get("review_plan_enabled") else "fetch"


def review_plan(state: ScoutState) -> dict:
    """Optional second pause: user approves (True / "ok") or sends edits (dict)."""
    p: SearchPlan = state["plan"]
    resp = interrupt({"type": "review_plan", "plan": p.model_dump()})
    if isinstance(resp, dict) and resp:
        allowed = {k: v for k, v in resp.items() if k in SearchPlan.model_fields}
        p = SearchPlan.model_validate({**p.model_dump(), **allowed})
        return {"plan": p, "plan_approved": True,
                "assumptions": [f"User edited the search plan: {sorted(allowed)}"]}
    return {"plan_approved": True}


def fetch(state: ScoutState) -> dict:
    """Let the model call the jobs tool, then dedupe into the posting pool."""
    p: SearchPlan = state["plan"]
    already = state.get("search_queries", [])
    used = state.get("api_calls", 0)
    remaining = SETTINGS.adzuna_max_calls - used
    replay = state.get("replay_queries") if not already else None
    if replay:  # re-run recorded searches from the disk cache only (no API calls)
        remaining = 0
    elif remaining <= 0:
        return {"budget_exhausted": True,
                "warnings": [f"Adzuna call budget ({SETTINGS.adzuna_max_calls} per run) used up; "
                             "no further searches."]}
    msgs = [SystemMessage(prompts.FETCH_SYSTEM),
            HumanMessage(f"Search plan: {p.model_dump_json()}\nAlready run: {already or 'none'}\n"
                         f"Remaining API call budget: {remaining}")]
    tool_calls = []
    warnings: list[str] = []
    if replay:
        tool_calls = [{"name": "search_jobs", "id": f"replay{i}", "args": _parse_query(q, p)}
                      for i, q in enumerate(replay)]
        warnings.append("Replayed the recorded searches from the local cache (no new API calls).")
    else:
        try:
            ai: AIMessage = llm.with_tools([jobs_api.search_jobs]).invoke(msgs)
            tool_calls = [tc for tc in (ai.tool_calls or []) if tc["name"] == "search_jobs"][:3]
        except Exception as e:
            log.warning("tool-calling LLM failed: %s", e)
    if not tool_calls:  # model didn't call the tool: run the plan directly
        warnings.append("Model made no tool calls; ran the search plan directly.")
        tool_calls = [{"name": "search_jobs", "id": f"auto{i}", "args": {
            "what": t, "country": p.country_code, "where": p.location,
            "max_days_old": p.max_days_old, "pages": 1}}
            for i, t in enumerate(v for v in p.title_variants
                                  if f"{v} | {p.location or p.country_code} | {p.max_days_old}d" not in already)][:3]

    # The budget is enforced inside the client too, so a greedy plan can't overspend.
    jobs_api.CALLS.network, jobs_api.CALLS.cached, jobs_api.CALLS.auth_failed = 0, 0, False
    jobs_api.CALLS.rate_limited = False
    jobs_api.CALLS.budget = remaining
    fetched = []
    queries, failures = [], 0
    for tc in tool_calls:
        args = dict(tc["args"])
        args["country"] = p.country_code  # guard against the model drifting
        args["pages"] = max(1, min(int(args.get("pages") or 1), jobs_api.MAX_PAGES_PER_QUERY))
        result: ToolMessage = jobs_api.search_jobs.invoke({**tc, "args": args, "type": "tool_call"})
        queries.append(f"{args.get('what')} | {args.get('where') or p.country_code} | "
                       f"{args.get('max_days_old', 30)}d")
        if str(result.content).startswith("ERROR"):
            failures += 1
            warnings.append(str(result.content)[:240])
        fetched.extend(result.artifact or [])

    pool, dropped = dedupe(state.get("postings", []), fetched)
    if len(pool) > SETTINGS.max_postings:
        # Keep relevant postings first when trimming.
        rel = relevant_postings(pool, p.relevance_keywords)
        rest = [x for x in pool if x not in rel]
        pool = (rel + rest)[:SETTINGS.max_postings]
        warnings.append(f"Capped the pool at {SETTINGS.max_postings} postings.")
    rel_count = len(relevant_postings(pool, p.relevance_keywords))
    net, cached = jobs_api.CALLS.network, jobs_api.CALLS.cached
    jobs_api.CALLS.budget = None
    log.info("fetch: %s new, %s dupes, %s relevant, %s API calls, %s cached pages",
             len(fetched), dropped, rel_count, net, cached)
    return {
        "api_calls": used + net,
        "api_cache_hits": state.get("api_cache_hits", 0) + cached,
        "budget_exhausted": used + net >= SETTINGS.adzuna_max_calls,
        "postings": pool,
        "relevant_count": rel_count,
        "search_queries": queries,
        "fetch_failed": bool(tool_calls) and failures == len(tool_calls),
        "warnings": warnings,
    }


def _parse_query(q: str, p: SearchPlan) -> dict:
    """'what | where | 30d' (as recorded in run notes) -> search_jobs args."""
    what, where, days = (part.strip() for part in (q.split("|") + ["", "", ""])[:3])
    if where.lower() == p.country_code.lower():
        where = ""  # recorded as the country code when the whole country was searched
    return {"what": what, "country": p.country_code, "where": where,
            "max_days_old": int(days.rstrip("d") or 30), "pages": 2}


def route_after_fetch(state: ScoutState) -> str:
    if state.get("replay_queries"):
        return "prepare_analysis"  # replays never broaden: they reuse a past run's searches
    if state.get("relevant_count", 0) >= SETTINGS.min_postings:
        return "prepare_analysis"
    if state.get("fetch_failed") and not state.get("postings"):
        return "prepare_analysis"  # API is down / misconfigured: broadening won't help
    if state.get("budget_exhausted"):
        return "prepare_analysis"  # no API calls left to broaden with
    if state.get("broaden_attempts", 0) < SETTINGS.max_broaden_retries:
        return "broaden"
    return "prepare_analysis"


def broaden(state: ScoutState) -> dict:
    """Widen the search. Attempt 1: longer date range + adjacent titles.
    Attempt 2: whole country (if a city was set) + longest date range."""
    p: SearchPlan = state["plan"].model_copy(deep=True)
    attempt = state.get("broaden_attempts", 0) + 1
    notes = []
    p.max_days_old = min(180, max(p.max_days_old * 2, 60) if attempt == 1 else 180)
    notes.append(f"date range -> {p.max_days_old} days")
    if attempt >= 2 and p.location:
        notes.append(f"location '{p.location}' -> all of {p.country_code.upper()}")
        p.location = ""
    try:
        d = llm.structured(BroadenDecision, [SystemMessage(prompts.BROADEN_SYSTEM), HumanMessage(
            f"Role: {state['request'].role}\nCurrent plan: {p.model_dump_json()}\n"
            f"Relevant postings so far: {state.get('relevant_count', 0)}")])
        new_titles = [t for t in d.extra_title_variants if t.lower() not in
                      {x.lower() for x in p.title_variants}]
        p.title_variants = (p.title_variants + new_titles)[:8]
        p.relevance_keywords = list(dict.fromkeys(p.relevance_keywords +
                                                  [k.lower() for k in d.extra_relevance_keywords]))
        if new_titles:
            notes.append("added titles " + ", ".join(new_titles))
    except Exception as e:
        log.warning("broaden LLM failed: %s", e)
    note = f"Broaden attempt {attempt}: " + "; ".join(notes)
    return {"plan": p, "broaden_attempts": attempt, "assumptions": [note]}


# ---------------------------------------------------------------------------
# Step 4: batched analysis (parallel via Send) and merge
# ---------------------------------------------------------------------------
def _screening_pool(state: ScoutState):
    """Postings sent to the model for screening: keyword matches first, then the
    rest of the pool (so alternative titles the keywords missed still get a look)."""
    p: SearchPlan = state["plan"]
    pool = state.get("postings", [])
    kw = relevant_postings(pool, p.relevance_keywords)
    kw_ids = {x.id for x in kw}
    return (kw + [x for x in pool if x.id not in kw_ids])[:SETTINGS.max_postings]


def prepare_analysis(state: ScoutState) -> dict:
    n = state.get("relevant_count", 0)
    warnings = []
    if 0 < n < SETTINGS.min_postings:
        warnings.append(
            f"Only {n} postings matched the role's title keywords after {state.get('broaden_attempts', 0)} "
            f"broaden attempt(s) (target {SETTINGS.min_postings}); findings are directional.")
    return {"warnings": warnings} if warnings else {}


def dispatch_batches(state: ScoutState):
    """Fan out one ``analyse_batch`` per batch with the Send API."""
    posts = _screening_pool(state)
    if not posts:
        return "merge_analysis"
    size = SETTINGS.batch_size
    req: HiringRequest = state["request"]
    role = req.role + (f" ({req.seniority} level)" if req.seniority != "any" else "")
    return [Send("analyse_batch", BatchInput(batch_index=i // size, postings=posts[i:i + size], role=role))
            for i in range(0, len(posts), size)]


def analyse_batch(batch: BatchInput) -> dict:
    lines = [json.dumps({"posting_id": p.id, "title": p.title, "company": p.company,
                         "description": p.description[:700]}, ensure_ascii=False) for p in batch["postings"]]
    try:
        out = llm.structured(BatchExtraction, [SystemMessage(prompts.BATCH_SYSTEM), HumanMessage(
            f"Target role: {batch['role']}\nPostings (one JSON per line):\n" + "\n".join(lines))])
        return {"batch_results": out.postings}
    except Exception as e:  # one bad batch must not sink the run
        return {"warnings": [f"Analysis failed for batch {batch['batch_index'] + 1} "
                             f"({len(batch['postings'])} postings, {type(e).__name__}); "
                             "those postings fell back to the title-keyword relevance check."]}


def _relevant_after_screening(state: ScoutState) -> tuple[list, dict]:
    """Postings the model judged relevant. A posting the model did not classify
    (failed batch, missing id) falls back to the title-keyword check."""
    pool = _screening_pool(state)
    verdict = {r.posting_id: r.relevance for r in state.get("batch_results", [])}
    kws = state["plan"].relevance_keywords
    relevant, counts = [], {"screened": 0, "adjacent": 0, "off_target": 0}
    for p in pool:
        v = verdict.get(p.id, "unknown")
        if v != "unknown":
            counts["screened"] += 1
        if v == "relevant" or (v == "unknown" and relevant_postings([p], kws)):
            relevant.append(p)
        elif v in ("adjacent", "off_target"):
            counts[v] += 1
    return relevant, counts


def merge_analysis(state: ScoutState) -> dict:
    req: HiringRequest = state["request"]
    posts, counts = _relevant_after_screening(state)
    stats, warnings = compute_stats(state.get("postings", []), posts, posts, state.get("batch_results", []),
                                    req.country_code, req.currency, screening=counts)
    covered = {r.posting_id for r in state.get("batch_results", [])} & {p.id for p in posts}
    if posts and len(covered) < len(posts):
        warnings.append(f"Skills extracted for {len(covered)} of {len(posts)} postings; "
                        "skill shares use all analysed postings as the denominator.")
    if counts["screened"] and len(posts) < SETTINGS.min_postings:
        warnings.append(f"After screening, only {len(posts)} postings are the target role; "
                        "findings are directional.")
    return {"stats": stats, "warnings": warnings}


# ---------------------------------------------------------------------------
# Step 5: structured brief
# ---------------------------------------------------------------------------
def _no_data_reason(state: ScoutState) -> str:
    errors = [w for w in state.get("warnings", []) if w.startswith("ERROR")]
    if errors:
        msg = errors[0].split(": ", 1)[-1]
        return f"The job search failed ({msg})"
    if state.get("postings"):
        return "None of the postings found were the target role after screening"
    return "The job search returned no postings for this role and location"


def _fallback_draft(stats: MarketStats, req: HiringRequest, no_data_reason: str = "") -> BriefDraft:
    """Deterministic brief used when there is no data or the LLM fails."""
    ev = stats.evidence
    n = stats.analysed_postings
    where = req.location or req.country_code.upper()
    if n == 0:
        reason = no_data_reason or "No relevant postings were found"
        # model_construct: a no-data brief can't meet the LLM schema's minimums (3 insights, 1 skill).
        return BriefDraft.model_construct(
            summary=(f"No market brief for {req.role} in {where}: {reason[0].lower() + reason[1:]}. "
                     "Nothing below is evidence. Try again later, broaden the role or location, "
                     "or open one of the recorded sample runs."),
            insights=[],  # the outlook carries the reason; repeating it as an insight adds nothing
            suggested_job_title=req.role, title_rationale="From the request (no postings to compare).",
            lead_skills=[], salary_rationale="No salary data.",
            hiring_outlook=OutlookDraft(label="Not enough data", reason=f"{reason}."),
        )
    if n < 10:
        outlook = OutlookDraft(label="Hard to fill",
                               reason=f"Only {n} relevant postings: a niche market with little evidence.")
    else:
        outlook = OutlookDraft(label="Competitive", reason="Default when the analysis model was unavailable.")
    return BriefDraft(
        summary=(f"{n} relevant postings were analysed for {req.role} in "
                 f"{req.location or req.country_code.upper()}. See insights and run notes for caveats."),
        insights=[{"evidence_id": e.id, "statement": e.fact} for e in ev[:6]] if len(ev) >= 3 else
                 [{"evidence_id": ev[0].id, "statement": ev[0].fact}] * 3,
        suggested_job_title=stats.top_titles[0][0] if stats.top_titles else req.role,
        title_rationale="Most common title among postings." if stats.top_titles else "From the request.",
        lead_skills=[s.skill for s in stats.top_skills[:5]] or ["(no skills data)"],
        salary_rationale="Middle 50% of disclosed pay." if stats.salary_median else "No usable salary data.",
        hiring_outlook=outlook,
    )


def write_brief(state: ScoutState) -> dict:
    req: HiringRequest = state["request"]
    stats: MarketStats = state["stats"]
    warnings: list[str] = []
    ev_by_id = {e.id: e for e in stats.evidence}
    sal_ev = ev_by_id.get("salary")
    sal_conf = sal_ev.confidence if sal_ev else "Low"
    if stats.salary_sample < MIN_SALARIES_FOR_BAND:
        sal_status = "withheld"
    elif sal_conf == "Low":
        sal_status = "indicative"
    else:
        sal_status = "recommended"
    draft: Optional[BriefDraft] = None
    if stats.analysed_postings > 0:
        payload = {
            "role": req.role, "location": req.location or f"all of {req.country_code.upper()}",
            "seniority": req.seniority, "work_mode": req.work_mode,
            "evidence": [e.model_dump(exclude={"posting_ids"}) for e in stats.evidence],
            "top_skills": [s.model_dump(exclude={"posting_ids"}) for s in stats.top_skills[:10]],
            "titles": stats.top_titles, "warnings": state.get("warnings", []),
            "salary_band_status": sal_status,
        }
        try:
            draft = llm.structured(BriefDraft, [SystemMessage(prompts.BRIEF_SYSTEM),
                                                HumanMessage(json.dumps(payload, ensure_ascii=False))])
        except Exception as e:
            warnings.append(f"Brief writer failed ({type(e).__name__}); used a rule-based brief.")
    draft = draft or _fallback_draft(stats, req, _no_data_reason(state) if not stats.analysed_postings else "")
    checked, repaired = _check_claims(draft, stats, req, warnings)

    # Attach numbers and confidence from the evidence, never from the model.
    insights = []
    for i in draft.insights:
        e = ev_by_id.get(i.evidence_id)
        if not e:
            warnings.append(f"Dropped an insight citing unknown evidence '{i.evidence_id}'.")
            continue
        insights.append(Insight(statement=i.statement, confidence=e.confidence,
                                supporting_postings=e.n_postings, evidence_id=e.id,
                                posting_ids=e.posting_ids, sources=_sources(state, e.posting_ids)))
    known = {canonical_skill(s.skill): s.skill for s in stats.top_skills}
    lead = [known[canonical_skill(s)] for s in draft.lead_skills if canonical_skill(s) in known]
    lead = list(dict.fromkeys(lead)) or [s.skill for s in stats.top_skills[:5]]

    rec = Recommendations(
        job_title=draft.suggested_job_title, title_rationale=draft.title_rationale,
        salary_band=SalaryBand(
            currency=stats.currency, period="year",
            low=None if sal_status == "withheld" else _r(stats.salary_p25),
            high=None if sal_status == "withheld" else _r(stats.salary_p75),
            median=None if sal_status == "withheld" else _r(stats.salary_median),
            based_on_postings=stats.salary_sample, confidence=sal_conf, status=sal_status,
            rationale=_salary_note(sal_status, stats.salary_sample, draft.salary_rationale)),
        lead_skills=lead[:6])
    brief = MarketBrief(
        role=req.role, location=req.location or f"All of {req.country_code.upper()}",
        summary=draft.summary, insights=insights, recommendations=rec,
        hiring_outlook=draft.hiring_outlook,
        run_notes=RunNotes(
            questions_asked=state.get("questions_asked", []), answers_given=state.get("answers_given", []),
            postings_fetched=stats.total_fetched, postings_relevant=stats.relevant_postings,
            postings_analysed=stats.analysed_postings, search_queries=state.get("search_queries", []),
            broaden_attempts=state.get("broaden_attempts", 0),
            api_calls=state.get("api_calls", 0), api_cache_hits=state.get("api_cache_hits", 0),
            claims_checked=checked, claims_repaired=repaired,
            assumptions=list(dict.fromkeys(state.get("assumptions", []))),
            warnings=list(dict.fromkeys(state.get("warnings", []) + warnings)),
            confidence_rules=CONFIDENCE_RULES))
    _save_prefs(state.get("user_id", "default"), req, stats.currency)
    return {"brief": brief, "brief_markdown": render_markdown(brief, stats), "warnings": warnings}


MIN_SALARIES_FOR_BAND = 5


def _check_claims(draft: BriefDraft, stats: MarketStats, req: HiringRequest,
                  warnings: list[str]) -> tuple[int, int]:
    """Validate every number the model wrote against the evidence it may draw on, in place.

    An insight may only use numbers from the evidence item it cites; the summary and the
    outlook reason may use any evidence. A text with an unsupported number is replaced by
    the computed fact (cheaper and more reliable than asking the model again).
    Returns (texts checked, texts repaired).
    """
    ev = {e.id: e for e in stats.evidence}
    every = claims.allowed_numbers(e.fact for e in stats.evidence)
    checked = repaired = 0

    def check(text: str, allowed: list[float], what: str) -> bool:
        nonlocal checked, repaired
        checked += 1
        bad = claims.unsupported(text, allowed)
        if bad:
            repaired += 1
            warnings.append(f"{what} used number(s) not in the evidence ({', '.join(bad)}); "
                            "replaced with the computed fact.")
        return not bad

    for i in draft.insights:
        e = ev.get(i.evidence_id)
        if e and not check(i.statement, claims.allowed_numbers([e.fact]), f"Insight on '{e.id}'"):
            i.statement = e.fact
    if stats.analysed_postings:
        if not check(draft.summary, every, "Summary"):
            draft.summary = (f"{stats.analysed_postings} relevant postings for {req.role} in "
                             f"{req.location or req.country_code.upper()} were analysed. "
                             + " ".join(ev[k].fact for k in ("recency", "pay_disclosure") if k in ev))
        if not check(draft.hiring_outlook.reason, every, "Outlook reason"):
            draft.hiring_outlook.reason = " ".join(ev[k].fact for k in ("volume", "recency") if k in ev)
        sal = [ev[k].fact for k in ("salary", "pay_disclosure") if k in ev]
        if not check(draft.salary_rationale, claims.allowed_numbers(sal), "Salary rationale"):
            draft.salary_rationale = sal[0] if sal else "No usable salary data."
        if not check(draft.title_rationale, claims.allowed_numbers(
                [ev["titles"].fact] if "titles" in ev else []), "Title rationale"):
            draft.title_rationale = ev["titles"].fact if "titles" in ev else "From the request."
    return checked, repaired


def _salary_note(status: str, n: int, model_note: str) -> str:
    if status == "withheld":
        if n == 0:
            return "No postings with usable disclosed pay."
        return (f"Only {n} postings disclose usable pay, too few for a band. "
                "Benchmark with another salary source before advising the client.")
    if status == "indicative":
        return (f"Indicative only (Low confidence, {n} disclosed salaries): validate with another "
                f"source before sharing with the client. {model_note}")
    return model_note


def _sources(state: ScoutState, ids: list[str], k: int = 3) -> list[PostingRef]:
    by_id = {p.id: p for p in state.get("postings", [])}
    return [PostingRef(id=i, title=by_id[i].title, company=by_id[i].company, url=by_id[i].url)
            for i in ids[:k] if i in by_id]


def _r(x: Optional[float]) -> Optional[float]:
    return round(x, -2) if x is not None and x >= 10_000 else (round(x, 2) if x is not None else None)
