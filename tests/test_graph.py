"""End-to-end graph tests with a fake LLM and fake jobs API."""

import uuid

import pytest
from langgraph.types import Command

from talent_scout import build_graph, run_scout
from talent_scout.config import SETTINGS
from talent_scout.runner import pending_interrupt
from talent_scout.state import initial_state


def _cfg():
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


def test_clear_request_goes_straight_through(fake_llm, fake_jobs):
    llm = fake_llm(clear=True)
    calls = fake_jobs(per_call=60)
    g = build_graph()
    cfg = _cfg()
    result = g.invoke(initial_state("Data Analyst, Bangalore"), cfg)
    assert pending_interrupt(result) is None
    brief = result["brief"]
    assert brief.run_notes.questions_asked == []
    assert len(calls) == 2  # model's two tool calls
    # duplicates across the two calls were removed
    assert brief.run_notes.postings_fetched == 60
    # hallucinated evidence id dropped; numbers/confidence come from evidence
    assert all(i.evidence_id != "made_up" for i in brief.insights)
    vol = next(i for i in brief.insights if i.evidence_id == "volume")
    assert vol.supporting_postings == 60 and vol.confidence == "High"
    # lead skills filtered to real skills, Postgres merged into PostgreSQL
    assert "Underwater basket weaving" not in brief.recommendations.lead_skills
    assert sum("postgres" in s.lower() for s in brief.recommendations.lead_skills) == 1
    assert brief.recommendations.salary_band.currency == "INR"
    assert "# Talent Market Brief" in result["brief_markdown"]
    assert llm.calls["RequestAssessment"] == 1


def test_ambiguous_request_pauses_and_resumes_on_same_thread(fake_llm, fake_jobs):
    fake_llm(clear=False)
    fake_jobs(per_call=60)
    g = build_graph()
    cfg = _cfg()
    result = g.invoke(initial_state("Engineer, Texas"), cfg)
    payload = pending_interrupt(result)
    assert payload["type"] == "clarify"
    assert 1 <= len(payload["questions"]) <= 3
    assert g.get_state(cfg).next == ("clarify",)  # paused, checkpointed

    result = g.invoke(Command(resume=["Software engineer", "Austin"]), cfg)
    assert pending_interrupt(result) is None
    notes = result["brief"].run_notes
    assert notes.questions_asked == ["Which kind of engineer?", "All of Texas or one city?"]
    assert notes.answers_given == ["Software engineer", "Austin"]
    assert result["request"].role == "Software Engineer"


def test_vague_answers_stop_after_max_rounds(fake_llm, fake_jobs):
    fake_llm(clear=False, vague_forever=True)
    fake_jobs(per_call=60)
    g = build_graph()
    pauses = []
    state = run_scout(g, "Engineer, Texas", lambda p: pauses.append(p) or ["not sure", "whatever"])
    assert len(pauses) == SETTINGS.max_clarify_rounds
    assert any("Still ambiguous" in w for w in state["brief"].run_notes.warnings)


def test_too_few_postings_broadens_twice_then_continues(fake_llm, fake_jobs):
    fake_llm(clear=True)
    calls = fake_jobs(per_call=5)  # 5 unique postings, far below MIN_POSTINGS
    g = build_graph()
    result = g.invoke(initial_state("Data Analyst, Bangalore"), _cfg())
    notes = result["brief"].run_notes
    assert notes.broaden_attempts == 2
    assert len(calls) == 6  # 3 fetch rounds x 2 tool calls
    assert any("Only 5 postings matched" in w for w in notes.warnings)
    assert any("Broaden attempt 2" in a for a in notes.assumptions)
    # all insights on 5 postings are Low or Medium at best
    assert all(i.confidence == "Low" for i in result["brief"].insights)


def test_run_never_exceeds_api_budget(fake_llm, fake_jobs, isolated_settings):
    object.__setattr__(isolated_settings, "adzuna_max_calls", 3)
    fake_llm(clear=True)
    calls = fake_jobs(per_call=5)  # too few -> wants to broaden twice (6 calls)
    result = build_graph().invoke(initial_state("Data Analyst, Bangalore"), _cfg())
    notes = result["brief"].run_notes
    assert notes.api_calls <= 3 and len(calls) <= 3
    assert any("budget" in w for w in notes.warnings)


def test_large_volume_is_batched_in_parallel(fake_llm, fake_jobs):
    llm = fake_llm(clear=True)
    fake_jobs(per_call=130, overlap=False)  # 2 calls -> 260 unique postings
    g = build_graph()
    result = g.invoke(initial_state("Data Analyst, Bangalore"), _cfg())
    analysed = result["brief"].run_notes.postings_analysed
    assert analysed > 200
    assert llm.calls["BatchExtraction"] == -(-analysed // SETTINGS.batch_size)
    assert len({r.posting_id for r in result["batch_results"]}) == analysed


def test_api_failure_does_not_crash(fake_llm, fake_jobs):
    fake_llm(clear=True)
    fake_jobs(fail=True)
    g = build_graph()
    result = g.invoke(initial_state("Data Analyst, Bangalore"), _cfg())
    brief = result["brief"]
    assert brief.run_notes.postings_analysed == 0
    assert brief.run_notes.broaden_attempts == 0  # API down: broadening skipped
    assert any("ERROR" in w for w in brief.run_notes.warnings)
    # No data is reported as such, once, with the reason: not as a market verdict.
    assert brief.hiring_outlook.label == "Not enough data"
    assert "job search failed" in brief.hiring_outlook.reason and "429" in brief.hiring_outlook.reason
    assert brief.insights == [] and brief.recommendations.salary_band.status == "withheld"
    assert result["brief_markdown"].count("No relevant postings") == 0


def test_brief_llm_failure_uses_rule_based_brief(fake_llm, fake_jobs):
    fake_llm(clear=True, brief_fails=True)
    fake_jobs(per_call=60)
    result = build_graph().invoke(initial_state("Data Analyst, Bangalore"), _cfg())
    assert any("rule-based brief" in w for w in result["brief"].run_notes.warnings)
    assert result["brief"].insights


def test_model_without_tool_calls_falls_back_to_plan(fake_llm, fake_jobs):
    fake_llm(clear=True, no_tool_calls=True)
    calls = fake_jobs(per_call=60)
    result = build_graph().invoke(initial_state("Data Analyst, Bangalore"), _cfg())
    assert [c[0] for c in calls] == ["data analyst", "analytics analyst"]
    assert result["brief"].run_notes.postings_analysed == 60


def test_plan_review_pause_accepts_edits(fake_llm, fake_jobs):
    fake_llm(clear=True, no_tool_calls=True)
    calls = fake_jobs(per_call=60)
    g = build_graph()
    cfg = _cfg()
    result = g.invoke(initial_state("Data Analyst, Bangalore", review_plan=True), cfg)
    assert pending_interrupt(result)["type"] == "review_plan"
    g.invoke(Command(resume={"title_variants": ["bi analyst"]}), cfg)
    assert [c[0] for c in calls] == ["bi analyst"]


def test_preferences_remembered_across_runs(fake_llm, fake_jobs):
    from langgraph.store.memory import InMemoryStore
    fake_llm(clear=True)
    fake_jobs(per_call=60)
    store = InMemoryStore()
    g = build_graph(store=store)
    g.invoke(initial_state("Data Analyst, Bangalore", user_id="u1"), _cfg())
    assert store.get(("preferences", "u1"), "defaults").value["currency"] == "INR"


def test_llm_screening_drops_adjacent_and_off_target(fake_llm, fake_jobs):
    from tests.conftest import make_postings
    fake_llm(clear=True)
    # 'Business Analyst' passes the 'analyst' keyword but is adjacent; accountants don't match at all.
    extra = make_postings(8, title="Business Analyst", prefix="ba") + make_postings(4, title="Accountant", prefix="ac")
    fake_jobs(per_call=60, extra=extra)
    result = build_graph().invoke(initial_state("Data Analyst, Bangalore"), _cfg())
    stats, brief = result["stats"], result["brief"]
    assert stats.analysed_postings == 60
    assert stats.adjacent_excluded == 8 and stats.off_target_excluded == 4
    assert stats.screened_postings == 72


def test_skill_confidence_follows_mentions_and_insights_cite_postings(fake_llm, fake_jobs):
    fake_llm(clear=True)
    fake_jobs(per_call=60)
    result = build_graph().invoke(initial_state("Data Analyst, Bangalore"), _cfg())
    for e in result["stats"].evidence:
        if e.id.startswith("skill_") or e.id == "work_mode":  # both count mentions
            assert e.n_postings == len(e.posting_ids)
            assert e.confidence == ("High" if e.n_postings >= 30 else "Medium" if e.n_postings >= 10 else "Low")
    ins = next(i for i in result["brief"].insights if i.evidence_id == "skill_1")
    assert ins.posting_ids and ins.sources and ins.sources[0].id in ins.posting_ids


def test_salary_band_withheld_when_too_few_salaries(fake_llm, monkeypatch):
    from tests.conftest import make_postings
    fake_llm(clear=True)
    from talent_scout import jobs_api

    def impl(**k):
        posts = make_postings(40)
        for i, p in enumerate(posts):  # only 3 disclosed salaries
            if i >= 3:
                p.salary_min = p.salary_max = None
            else:
                p.salary_is_predicted = False
        return posts, 40
    monkeypatch.setattr(jobs_api, "_SEARCH_IMPL", impl)
    result = build_graph().invoke(initial_state("Data Analyst, Bangalore"), _cfg())
    band = result["brief"].recommendations.salary_band
    assert band.status == "withheld" and band.low is None and "too few for a band" in band.rationale
    assert "No band suggested" in result["brief_markdown"]


def test_paused_run_survives_a_restart_with_sqlite_checkpoints(fake_llm, fake_jobs, tmp_path):
    from langgraph.types import Command
    from talent_scout.graph import sqlite_checkpointer
    fake_llm(clear=False)
    fake_jobs(per_call=60)
    db = str(tmp_path / "ckpt.db")
    cfg = {"configurable": {"thread_id": "restart"}}
    first = build_graph(checkpointer=sqlite_checkpointer(db))
    first.invoke(initial_state("Engineer, Texas"), cfg)
    assert first.get_state(cfg).next  # paused at the clarifying question
    del first  # "restart": a new process would build a fresh graph on the same file
    second = build_graph(checkpointer=sqlite_checkpointer(db))
    result = second.invoke(Command(resume=["Software", "Austin"]), cfg)
    assert result["brief"].run_notes.answers_given == ["Software", "Austin"]
    assert any(e.id == "ad_age" for e in result["stats"].evidence)


def test_remembered_currency_does_not_leak_into_another_country(fake_llm, fake_jobs):
    llm_ = fake_llm(clear=True)
    llm_.currency = "USD"  # e.g. copied from preferences saved by an earlier US run
    fake_jobs(per_call=60)
    result = build_graph().invoke(initial_state("Data Analyst, Bangalore"), _cfg())
    assert result["request"].currency == "INR" and result["stats"].currency == "INR"
    llm_.currency = "USD"
    result = build_graph().invoke(initial_state("Data Analyst, Bangalore, pay in USD"), _cfg())
    assert result["stats"].currency == "USD"  # asked for explicitly: kept
