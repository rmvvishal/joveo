"""Fakes for the LLM and the jobs API, so the graph can be tested offline."""

from __future__ import annotations

import random
from datetime import date, timedelta

import pytest
from langchain_core.messages import AIMessage

from talent_scout import jobs_api, llm
from talent_scout.schemas import (BatchExtraction, BriefDraft, BroadenDecision, HiringRequest,
                                  PostingSkills, RequestAssessment, SearchPlan, Posting)

SKILL_POOL = ["SQL", "Python", "Excel", "Power BI", "Tableau", "Postgres", "PostgreSQL", "Statistics"]


def make_postings(n: int, title="Data Analyst", seed=0, prefix="p"):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        disclosed = i % 3 != 0
        hourly = i % 10 == 1
        base = rng.randint(500_000, 1_500_000)
        out.append(Posting(
            id=f"{prefix}{i}", title=f"{title}" if i % 4 else f"Senior {title}",
            company=f"Company {i % 12}", location=f"Bangalore Area {prefix}{i}",
            created=(date.today() - timedelta(days=i % 40)).isoformat(),
            description="Need " + ", ".join(rng.sample(SKILL_POOL, 3)) + ". Remote friendly." * (i % 5 == 0),
            salary_min=(base / 2080 if hourly else base) if disclosed else None,
            salary_max=((base + 200_000) / 2080 if hourly else base + 200_000) if disclosed else None,
            salary_is_predicted=(i % 7 == 0),
        ))
    return out


class FakeLLM:
    """Answers ``llm.structured`` by schema type, and ``llm.with_tools`` with tool calls."""

    def __init__(self, clear=True, vague_forever=False, brief_fails=False, no_tool_calls=False,
                 bad_numbers=False):
        self.clear = clear
        self.vague_forever = vague_forever
        self.brief_fails = brief_fails
        self.no_tool_calls = no_tool_calls
        self.bad_numbers = bad_numbers
        self.calls: dict[str, int] = {}

    def structured(self, schema, messages):
        self.calls[schema.__name__] = self.calls.get(schema.__name__, 0) + 1
        text = messages[-1].content
        if schema is RequestAssessment:
            answered = "Clarifying Q&A" in text and not self.vague_forever
            if self.clear or answered:
                role, loc, cc = ("Data Analyst", "Bangalore", "in") if self.clear else ("Software Engineer", "Austin", "us")
                cur = getattr(self, "currency", "")  # simulate a model copying a remembered currency
                return RequestAssessment(request=HiringRequest(role=role, location=loc, country_code=cc,
                                                               currency=cur),
                                         is_clear=True, assumptions=["Full-time roles"])
            return RequestAssessment(request=HiringRequest(role="Engineer", location="Texas", country_code="us"),
                                     is_clear=False, ambiguities=["engineer type", "Texas scope"],
                                     questions=["Which kind of engineer?", "All of Texas or one city?"],
                                     assumptions=["Texas = whole state"])
        if schema is SearchPlan:
            return SearchPlan(title_variants=["data analyst", "analytics analyst"], relevance_keywords=["analyst"],
                              country_code="xx", location="ignored", max_days_old=30, target_postings=100)
        if schema is BroadenDecision:
            return BroadenDecision(extra_title_variants=["business analyst"], note="wider")
        if schema is BatchExtraction:
            import json
            rows = [json.loads(line) for line in text.split("\n") if line.startswith("{")]
            return BatchExtraction(postings=[PostingSkills(
                posting_id=r["posting_id"],
                relevance="off_target" if "Accountant" in r["title"] else
                          "adjacent" if "Business Analyst" in r["title"] else "relevant",
                skills=[s for s in SKILL_POOL if s.lower() in r["description"].lower()]) for r in rows])
        if schema is BriefDraft:
            if self.brief_fails:
                raise ValueError("malformed output")
            return BriefDraft(
                summary="Demand grew 40% this quarter." if self.bad_numbers else "Solid demand.",
                insights=[{"evidence_id": "volume", "statement":
                           "999 postings were analysed." if self.bad_numbers else "Many postings."},
                          {"evidence_id": "salary", "statement": "Pay is X."},
                          {"evidence_id": "skill_1", "statement": "SQL leads."},
                          {"evidence_id": "made_up", "statement": "Hallucinated."}],
                suggested_job_title="Data Analyst", title_rationale="Most common.",
                lead_skills=["sql", "Postgres", "Underwater basket weaving"],
                salary_rationale="Middle 50%.",
                hiring_outlook={"label": "Competitive", "reason": "Many employers."})
        raise AssertionError(f"unexpected schema {schema}")

    def with_tools(self, tools):
        fake = self

        class _Bound:
            def invoke(self, messages):
                if fake.no_tool_calls:
                    return AIMessage(content="I will not call tools.")
                return AIMessage(content="", tool_calls=[
                    {"name": "search_jobs", "id": "c1", "args": {"what": "data analyst", "country": "in",
                                                                 "where": "Bangalore", "pages": 1}},
                    {"name": "search_jobs", "id": "c2", "args": {"what": "analytics analyst", "country": "in",
                                                                 "where": "Bangalore", "pages": 1}}])
        return _Bound()


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path):
    """Tests get their own cache dir and fake keys; settings restored afterwards."""
    from talent_scout.config import SETTINGS
    saved = dict(vars(SETTINGS))
    for k, v in {"adzuna_cache_dir": str(tmp_path / "cache"), "adzuna_app_id": "id",
                 "adzuna_app_key": "key"}.items():
        object.__setattr__(SETTINGS, k, v)
    jobs_api.CALLS.network = jobs_api.CALLS.cached = 0
    jobs_api.CALLS.budget = None
    jobs_api.CALLS.auth_failed = False
    jobs_api.CALLS.rate_limited = False
    jobs_api.CALLS.lifetime_network = 0
    yield SETTINGS
    for k, v in saved.items():
        object.__setattr__(SETTINGS, k, v)


@pytest.fixture
def fake_llm(monkeypatch):
    def _install(**kw):
        f = FakeLLM(**kw)
        monkeypatch.setattr(llm, "structured", f.structured)
        monkeypatch.setattr(llm, "with_tools", f.with_tools)
        return f
    return _install


@pytest.fixture
def fake_jobs(monkeypatch):
    def _install(per_call=60, fail=False, overlap=True, extra=None):
        calls = []

        def impl(what, country, where="", max_days_old=30, pages=1):
            if not jobs_api.CALLS.can_call():  # behave like the real client for budgeting
                raise jobs_api.JobsAPIError("API call budget for this run is used up")
            calls.append((what, where, max_days_old))
            jobs_api.CALLS.network += 1
            if fail:
                raise jobs_api.JobsAPIError("HTTP 429 after 3 attempts")
            # Same seed/ids across calls when overlap=True -> exercises dedupe.
            prefix = "p" if overlap else f"q{len(calls)}_"
            found = make_postings(per_call, prefix=prefix, seed=len(calls) if not overlap else 0)
            return found + list(extra or []), per_call
        monkeypatch.setattr(jobs_api, "_SEARCH_IMPL", impl)
        return calls
    return _install
