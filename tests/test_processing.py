import httpx
import pytest

from talent_scout import jobs_api
from talent_scout.processing import (annual_salary, canonical_skill, compute_stats, confidence_for,
                                     count_skills, dedupe, is_relevant)
from talent_scout.schemas import Posting, PostingSkills


def P(i, **kw):
    base = dict(id=str(i), title="Data Analyst", company="Acme", location="Bangalore")
    base.update(kw)
    return Posting(**base)


def test_dedupe_by_id_and_by_title_company_location():
    a = [P(1)]
    merged, dropped = dedupe(a, [P(1), P(2), P(3, company="Other"), P(4, title="data  analyst")])
    assert [p.id for p in merged] == ["1", "3"]
    assert dropped == 3


def test_relevance_word_prefix():
    assert is_relevant(P(1, title="Senior Analysts"), ["analyst"])
    assert not is_relevant(P(1, title="Catalyst Chemist"), ["analyst"])


def test_skill_variants_merge_and_count_once_per_posting():
    ex = [PostingSkills(posting_id="1", skills=["Postgres", "PostgreSQL", "SQL"]),
          PostingSkills(posting_id="2", skills=["postgresql"]),
          PostingSkills(posting_id="ghost", skills=["Postgres"])]
    rows = {r.skill.lower(): r.postings for r in count_skills(ex, {"1", "2"})}
    assert rows["postgresql"] == 2 and rows["sql"] == 1
    assert canonical_skill("MS Excel") == "excel" and canonical_skill("React.js") == "react"


def test_salary_normalisation_hourly_monthly_annual():
    assert annual_salary(P(1, salary_min=20, salary_max=30), "USD") == 25 * 2080
    assert annual_salary(P(1, salary_min=40_000, salary_max=60_000), "INR") == 50_000 * 12
    assert annual_salary(P(1, salary_min=800_000, salary_max=1_200_000), "INR") == 1_000_000
    assert annual_salary(P(1, salary_min=400, salary_max=400), "GBP", "day") == 400 * 260
    assert annual_salary(P(1), "USD") is None
    assert annual_salary(P(1, salary_min=1, salary_max=1), "INR") is None  # implausible


def test_predicted_salaries_excluded_and_disclosure_share():
    posts = [P(1, salary_min=100_000, salary_max=120_000),
             P(2, salary_min=90_000, salary_max=90_000, salary_is_predicted=True),
             P(3)]
    stats, _ = compute_stats(posts, posts, posts, [], "us")
    assert stats.salary_disclosed == 1 and stats.salary_predicted_excluded == 1
    assert stats.salary_median == 110_000
    assert round(stats.salary_disclosed_share, 2) == 0.33
    sal = next(e for e in stats.evidence if e.id == "salary")
    assert sal.confidence == "Low"


def test_confidence_thresholds():
    assert confidence_for(30) == "High"
    assert confidence_for(29) == "Medium"
    assert confidence_for(9) == "Low"
    assert confidence_for(50, coverage=0.2) == "Medium"


def test_adzuna_retries_then_succeeds(monkeypatch):
    hits = {"n": 0}

    def handler(request):
        hits["n"] += 1
        if hits["n"] == 1:
            return httpx.Response(429)
        if hits["n"] == 2:
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200, json={"count": 1, "results": [
            {"id": 9, "title": "Data Analyst", "company": {"display_name": "Acme"},
             "location": {"display_name": "Bangalore"}, "created": "2026-12-01T00:00:00Z",
             "salary_min": 500000, "salary_max": 700000, "salary_is_predicted": "1"}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    posts, total = jobs_api.adzuna_search("data analyst", "in", "Bangalore", client=client,
                                          sleep=lambda s: None)
    assert hits["n"] == 3 and total == 1
    assert posts[0].salary_is_predicted and posts[0].company == "Acme"


def test_adzuna_gives_up_cleanly():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(503)))
    with pytest.raises(jobs_api.JobsAPIError):
        jobs_api.adzuna_search("x", "in", client=client, sleep=lambda s: None)
    msg = jobs_api.search_jobs.invoke({"name": "search_jobs", "id": "1", "type": "tool_call",
                                       "args": {"what": "x", "country": "zz"}})
    assert msg.content.startswith("ERROR") and msg.artifact == []


def _ok_handler(counter):
    def handler(request):
        counter["n"] += 1
        return httpx.Response(200, json={"count": 1, "results": [{"id": counter["n"], "title": "Analyst"}]})
    return handler


def test_adzuna_disk_cache_makes_reruns_free():
    n = {"n": 0}
    client = httpx.Client(transport=httpx.MockTransport(_ok_handler(n)))
    jobs_api.adzuna_search("analyst", "in", "Pune", client=client)
    jobs_api.adzuna_search("analyst", "in", "Pune", client=client)
    assert n["n"] == 1 and jobs_api.CALLS.network == 1 and jobs_api.CALLS.cached == 1
    jobs_api.adzuna_search("analyst", "in", "Delhi", client=client)  # different query -> real call
    assert n["n"] == 2


def test_adzuna_call_budget_is_enforced():
    n = {"n": 0}
    client = httpx.Client(transport=httpx.MockTransport(_ok_handler(n)))
    jobs_api.CALLS.budget = 1
    jobs_api.adzuna_search("a", "in", client=client)
    with pytest.raises(jobs_api.JobsAPIError, match="budget"):
        jobs_api.adzuna_search("b", "in", client=client)
    assert n["n"] == 1


def test_bad_credentials_stop_after_one_call():
    n = {"n": 0}

    def handler(request):
        n["n"] += 1
        return httpx.Response(401, text="Authorisation failed")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    for what in ("a", "b", "c"):
        with pytest.raises(jobs_api.JobsAPIError):
            jobs_api.adzuna_search(what, "in", client=client, sleep=lambda s: None)
    assert n["n"] == 1


def test_global_call_cap_survives_per_run_resets(isolated_settings):
    object.__setattr__(isolated_settings, "adzuna_global_max_calls", 1)
    n = {"n": 0}
    client = httpx.Client(transport=httpx.MockTransport(_ok_handler(n)))
    jobs_api.CALLS.lifetime_network = 0
    jobs_api.adzuna_search("a", "in", client=client)
    jobs_api.CALLS.network = 0  # a new run resets the per-run counter...
    with pytest.raises(jobs_api.JobsAPIError):  # ...but not the global cap
        jobs_api.adzuna_search("b", "in", client=client)
    assert n["n"] == 1


def test_adzuna_429_stops_after_one_retry_and_skips_later_queries():
    n = {"n": 0}

    def handler(request):
        n["n"] += 1
        return httpx.Response(429)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    jobs_api.CALLS.budget = 6
    with pytest.raises(jobs_api.JobsAPIError, match="429"):
        jobs_api.adzuna_search("x", "us", "Austin", client=client, sleep=lambda s: None)
    assert n["n"] == 2 and jobs_api.CALLS.rate_limited  # one retry, not the whole budget
    with pytest.raises(jobs_api.JobsAPIError, match="already reached"):
        jobs_api.adzuna_search("y", "us", "Austin", client=client, sleep=lambda s: None)
    assert n["n"] == 2
