"""The web UI handles the pause: start -> questions -> resume -> brief."""

from fastapi.testclient import TestClient


def test_web_pause_and_resume(fake_llm, fake_jobs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # keep the memory DB out of the repo
    fake_llm(clear=False)
    fake_jobs(per_call=60)
    from talent_scout.web import app
    c = TestClient(app)
    assert "Talent Market Scout" in c.get("/").text
    r = c.post("/api/runs", json={"request": "Engineer, Texas"}).json()
    assert r["status"] == "needs_input" and r["interrupt"]["type"] == "clarify"
    r = c.post(f"/api/runs/{r['thread_id']}/resume", json={"value": ["Software", "Austin"]}).json()
    assert r["status"] == "done" and r["brief"]["run_notes"]["answers_given"] == ["Software", "Austin"]
    assert c.post("/api/runs/unknown/resume", json={"value": 1}).status_code == 404


def test_web_samples_and_demo_limits(fake_llm, fake_jobs, tmp_path, monkeypatch, isolated_settings):
    monkeypatch.chdir(tmp_path)
    fake_llm(clear=True)
    fake_jobs(per_call=60)
    from talent_scout import web
    c = TestClient(web.app)
    samples = c.get("/api/samples").json()
    assert len(samples) == 2
    s = c.get(f"/api/samples/{samples[0]['name']}").json()
    assert s["status"] == "done" and "# Talent Market Brief" in s["markdown"]
    assert c.get("/api/samples/..%2F..%2Fetc").status_code == 404

    object.__setattr__(isolated_settings, "demo_daily_runs", 1)
    web.GUARD.runs_today = 0
    assert c.post("/api/runs", json={"request": "Data Analyst, Bangalore"}).json()["status"] == "done"
    r = c.post("/api/runs", json={"request": "Data Analyst, Bangalore"})
    assert r.status_code == 429 and "limit" in r.json()["detail"]


def test_web_reports_llm_quota_errors_plainly(fake_llm, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from talent_scout import llm, web

    def quota(*a, **k):
        raise RuntimeError("Error calling model (RESOURCE_EXHAUSTED): 429 You exceeded your current quota")
    monkeypatch.setattr(llm, "structured", quota)
    web.GUARD.runs_today = 0
    r = TestClient(web.app).post("/api/runs", json={"request": "Data Analyst, Bangalore"})
    assert r.status_code == 503 and "quota" in r.json()["detail"] and "sample" in r.json()["detail"]
    assert "RESOURCE_EXHAUSTED" not in r.json()["detail"]
