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
