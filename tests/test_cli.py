"""CLI writes the brief, transcript and postings.csv audit trail; --replay reuses recorded searches."""

import csv
import json

from talent_scout import cli


def test_cli_outputs_and_replay(fake_llm, fake_jobs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_llm(clear=False)
    calls = fake_jobs(per_call=60)
    out = tmp_path / "run1"
    assert cli.main(["Engineer, Texas", "--answers", "Software", "Austin", "--out", str(out)]) == 0
    for f in ("brief.json", "brief.md", "transcript.md", "postings.csv"):
        assert (out / f).exists()
    rows = list(csv.DictReader((out / "postings.csv").open(encoding="utf-8")))
    assert len(rows) == 60 and rows[0]["relevance"] == "relevant" and "volume" in rows[0]["evidence_ids"]
    brief = json.loads((out / "brief.json").read_text())
    assert "Software" in (out / "transcript.md").read_text()

    # Replay: the real client serves these from the disk cache; here a recorder stands in for it.
    from talent_scout import jobs_api
    from tests.conftest import make_postings
    calls.clear()
    monkeypatch.setattr(jobs_api, "_SEARCH_IMPL",
                        lambda **k: calls.append((k["what"], k["where"], k["max_days_old"])) or (make_postings(60), 60))
    out2 = tmp_path / "run2"
    assert cli.main(["Engineer, Texas", "--answers", "Software", "Austin", "--out", str(out2),
                     "--replay", str(out / "brief.json")]) == 0
    recorded = [q.split(" | ")[0] for q in brief["run_notes"]["search_queries"]]
    assert [c[0] for c in calls] == recorded
    notes = json.loads((out2 / "brief.json").read_text())["run_notes"]
    assert any("Replayed" in w for w in notes["warnings"])
