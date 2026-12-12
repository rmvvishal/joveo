"""Every number the model writes must come from the evidence."""

from talent_scout import build_graph
from talent_scout.claims import numbers_in, unsupported
from talent_scout.state import initial_state


def test_numbers_are_parsed_with_shorthand():
    assert numbers_in("USD 165k, 1,234 ads, 53.7%") == [165000, 1234, 53.7]


def test_rounding_is_tolerated_but_invented_numbers_are_not():
    allowed = numbers_in("65 of 121 postings (53.7%); median USD 126,225")
    assert unsupported("54% of ads, about USD 126,200", allowed) == []
    assert unsupported("70% of ads", allowed) == ["70"]


def test_brief_numbers_not_in_evidence_are_repaired(fake_llm, fake_jobs):
    fake_llm(clear=True, bad_numbers=True)
    fake_jobs(per_call=60)
    result = build_graph().invoke(initial_state("Data Analyst, Bangalore"),
                                  {"configurable": {"thread_id": "claims"}})
    brief, stats = result["brief"], result["stats"]
    volume = next(e for e in stats.evidence if e.id == "volume")
    ins = next(i for i in brief.insights if i.evidence_id == "volume")
    assert "999" not in ins.statement and ins.statement == volume.fact
    assert "40%" not in brief.summary
    assert brief.run_notes.claims_repaired == 2 and brief.run_notes.claims_checked >= 5
    assert any("not in the evidence" in w for w in brief.run_notes.warnings)
