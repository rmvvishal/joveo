"""The relevance benchmark runs offline on the committed labels and sample audit trails."""

from talent_scout.evaluation import evaluate, to_markdown


def test_relevance_benchmark_covers_every_labelled_posting():
    r = evaluate()
    assert r["overall"]["model"]["n"] == 319
    for method in ("model", "keywords"):
        s = r["overall"][method]
        assert s["tp"] + s["fp"] + s["fn"] + s["tn"] == s["n"]
    assert "LLM screen" in to_markdown(r)
