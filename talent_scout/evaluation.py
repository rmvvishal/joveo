"""Measure the relevance screen against hand labels: ``python -m talent_scout.evaluation``.

``eval/relevance_labels.csv`` holds a hand label for every posting in the two sample runs
(319 postings), judged from title and employer. The model's verdicts come from each sample's
``postings.csv``; "adjacent" and "off_target" both count as "not relevant". The title-keyword
check the agent used before the model screen is scored on the same labels as a baseline.
Runs offline: no API calls.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

from .processing import is_relevant
from .schemas import Posting

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = {  # label-file sample name -> (sample folder, title keywords used by the baseline)
    "bangalore_data_analyst": ("1_clear_data_analyst_bangalore", ["analyst"]),
    "austin_software_engineer": ("2_ambiguous_engineer_texas",
                                 ["software", "developer", "full stack", "full-stack", "fullstack"]),
}


def _scores(pairs: list[tuple[bool, bool]]) -> dict:
    """pairs = (predicted relevant, labelled relevant)."""
    tp = sum(p and t for p, t in pairs)
    fp = sum(p and not t for p, t in pairs)
    fn = sum(t and not p for p, t in pairs)
    tn = sum(not p and not t for p, t in pairs)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(pairs), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 3), "recall": round(rec, 3),
            "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
            "accuracy": round((tp + tn) / len(pairs), 3) if pairs else 0.0}


def evaluate(labels_path: Path = ROOT / "eval" / "relevance_labels.csv",
             samples_dir: Path = ROOT / "samples", skip_borderline: bool = False) -> dict:
    labels = list(csv.DictReader(open(labels_path, encoding="utf-8")))
    results: dict = {}
    for name, (folder, keywords) in SAMPLES.items():
        model = {r["posting_id"]: r["relevance"] for r in
                 csv.DictReader(open(samples_dir / folder / "postings.csv", encoding="utf-8"))}
        rows = [r for r in labels if r["sample"] == name and r["posting_id"] in model
                and not (skip_borderline and r["borderline"] == "yes")]
        truth = [r["label"] == "relevant" for r in rows]
        llm = [model[r["posting_id"]] == "relevant" for r in rows]
        kw = [is_relevant(Posting(id=r["posting_id"], title=r["title"], company=r["company"]), keywords)
              for r in rows]
        results[name] = {"model": _scores(list(zip(llm, truth))), "keywords": _scores(list(zip(kw, truth)))}
    for method in ("model", "keywords"):
        pairs: list = []
        for name in SAMPLES:
            s = results[name][method]
            pairs += [(True, True)] * s["tp"] + [(True, False)] * s["fp"] + \
                     [(False, True)] * s["fn"] + [(False, False)] * s["tn"]
        results.setdefault("overall", {})[method] = _scores(pairs)
    return results


def to_markdown(results: dict) -> str:
    lines = ["| Sample | Method | Postings | Precision | Recall | F1 | Accuracy |", "|---|---|---|---|---|---|---|"]
    for name, by in results.items():
        for method in ("model", "keywords"):
            s = by[method]
            lines.append(f"| {name} | {'LLM screen' if method == 'model' else 'title keywords'} | {s['n']} | "
                         f"{s['precision']:.0%} | {s['recall']:.0%} | {s['f1']:.2f} | {s['accuracy']:.0%} |")
    return "\n".join(lines)


if __name__ == "__main__":
    strict = "--skip-borderline" in sys.argv
    print(to_markdown(evaluate(skip_borderline=strict)))
