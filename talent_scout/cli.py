"""Command-line interface.

    python -m talent_scout "Data Analyst, Bangalore"
    python -m talent_scout "Engineer, Texas" --out samples/engineer_texas
    python -m talent_scout "Engineer, Texas" --answers "Software engineer" "Austin"   # non-interactive
    python -m talent_scout "Nurse, Leeds" --review-plan
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import sys
from pathlib import Path

from langgraph.store.sqlite import SqliteStore

from .config import SETTINGS
from .graph import build_graph
from .runner import run_scout

MEMORY_DB = Path(".scout_memory.db")


def make_store():
    """Long-term memory that survives between CLI runs (user preferences)."""
    store = SqliteStore(sqlite3.connect(MEMORY_DB, check_same_thread=False, isolation_level=None))
    store.setup()
    return store


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Talent Market Scout Agent")
    ap.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore"')
    ap.add_argument("--out", help="Folder to write brief.json, brief.md and transcript.md")
    ap.add_argument("--answers", nargs="*", help="Pre-supplied answers to clarifying questions "
                    "(in order); prompts interactively when omitted")
    ap.add_argument("--review-plan", action="store_true", help="Pause to approve the search plan")
    ap.add_argument("--user", default="default", help="User id for remembered preferences")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    transcript = [f"# Run transcript\n\n**Request:** {args.request}\n"]
    scripted = list(args.answers or [])

    def answer(payload: dict):
        if payload["type"] == "clarify":
            print("\nThe agent needs a bit more detail:")
            answers = []
            for q in payload["questions"]:
                print(f"  ? {q}")
                if args.answers is not None:  # non-interactive: never block on input()
                    a = scripted.pop(0) if scripted else "no preference"
                else:
                    a = input("    > ").strip()
                if args.answers is not None:
                    print(f"    > {a}")
                answers.append(a)
                transcript.append(f"**Agent asked:** {q}  \n**User answered:** {a}\n")
            return answers
        if payload["type"] == "review_plan":
            print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
            a = input("Approve? [Enter = yes, or JSON with edits] > ").strip()
            transcript.append(f"**Plan proposed:** `{json.dumps(payload['plan'])}`  \n**User:** {a or 'approved'}\n")
            try:
                return json.loads(a) if a else True
            except json.JSONDecodeError:
                return True
        return None

    graph = build_graph(store=make_store())
    print(f"Scouting: {args.request} ...")
    state = run_scout(graph, args.request, answer, user_id=args.user, review_plan=args.review_plan)
    brief = state.get("brief")
    if not brief:
        print("The run did not produce a brief.", file=sys.stderr)
        return 1
    print("\n" + state["brief_markdown"])
    print(f"Adzuna API calls this run: {state.get('api_calls', 0)} "
          f"(limit {SETTINGS.adzuna_max_calls}; {state.get('api_cache_hits', 0)} pages served from cache)")
    if len(transcript) == 1:
        transcript.append("No clarifying questions: the request was clear, so the agent went straight through.\n")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (out / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")
        (out / "transcript.md").write_text("\n".join(transcript), encoding="utf-8")
        print(f"Saved to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
