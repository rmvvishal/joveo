"""Minimal web UI that handles the human-in-the-loop pauses.

    uvicorn talent_scout.web:app --reload     # then open http://localhost:8000

POST /api/runs                 {"request": "...", "review_plan": false} -> step
POST /api/runs/{thread}/resume {"value": <answers | true | {plan edits}>} -> step
GET  /api/samples              list of pre-generated sample runs
GET  /api/samples/{name}       a sample run (no API calls)
GET  /api/status               demo quota status
A step is either {"status": "needs_input", "interrupt": {...}} or
{"status": "done", "brief": {...}, "markdown": "..."}.

Public demo safeguards (set via env, off by default): DEMO_DAILY_RUNS caps live
runs per day across all visitors, DEMO_IP_COOLDOWN_SECONDS spaces runs per
visitor, ADZUNA_GLOBAL_MAX_CALLS caps real Adzuna calls for the process.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import date
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from langgraph.types import Command
from pydantic import BaseModel

from . import jobs_api, llm
from .cli import make_store
from .config import SETTINGS
from .graph import build_graph, sqlite_checkpointer
from .runner import pending_interrupt
from .state import initial_state

log = logging.getLogger(__name__)

app = FastAPI(title="Talent Market Scout")
# Paused runs are checkpointed to SQLite, so a resume still works after a server restart.
GRAPH = build_graph(checkpointer=sqlite_checkpointer(SETTINGS.checkpoint_db), store=make_store())
INDEX = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")
SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


class StartBody(BaseModel):
    request: str
    review_plan: bool = False
    user_id: str = "web"


class ResumeBody(BaseModel):
    value: Any


# ---------------------------------------------------------------------------
# Demo guard
# ---------------------------------------------------------------------------
class DemoGuard:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.day = date.today()
        self.runs_today = 0
        self.last_run_by_ip: dict[str, float] = {}

    def check_and_count(self, ip: str) -> None:
        with self.lock:
            if date.today() != self.day:
                self.day, self.runs_today = date.today(), 0
            if SETTINGS.demo_daily_runs and self.runs_today >= SETTINGS.demo_daily_runs:
                raise HTTPException(429, "The live demo has reached today's run limit. "
                                         "The sample runs below show full results.")
            if not jobs_api.CALLS.global_quota_left():
                raise HTTPException(429, "The live demo's job-search quota is used up. "
                                         "The sample runs below show full results.")
            wait = SETTINGS.demo_ip_cooldown_s - (time.time() - self.last_run_by_ip.get(ip, 0))
            if SETTINGS.demo_ip_cooldown_s and wait > 0:
                raise HTTPException(429, f"Please wait {int(wait) + 1} seconds before starting another run.")
            self.runs_today += 1
            self.last_run_by_ip[ip] = time.time()

    def status(self) -> dict:
        cap = SETTINGS.adzuna_global_max_calls
        return {
            "live_runs_today": self.runs_today,
            "daily_run_limit": SETTINGS.demo_daily_runs or None,
            "search_calls_left": (cap - jobs_api.CALLS.lifetime_network) if cap else None,
            "live_available": (not SETTINGS.demo_daily_runs or self.runs_today < SETTINGS.demo_daily_runs)
                              and jobs_api.CALLS.global_quota_left(),
        }


GUARD = DemoGuard()


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
def _step(thread_id: str, result: dict) -> dict:
    payload = pending_interrupt(result)
    if payload is not None:
        return {"thread_id": thread_id, "status": "needs_input", "interrupt": payload}
    state = GRAPH.get_state({"configurable": {"thread_id": thread_id}}).values
    if "brief" not in state:
        raise HTTPException(500, "Run ended without a brief")
    return {"thread_id": thread_id, "status": "done", "brief": state["brief"].model_dump(),
            "markdown": state["brief_markdown"]}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX


@app.get("/api/status")
def status() -> dict:
    return GUARD.status()


@app.get("/api/samples")
def samples() -> list[dict]:
    out = []
    for d in sorted(p for p in SAMPLES_DIR.glob("*") if (p / "brief.json").exists()):
        brief = json.loads((d / "brief.json").read_text(encoding="utf-8"))
        out.append({"name": d.name, "label": f"{brief['role']}, {brief['location']}",
                    "asked_questions": bool(brief["run_notes"]["questions_asked"])})
    return out


@app.get("/api/samples/{name}")
def sample(name: str) -> dict:
    d = SAMPLES_DIR / name
    if "/" in name or ".." in name or not (d / "brief.json").exists():
        raise HTTPException(404, "No such sample")
    return {"status": "done", "thread_id": None, "sample": True,
            "brief": json.loads((d / "brief.json").read_text(encoding="utf-8")),
            "markdown": (d / "brief.md").read_text(encoding="utf-8"),
            "transcript": (d / "transcript.md").read_text(encoding="utf-8")}


@app.post("/api/runs")
def start(body: StartBody, request: Request) -> dict:
    if not body.request.strip() or len(body.request) > 300:
        raise HTTPException(400, "Please enter a short hiring request, e.g. 'Data Analyst, Bangalore'.")
    GUARD.check_and_count(_client_ip(request))
    thread_id = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": thread_id}}
    try:
        result = GRAPH.invoke(initial_state(body.request, body.user_id, body.review_plan), cfg)
    except Exception as e:
        raise _run_failed(e)
    return _step(thread_id, result)


@app.post("/api/runs/{thread_id}/resume")
def resume(thread_id: str, body: ResumeBody) -> dict:
    cfg = {"configurable": {"thread_id": thread_id}}
    snap = GRAPH.get_state(cfg)
    if not snap.next:
        raise HTTPException(404, "No paused run with this id")
    try:
        result = GRAPH.invoke(Command(resume=body.value), cfg)
    except Exception as e:
        raise _run_failed(e)
    return _step(thread_id, result)


def _run_failed(e: Exception) -> HTTPException:
    log.exception("run failed")
    if llm.is_quota_error(e):
        return HTTPException(503, "The AI model's free daily quota is used up, so a live run can't finish "
                                  "right now. Please try again later, or open one of the recorded sample "
                                  "runs, which show complete results.")
    return HTTPException(502, f"The run failed ({type(e).__name__}). Please try again, or open one of "
                              "the recorded sample runs.")
