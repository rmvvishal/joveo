"""Minimal web UI that handles the human-in-the-loop pauses.

    uvicorn talent_scout.web:app --reload     # then open http://localhost:8000

POST /api/runs                 {"request": "...", "review_plan": false} -> step
POST /api/runs/{thread}/resume {"value": <answers | true | {plan edits}>} -> step
A step is either {"status": "needs_input", "interrupt": {...}} or
{"status": "done", "brief": {...}, "markdown": "..."}.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from langgraph.types import Command
from pydantic import BaseModel

from .cli import make_store
from .graph import build_graph
from .runner import pending_interrupt
from .state import initial_state

app = FastAPI(title="Talent Market Scout")
GRAPH = build_graph(store=make_store())  # one MemorySaver: paused runs live in this process
INDEX = (Path(__file__).parent / "static" / "index.html").read_text(encoding="utf-8")


class StartBody(BaseModel):
    request: str
    review_plan: bool = False
    user_id: str = "web"


class ResumeBody(BaseModel):
    value: Any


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


@app.post("/api/runs")
def start(body: StartBody) -> dict:
    if not body.request.strip():
        raise HTTPException(400, "Empty request")
    thread_id = str(uuid.uuid4())
    cfg = {"configurable": {"thread_id": thread_id}}
    try:
        result = GRAPH.invoke(initial_state(body.request, body.user_id, body.review_plan), cfg)
    except Exception as e:
        raise HTTPException(502, f"Run failed: {type(e).__name__}: {e}")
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
        raise HTTPException(502, f"Run failed: {type(e).__name__}: {e}")
    return _step(thread_id, result)
