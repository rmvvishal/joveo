"""Drive a run through its pauses. Shared by the CLI, the web UI and scripts."""

from __future__ import annotations

import uuid
from typing import Any, Callable, Optional

from langgraph.types import Command

from .state import initial_state

AnswerFn = Callable[[dict], Any]  # gets the interrupt payload, returns the resume value


def pending_interrupt(result: dict) -> Optional[dict]:
    intr = result.get("__interrupt__") if isinstance(result, dict) else None
    return intr[0].value if intr else None


def run_scout(graph, request: str, answer: AnswerFn, *, thread_id: Optional[str] = None,
              user_id: str = "default", review_plan: bool = False, max_pauses: int = 6,
              replay_queries: Optional[list[str]] = None) -> dict:
    """Run until the brief is ready. Each pause calls ``answer(payload)`` and resumes
    the same thread with ``Command(resume=...)``."""
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    state = initial_state(request, user_id, review_plan)
    if replay_queries:
        state["replay_queries"] = replay_queries
    result = graph.invoke(state, config)
    for _ in range(max_pauses):
        payload = pending_interrupt(result)
        if payload is None:
            break
        result = graph.invoke(Command(resume=answer(payload)), config)
    return graph.get_state(config).values
