"""The LangGraph StateGraph.

    START -> intake --(clear?)--> plan --(review?)--> fetch --(enough?)--> prepare_analysis
               ^   \\--no--> clarify [interrupt]         ^ \\--too few--> broaden (<=2x)
               |________________|            review_plan [interrupt]
    prepare_analysis --Send per batch--> analyse_batch (parallel) --> merge_analysis
    merge_analysis -> write_brief -> END
"""

from __future__ import annotations

import sqlite3

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from . import nodes, schemas
from .state import ScoutState


# Our Pydantic models are stored in checkpoints; allow-list them for safe deserialisation.
_SERDE = JsonPlusSerializer(allowed_msgpack_modules=[
    (schemas.__name__, name) for name, obj in vars(schemas).items()
    if isinstance(obj, type) and issubclass(obj, schemas.BaseModel) and obj.__module__ == schemas.__name__])


def sqlite_checkpointer(path: str) -> SqliteSaver:
    """Checkpoints on disk: a paused run can be resumed after the process restarts."""
    conn = sqlite3.connect(path, check_same_thread=False)  # FastAPI serves requests from a thread pool
    return SqliteSaver(conn, serde=_SERDE)


def build_graph(checkpointer=None, store=None):
    """Compile the graph. MemorySaver keeps paused runs resumable on the same
    thread_id; the Store holds long-term user preferences."""
    g = StateGraph(ScoutState)
    g.add_node("intake", nodes.intake)
    g.add_node("clarify", nodes.clarify)
    g.add_node("plan", nodes.plan)
    g.add_node("review_plan", nodes.review_plan)
    g.add_node("fetch", nodes.fetch)
    g.add_node("broaden", nodes.broaden)
    g.add_node("prepare_analysis", nodes.prepare_analysis)
    g.add_node("analyse_batch", nodes.analyse_batch)
    g.add_node("merge_analysis", nodes.merge_analysis)
    g.add_node("write_brief", nodes.write_brief)

    g.add_edge(START, "intake")
    # Decision 1: is the request clear? If not, pause and ask, then re-assess.
    g.add_conditional_edges("intake", nodes.route_after_intake, ["clarify", "plan"])
    g.add_edge("clarify", "intake")
    g.add_conditional_edges("plan", nodes.route_after_plan, ["review_plan", "fetch"])
    g.add_edge("review_plan", "fetch")
    # Decision 2: enough relevant postings? If not, broaden and fetch again (max 2x).
    g.add_conditional_edges("fetch", nodes.route_after_fetch, ["broaden", "prepare_analysis"])
    g.add_edge("broaden", "fetch")
    # Fan-out: one analyse_batch per batch via Send, fan-in at merge_analysis.
    g.add_conditional_edges("prepare_analysis", nodes.dispatch_batches, ["analyse_batch", "merge_analysis"])
    g.add_edge("analyse_batch", "merge_analysis")
    g.add_edge("merge_analysis", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver(serde=_SERDE), store=store or InMemoryStore())
