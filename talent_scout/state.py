"""The graph state. Every node reads from and writes partial updates to this.

Fields that several nodes append to use an ``operator.add`` reducer, so a node
returns only the new items and LangGraph concatenates them. Everything else
is last-write-wins.
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from .schemas import HiringRequest, MarketBrief, MarketStats, Posting, PostingSkills, SearchPlan


class ScoutState(TypedDict, total=False):
    # --- input -------------------------------------------------------------
    raw_request: str                      # the user's words, unchanged
    user_id: str                          # key for long-term preferences

    # --- intake / clarify (Steps 1-2) -------------------------------------
    request: HiringRequest                # normalised request (role, location, ...)
    is_clear: bool                        # intake's routing decision
    pending_questions: list[str]          # questions to show at the pause
    clarify_rounds: int                   # how many times we have paused
    questions_asked: Annotated[list[str], operator.add]
    answers_given: Annotated[list[str], operator.add]
    assumptions: Annotated[list[str], operator.add]

    # --- plan / fetch (Step 3) --------------------------------------------
    plan: SearchPlan
    review_plan_enabled: bool             # input flag: pause for plan approval?
    plan_approved: bool                   # set by the optional plan-review pause
    postings: list[Posting]               # deduplicated, accumulated across fetches
    relevant_count: int
    search_queries: Annotated[list[str], operator.add]
    broaden_attempts: int
    fetch_failed: bool                    # every API call in the last fetch errored
    replay_queries: list[str]             # CLI --replay: re-run a past run's searches from cache
    api_calls: int                        # real Adzuna HTTP calls this run (budgeted)
    api_cache_hits: int                   # pages served from the disk cache
    budget_exhausted: bool                # no API calls left this run

    # --- analysis (Step 4) ------------------------------------------------
    batch_results: Annotated[list[PostingSkills], operator.add]  # fan-in from Send
    stats: MarketStats

    # --- output (Step 5) --------------------------------------------------
    brief: MarketBrief
    brief_markdown: str

    # --- diagnostics ------------------------------------------------------
    warnings: Annotated[list[str], operator.add]


class BatchInput(TypedDict):
    """Private state sent to each parallel ``analyse_batch`` worker via Send."""

    batch_index: int
    postings: list[Posting]
    role: str


def initial_state(raw_request: str, user_id: str = "default", review_plan: bool = False) -> ScoutState:
    return ScoutState(raw_request=raw_request, user_id=user_id, review_plan_enabled=review_plan,
                      clarify_rounds=0, broaden_attempts=0, postings=[], api_calls=0,
                      api_cache_hits=0)
