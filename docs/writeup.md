# Talent Market Scout Agent: write-up

## Architecture

The agent is one LangGraph `StateGraph` over a typed `ScoutState` (`talent_scout/state.py`).
State is grouped by stage: the raw and normalised request; the clarification record
(questions, answers, assumptions, round counter); the search plan, deduplicated posting pool
and retry counter; the per-batch extraction results; the computed statistics; and the brief.
Lists that several nodes add to (`questions_asked`, `search_queries`, `warnings`,
`batch_results`) use an `operator.add` reducer, so nodes return only what is new and the
parallel batch workers can write to the same field safely.

Nodes: `intake → (clarify ↺) → plan → (review_plan) → fetch ⇄ broaden → prepare_analysis →
analyse_batch × N → merge_analysis → write_brief`. The two decisions the brief asks for are
conditional edges: `route_after_intake` (clear or ask) and `route_after_fetch` (enough
relevant postings, broaden, or stop after two retries / when the API is down). Routing
functions only read state, so every decision is visible in the graph and easy to test.

The main design choice is **a split between the LLM and code**. The LLM does what needs
language understanding: interpreting the request, planning title variants, choosing tool
calls, extracting skills from free text, and writing the narrative. Code does everything
numeric: dedupe, relevance, salary normalisation, statistics, and confidence. The brief
writer receives *evidence items* (id, fact, posting count, confidence) and must cite an
evidence id for each insight; code then attaches the count and confidence and drops any
insight that cites evidence that does not exist. This is how every number in the brief
traces back to real postings, and it makes the confidence tags consistent rather than
left to the model's mood.

Tool calling: `search_jobs` is a LangChain `@tool` bound to the model. It returns
`content_and_artifact`: the model sees a one-line summary, while the full postings travel
as the ToolMessage artifact. That keeps hundreds of postings out of the model's context.
I used a single tool-calling turn per fetch rather than a ReAct loop because the
"search more?" decision already lives in the graph (the broaden loop), which keeps it
explicit and bounded.

Analysis uses the `Send` API: postings are split into batches of 50 and each batch is a
parallel `analyse_batch` call; results fan in at `merge_analysis`. Batching starts below the
spec's 200 threshold because smaller batches gave more reliable structured output.

## Human-in-the-loop

`intake` decides whether the request is clear. If not, the graph routes to `clarify`, which
calls `interrupt({"type": "clarify", "questions": [...]})`. The checkpointer (`SqliteSaver` in
the web app, so a paused run survives a restart; `MemorySaver` in the CLI) saves the state and `invoke` returns with the questions. The caller (CLI or web UI)
shows them, then calls `graph.invoke(Command(resume=answers), config)` with the **same
`thread_id`**. LangGraph re-enters `clarify`, `interrupt` now returns the answers, they are
appended to state, and the graph loops back to `intake`, which re-assesses using the Q&A.
Vague answers lead to at most one more round (`max_clarify_rounds = 2`); after that the agent
continues with its best interpretation and lists the assumptions in the run notes, instead of
trapping the user in a loop. An optional second pause (`review_plan`) lets the user approve or
edit the search plan before any API calls. User preferences (currency, last country) are kept
in a LangGraph Store (`SqliteStore`) and used to fill gaps in later runs.

## Failure modes (honest)

- **Relevance relies on the model.** The LLM screens every posting as relevant, adjacent or
  off-target. On 319 labelled postings it is right 95% of the time (precision 95%, recall 98%),
  against 84% for the old title-keyword match, which kept every "Business Analyst" in a
  data-analyst search. The labels were drafted by Claude, and the prompt was refined on the same
  postings, so the figure is optimistic. The keyword match still decides whether to broaden.
- **Salary bands from thin data.** Disclosure is often low. Bands from fewer than 5 salaries are
  withheld, and Low-confidence bands are marked indicative only, but even a Medium band may not
  represent the whole market.
- **Salary normalisation guesses.** If an ad does not state the pay period, it is inferred
  from magnitude. Day rates and monthly salaries can be misread, and conversions use fixed FX
  rates. Disclosure is often low (and Adzuna's predicted salaries are excluded), so salary
  insights are often Medium/Low.
- **Skills from truncated text.** Adzuna returns ~500 characters of each description, so
  skills mentioned later are missed and counts are lower bounds.
- **Hiring outlook is a judgement.** Adzuna shows demand, not candidate supply, and no free
  source covers supply. The outlook uses demand plus ad age (ads still open after 21+ days) as a
  fill-difficulty proxy, and every brief says supply is not measured. It can be wrong for roles
  where supply is the real constraint.
- **Model text is checked for numbers only.** Every number the model writes must match the
  evidence, or the text is replaced by the computed fact. Wording without numbers is not checked.
- **Clarification depends on the model.** The model sometimes asks about things it could
  default (seniority) or accepts a broad region without asking. Code catches missing role and
  unsupported country, but not every judgement call.
- **Free-tier disk is temporary.** Paused web runs survive a process restart, but Render's
  free tier wipes the disk on redeploy or sleep.

## What's next

1. Grow the relevance benchmark with person-reviewed labels and a held-out set, and use the
   model's verdicts (not only title keywords) to decide when to broaden.
2. Fetch full descriptions (or a second source) for better skill coverage.
3. A hosted Postgres checkpointer, so paused runs survive redeploys too.
4. A real supply source (e.g. LinkedIn Talent Insights or a resume database) behind the
   outlook, and trends over time by comparing runs.
5. An evaluation set of requests with expected clarifications and sanity bounds on outputs,
   run in CI against recorded API responses.
