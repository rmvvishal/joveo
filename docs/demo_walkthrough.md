# Demo walkthrough script (2-3 minutes)

Record your screen with Loom or OBS, then upload unlisted. Suggested flow and talking points:

## 0:00-0:20 What it is
- "This is a Talent Market Scout Agent. It turns a hiring request into a market brief:
  demand, pay, skills and a hiring outlook, all from live Adzuna postings."
- Show the README diagram.

## 0:20-1:00 The graph and state
- Open `talent_scout/graph.py`: walk the nodes top to bottom.
- Point at the two conditional edges: `route_after_intake` (clarify or not) and
  `route_after_fetch` (enough postings, broaden, max 2 retries).
- Open `state.py`: "typed state grouped by stage; append-only fields use a reducer so the
  parallel batch workers can write to the same list."

## 1:00-1:40 Human in the loop (live)
- Run `python -m talent_scout "Engineer, Texas"` (or the web UI).
- When it pauses: "`clarify` called `interrupt()`; the checkpointer saved the state; we resume
  with `Command(resume=answers)` on the same thread id." Show `nodes.clarify`.
- Answer: software / Austin. Show the brief.

## 1:40-2:20 Tool calling, analysis and trust
- `jobs_api.search_jobs`: an `@tool` bound to the model; the model picks the queries; full
  postings come back as the tool artifact, not into the prompt.
- `dispatch_batches`: `Send` fans out batches of 50 in parallel.
- Key design decision: numbers come from code (`processing.py`); the LLM writes the
  narrative and must cite evidence ids; confidence tags are set by code. Show an insight row
  and its posting count, then the run notes.

## 2:20-2:50 Robustness and limits
- Show the edge-case table in the README and `pytest -q` passing (offline fakes).
- One honest limitation: relevance is a title keyword match; salary period is sometimes inferred.

## Live interview prep
- Be ready to run any role/location: `python -m talent_scout "<role>, <city>" -v`.
- If a country isn't covered by Adzuna, the agent will ask for a supported one.
