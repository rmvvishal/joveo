# Talent Market Scout Agent

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring
request such as *"Data Analyst, Bangalore"* into an evidence-backed talent market brief:
how many jobs are open, what they pay, which skills employers want, and how hard the role
will be to hire. It asks clarifying questions when the request is ambiguous, fetches real
postings from the [Adzuna](https://developer.adzuna.com) jobs API through tool calling, and
writes a structured brief (JSON + Markdown) in which every number is computed from those postings.

```
python -m talent_scout "Engineer, Texas"

The agent needs a bit more detail:
  ? Which kind of engineer: software, civil, mechanical, or something else?
    > software
  ? All of Texas, or one city such as Austin, Dallas or Houston?
    > Austin
... # Talent Market Brief: Software Engineer, Austin
```

## How it works

```mermaid
graph TD
  START([start]) --> intake
  intake -- clear --> plan
  intake -- ambiguous --> clarify["clarify ⏸ interrupt()"]
  clarify -- "Command(resume=answers)" --> intake
  plan -- review on --> review_plan["review_plan ⏸ interrupt()"]
  plan -- review off --> fetch
  review_plan --> fetch
  fetch -- enough postings --> prepare_analysis
  fetch -- "too few (≤2 retries)" --> broaden
  broaden --> fetch
  prepare_analysis -. "Send() per batch" .-> analyse_batch
  analyse_batch --> merge_analysis
  merge_analysis --> write_brief --> END([end])
```

| Node | What it does |
|---|---|
| `intake` | LLM normalises the request into a `HiringRequest` (role, location, country, seniority, work mode, currency) and decides `is_clear`. Code double-checks role and country. |
| `clarify` | **Pause.** `interrupt()` shows 1-3 questions; the run is checkpointed and resumes with `Command(resume=answers)` on the same `thread_id`. Loops back to `intake` (max 2 rounds; after that it continues with recorded assumptions). |
| `plan` | LLM drafts a `SearchPlan`: title variants, relevance keywords, date range, target count. |
| `review_plan` | Optional second pause: approve or edit the plan (`--review-plan`). |
| `fetch` | The model, with the `search_jobs` `@tool` bound, decides which searches to run (titles, pages) within an API call budget. Results are deduplicated by Adzuna id and by title+company+location. |
| `broaden` | If relevant postings < `MIN_POSTINGS`: attempt 1 widens the date range and adds adjacent titles, attempt 2 widens to the whole country. At most twice, then continue and say so. |
| `prepare_analysis` → `analyse_batch` | The posting pool (title-keyword matches first, then the rest) is split into batches of `BATCH_SIZE` (50) and analysed **in parallel** with LangGraph's `Send` API. For each posting the LLM judges relevance to the target role (relevant / adjacent / off-target), extracts canonical skills, and notes any stated pay period. |
| `merge_analysis` | Keeps only postings the model judged relevant (title-keyword fallback for any it couldn't classify). Plain Python computes all statistics: volume, recency, top employers, salary median and middle 50%, pay disclosure, skill counts (once per posting, with variants such as Postgres/PostgreSQL merged). Each fact becomes an *evidence item* with a posting count and confidence. |
| `write_brief` | LLM writes a `BriefDraft` (Pydantic structured output) that must cite evidence ids. Code then checks every number in the model's text against the evidence (`claims.py`), replaces any text with an unsupported number by the computed fact, attaches the numbers and confidence tags, drops anything that cites unknown evidence, and renders Markdown. |

**Why numbers are computed in code, not by the LLM:** the brief must be traceable. The LLM
only chooses which evidence to highlight and how to phrase it; posting counts, salary figures
and confidence levels come from `processing.py`.

**Confidence rules** (set in code, stated in every brief): High ≥ 30 postings behind the fact,
Medium 10-29, Low < 10. For a skill, that is the number of postings that mention it. A salary
figure is downgraded one level when disclosed pay covers under 40% of relevant postings.

**Salary band rules:** fewer than 5 disclosed salaries → no band is suggested (`withheld`);
Low confidence → the band is marked *indicative only, validate before sharing*; otherwise it is
`recommended`.

**Audit trail:** every insight in `brief.json` lists the posting ids behind it plus up to 3
example postings with links, and `--out` also writes `postings.csv`: every fetched posting with
the model's relevance verdict, its skills, its salary fields and the evidence items that count it.
Any number in the brief can be re-derived from that file.

**Number checks:** the model is told to use only evidence numbers, and code verifies it. Every
number in each insight must match a number in the evidence item it cites (allowing for
rounding and "165k"-style shorthand); the summary, outlook reason, salary and title rationales
may use any evidence. A text that fails is replaced by the computed fact, and the run notes say
how many texts were checked and replaced (both samples: 10 and 11 checked, 0 replaced).
Judgements without numbers ("demand is high") cannot be checked this way.

**Hiring outlook basis:** posting data shows employer demand, not candidate supply. The brief
uses demand signals plus how long ads stay open (`ad_age`: share of ads first posted 21+ days
ago and still listed), the closest proxy for fill difficulty in posting data, and states in
every brief that supply is not measured. No free API offers candidate supply; a CSM should check
a source such as LinkedIn Talent Insights or a job board's resume database before calling talent scarce.

**Relevance benchmark:** `eval/relevance_labels.csv` labels all 319 postings in the two samples
as relevant or not, judged from title and employer (31 are marked borderline). The labels
were drafted by Claude and should be spot-checked by a person. `python -m talent_scout.evaluation` scores the LLM screen
against them and, as a baseline, the title-keyword match the agent used before the screen (offline, no API calls):

| Sample | Method | Postings | Precision | Recall | Accuracy |
|---|---|---|---|---|---|
| Data Analyst, Bangalore | LLM screen | 134 | 80% | 91% | 90% |
| Data Analyst, Bangalore | title keywords | 134 | 58% | 100% | 75% |
| Software Engineer, Austin | LLM screen | 185 | 99% | 99% | 99% |
| Software Engineer, Austin | title keywords | 185 | 90% | 100% | 90% |
| **All** | **LLM screen** | 319 | **95%** | **98%** | **95%** |
| All | title keywords | 319 | 80% | 100% | 84% |

Leaving out the borderline postings, the LLM screen scores 99% precision and 100% recall (288 postings).
Most remaining disagreements are borderline titles such as Power BI Developer or Data Science Analyst.
Caveat: the screening prompt's examples (managers are adjacent, AI-trainer gigs are off-target)
were added after looking at these same postings, so the numbers are optimistic; a held-out set is the next step.

### Requirement checklist

| Requirement | Where |
|---|---|
| `StateGraph` with typed state | `talent_scout/state.py` (`ScoutState`, field-by-field comments), `graph.py` |
| Pause with `interrupt()`, resume with `Command(resume=...)` | `nodes.clarify`, `runner.run_scout`, `web.py` |
| Checkpointer | `SqliteSaver` for the web app (`graph.sqlite_checkpointer`, paused runs survive a restart), `MemorySaver` for the CLI |
| Conditional edges for both decisions | `route_after_intake`, `route_after_fetch` |
| Jobs API as a `@tool` bound to the model | `jobs_api.search_jobs`, `nodes.fetch` (`bind_tools`) |
| Structured output via Pydantic | `schemas.py`, `llm.structured` (`with_structured_output`) |
| Good to have: web UI handling the pause | `web.py` + `static/index.html` |
| Good to have: second pause to approve/edit the plan | `nodes.review_plan` |
| Good to have: parallel batches with `Send` | `nodes.dispatch_batches` |
| Good to have: retries + fallback model | `llm.structured` (`with_retry`, `with_fallbacks`) |
| Stretch: long-term memory Store | `SqliteStore` remembers currency/country per user across runs (`nodes._save_prefs`) |

## Setup (step by step)

You need Python 3.10+ and two free API keys.

1. **Clone and install**
   ```bash
   git clone https://github.com/rmvvishal/joveo.git
   cd joveo
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Get a Gemini API key (the LLM, free tier):** go to
   [Google AI Studio](https://aistudio.google.com/apikey), sign in with a Google account,
   click **Create API key**, copy it.
3. **Get Adzuna keys (the jobs data, free):** register at
   [developer.adzuna.com](https://developer.adzuna.com/signup). Your **Application ID** and
   **Application Key** are shown on the dashboard.
4. **Create your `.env`:**
   ```bash
   cp .env.example .env
   ```
   Open `.env` and fill in `GOOGLE_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`.
   `.env` is in `.gitignore`, so it is never committed.

To use Claude or OpenAI instead, set `LLM_MODEL=anthropic:claude-haiku-5-5` (with
`ANTHROPIC_API_KEY`) or `LLM_MODEL=openai:gpt-5-mini` (with `OPENAI_API_KEY`).

### Saving Adzuna API calls

Free Adzuna keys have small quotas, so the agent is frugal:

- **Each page of 50 postings is one call.** The model is told its remaining budget and
  searches 1 page per title variant by default (at most 2 pages, at most 3 searches per fetch).
- **Hard cap per run:** `ADZUNA_MAX_CALLS` (default 6), enforced inside the API client.
  When it is used up the agent stops broadening and says so in the run notes.
- **Disk cache:** every response is saved in `.cache/adzuna/` for 7 days, so re-running the
  same search costs 0 calls.
- **Every run prints its call count** and records it in the brief's run notes.

A typical clear run uses 2-3 calls; a thin search that broadens twice uses at most 6.
The two sample runs together need about 4-6 calls (12 in the very worst case).

## Run it

**Command line**
```bash
python -m talent_scout "Data Analyst, Bangalore"                 # clear: goes straight through
python -m talent_scout "Engineer, Texas"                          # ambiguous: asks you questions
python -m talent_scout "Engineer, Texas" --answers "Software" "Austin"   # answers supplied up front
python -m talent_scout "Nurse, Leeds" --review-plan               # approve/edit the plan first
python -m talent_scout "Data Analyst, Bangalore" --out samples/my_run    # save brief + postings.csv
python -m talent_scout "Data Analyst, Bangalore" --replay samples/1_clear_data_analyst_bangalore/brief.json --out samples/x
                                                     # re-run recorded searches from the local cache: 0 API calls
```
Add `-v` to see what each node is doing.

**Web UI**
```bash
uvicorn talent_scout.web:app --reload
```
Open http://localhost:8000, type a request; clarifying questions and the plan review appear as forms.

**Public demo (Docker / Hugging Face Spaces)**

The `Dockerfile` runs the web UI on port 7860 with public-demo safeguards switched on, so
strangers can't use up a small free API quota: at most 3 Adzuna calls per run, 8 in total per
server start (`ADZUNA_GLOBAL_MAX_CALLS`), 10 live runs a day (`DEMO_DAILY_RUNS`), and a 2-minute
gap between runs from the same visitor. The two sample runs can always be opened instantly
with no API calls. Keys are set as the host's secrets, never baked into the image.

To deploy on Render (free): New → Blueprint → pick this repo; `render.yaml` sets it up and asks for the three keys.

To deploy on Hugging Face Spaces (Docker Spaces need a PRO account): create a Space with the **Docker** SDK, add
`GOOGLE_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` as Space secrets, then add a GitHub
repository secret `HF_TOKEN` (a Hugging Face write token) and a repository variable
`HF_SPACE` (e.g. `rmvvishal/talent-market-scout`). The workflow in
`.github/workflows/deploy-hf-space.yml` pushes every commit on `main` to the Space.

**Tests** (offline, with a fake LLM and fake jobs API; no keys needed)
```bash
pytest -q
```

**Regenerate the sample runs:** `./scripts/make_samples.sh`

## Repository layout

```
talent_scout/
  state.py       typed graph state (ScoutState)
  schemas.py     Pydantic models: LLM outputs, postings, stats, the brief
  graph.py       the StateGraph wiring
  nodes.py       node functions and routing functions
  prompts.py     all prompts
  jobs_api.py    Adzuna client (retries/backoff) and the search_jobs tool
  processing.py  dedupe, relevance, salary normalisation, skill merging, stats, evidence
  llm.py         provider selection, structured output, retry and fallback
  render.py      brief -> Markdown
  runner.py      drives a run through its pauses
  cli.py, web.py interfaces
samples/         two sample runs (brief.json, brief.md, transcript.md)
docs/            one-page write-up and demo walkthrough notes
tests/           offline tests for the graph, processing, API client and web UI
```

## Edge cases handled

| Case | Behaviour |
|---|---|
| More than 200 postings | Batched (50 per LLM call) and analysed in parallel; pool capped at `MAX_POSTINGS` (400). |
| Niche role / small location | Broadens up to twice, then continues; the brief warns and confidence drops to Low. |
| Vague request or vague answers | Asks again once more at most; then proceeds and lists the assumptions in run notes. |
| Hourly vs annual vs monthly pay, missing pay | Uses the pay period stated in the ad when present, otherwise a magnitude heuristic; normalises to annual; drops implausible values; excludes Adzuna's *predicted* salaries; reports the disclosure share. |
| Small API quota | Per-run call cap, disk cache, call count printed and stored in run notes. |
| API rate limits, timeouts, errors | Exponential backoff on 5xx and timeouts. A 429 is retried once; a second 429 means the quota or rate limit is reached, so the run stops calling instead of spending its budget on retries. Partial pages are kept, and tool errors are returned to the graph as text, never raised. If no postings come back, the brief's outlook is **Not enough data**, with the reason stated once, rather than a market verdict. |
| LLM malformed output | `with_retry` (3 attempts), optional fallback model; per-batch failures are skipped and reported; brief writer failure falls back to a rule-based brief. |

## Known limitations

- **Coverage is Adzuna's.** Adzuna covers 19 countries; others are not supported. Descriptions
  from Adzuna are truncated (~500 characters), so skill counts under-count skills mentioned late in an ad.
- **Salary period heuristic.** When an ad does not state its pay period, the period is guessed
  from the magnitude (e.g. < USD 150 → hourly). Unusual cases (UK day rates without a stated
  period) can be misread. Currency conversion uses fixed approximate rates.
- **Relevance depends on the model's judgement.** Every posting is screened by the LLM
  (relevant / adjacent / off-target); the fast title-keyword match is only used to decide
  whether to broaden the search and as a fallback. It is measured on 319 labelled postings
  (95% accuracy, above), but those labels were drafted by Claude, and the set is small and the
  same one the prompt was refined on. Verdicts on borderline titles vary a little between runs.
- **Hiring outlook reflects demand only.** Adzuna has postings (demand), not candidate supply,
  so the outlook is the LLM's reading of demand signals and ad age against a rubric. Every brief says so.
- **Number checks cover numbers, not wording.** A claim like "demand is high" is not verified.
- **Checkpoints on the free host are not permanent.** The web app checkpoints to SQLite, so a
  paused run survives a process restart (tested). On Render's free tier the disk is wiped on
  redeploy or sleep, so a paused run there can still be lost; a hosted Postgres checkpointer would fix that.
- Seniority and work mode are captured but only used in planning, not as hard filters.
