# Sample runs

Each folder has:

- `brief.json`: the full brief, including the evidence. Every insight and evidence item carries `posting_ids`, and each insight lists up to three `sources` with their Adzuna URLs.
- `brief.md`: the human-readable brief.
- `postings.csv`: the audit trail. It has one row per posting with its Adzuna id, URL, relevance verdict, whether it was analysed, its disclosed pay, its extracted skills and the evidence items that cite it.
- `transcript.md`: the questions the agent asked, if any.

| Folder | Request | Path through the graph |
|---|---|---|
| `1_clear_data_analyst_bangalore/` | "Data Analyst, Bangalore" | clear, straight through |
| `2_ambiguous_engineer_texas/` | "Engineer, Texas" | clarifying pause, then resumed with answers |

To regenerate with fresh data, run `./scripts/make_samples.sh` (it needs a filled-in `.env`).

To rebuild a sample after a code change without spending Adzuna calls, replay its recorded searches from the local cache:

```bash
python -m talent_scout "Data Analyst, Bangalore" \
  --replay samples/1_clear_data_analyst_bangalore/brief.json \
  --out samples/1_clear_data_analyst_bangalore
```

Replay reads the search queries listed in the old `brief.json`, serves them from `.cache/adzuna` (7-day TTL) and makes no new API calls. The analysis and the brief are then recomputed with the current code.
