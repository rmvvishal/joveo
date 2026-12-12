# Sample runs

Each folder has `brief.json`, `brief.md` and `transcript.md` (the questions the agent asked, if any).

| Folder | Request | Path through the graph |
|---|---|---|
| `1_clear_data_analyst_bangalore/` | "Data Analyst, Bangalore" | clear, straight through |
| `2_ambiguous_engineer_texas/` | "Engineer, Texas" | clarifying pause, then resumed with answers |

Regenerate with `./scripts/make_samples.sh` (needs a filled-in `.env`).
