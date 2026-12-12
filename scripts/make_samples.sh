#!/usr/bin/env bash
# Regenerate the two sample runs in samples/. Needs a filled-in .env.
# The second run pauses and asks you its clarifying questions in the terminal.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m talent_scout "Data Analyst, Bangalore" --out samples/1_clear_data_analyst_bangalore
python -m talent_scout "Engineer, Texas" --out samples/2_ambiguous_engineer_texas
