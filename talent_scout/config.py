"""Runtime settings, read once from environment variables (.env supported)."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    llm_model: str = os.getenv("LLM_MODEL", "google_genai:gemini-3.8-flash")
    llm_fallback_model: str = os.getenv("LLM_FALLBACK_MODEL", "")
    adzuna_app_id: str = os.getenv("ADZUNA_APP_ID", "")
    adzuna_app_key: str = os.getenv("ADZUNA_APP_KEY", "")
    # Relevant postings needed before we stop broadening.
    min_postings: int = _int("MIN_POSTINGS", 25)
    # Hard cap on postings kept per run (protects cost and context).
    max_postings: int = _int("MAX_POSTINGS", 400)
    # Postings per analysis batch. The spec asks for batching above 200;
    # smaller batches keep each LLM call reliable, so we batch earlier.
    batch_size: int = _int("BATCH_SIZE", 50)
    # Adzuna quota protection: max real API calls per run, and an on-disk cache
    # so repeated searches cost nothing.
    adzuna_max_calls: int = _int("ADZUNA_MAX_CALLS", 6)
    adzuna_cache_dir: str = os.getenv("ADZUNA_CACHE_DIR", ".cache/adzuna")
    adzuna_cache_ttl_hours: int = _int("ADZUNA_CACHE_TTL_HOURS", 168)
    # Lifetime cap on real Adzuna calls for this process (0 = no cap). Used by the
    # public demo so visitors can't exhaust a small API quota.
    adzuna_global_max_calls: int = _int("ADZUNA_GLOBAL_MAX_CALLS", 0)
    # Public demo safeguards (web UI only; 0 = off).
    demo_daily_runs: int = _int("DEMO_DAILY_RUNS", 0)          # live runs per day, all visitors
    demo_ip_cooldown_s: int = _int("DEMO_IP_COOLDOWN_SECONDS", 0)  # gap between runs per visitor
    memory_db: str = os.getenv("MEMORY_DB", ".scout_memory.db")
    checkpoint_db: str = os.getenv("CHECKPOINT_DB", ".scout_checkpoints.db")
    # Retry budgets used by graph routing.
    max_broaden_retries: int = 2
    max_clarify_rounds: int = 2


SETTINGS = Settings()
