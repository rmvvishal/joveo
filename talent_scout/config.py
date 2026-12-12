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
    # Retry budgets used by graph routing.
    max_broaden_retries: int = 2
    max_clarify_rounds: int = 2


SETTINGS = Settings()
