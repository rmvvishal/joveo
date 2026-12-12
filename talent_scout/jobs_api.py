"""Adzuna jobs API client and the LangChain tool the model calls.

The tool uses LangChain's "content_and_artifact" format: the model sees a short
summary string (content), while the full postings travel as the ToolMessage
``artifact`` that the fetch node collects. This keeps hundreds of postings out
of the model's context while still letting the model decide what to search.
"""

from __future__ import annotations

import logging
import time
from typing import Callable, Optional

import httpx
from langchain_core.tools import tool

from .config import SETTINGS
from .schemas import ADZUNA_COUNTRIES, Posting

log = logging.getLogger(__name__)

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50  # Adzuna's maximum
MAX_PAGES_PER_QUERY = 4


class JobsAPIError(RuntimeError):
    pass


def _parse_result(r: dict, query: str) -> Posting:
    def _num(v):
        try:
            return float(v) if v not in (None, "") else None
        except (TypeError, ValueError):
            return None

    return Posting(
        id=str(r.get("id", "")),
        title=(r.get("title") or "").strip(),
        company=((r.get("company") or {}).get("display_name") or "Unknown").strip(),
        location=((r.get("location") or {}).get("display_name") or "").strip(),
        created=(r.get("created") or "")[:10],
        description=(r.get("description") or "").strip(),
        salary_min=_num(r.get("salary_min")),
        salary_max=_num(r.get("salary_max")),
        salary_is_predicted=str(r.get("salary_is_predicted", "0")) == "1",
        contract_time=r.get("contract_time") or "",
        url=r.get("redirect_url") or "",
        query=query,
    )


def adzuna_search(
    what: str,
    country: str,
    where: str = "",
    max_days_old: int = 30,
    pages: int = 2,
    *,
    client: Optional[httpx.Client] = None,
    max_retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[list[Posting], int]:
    """Fetch up to ``pages`` pages. Returns (postings, total_count_reported).

    Retries 429 / 5xx / timeouts with exponential backoff. If a later page
    fails, the pages already fetched are returned rather than raising.
    """
    if not (SETTINGS.adzuna_app_id and SETTINGS.adzuna_app_key):
        raise JobsAPIError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (see .env.example)")
    country = country.lower()
    if country not in ADZUNA_COUNTRIES:
        raise JobsAPIError(f"Country '{country}' is not supported by Adzuna")

    own_client = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(15.0))
    postings: list[Posting] = []
    total = 0
    try:
        for page in range(1, max(1, min(pages, MAX_PAGES_PER_QUERY)) + 1):
            params = {
                "app_id": SETTINGS.adzuna_app_id,
                "app_key": SETTINGS.adzuna_app_key,
                "what": what,
                "results_per_page": RESULTS_PER_PAGE,
                "max_days_old": max_days_old,
                "content-type": "application/json",
            }
            if where:
                params["where"] = where
            data = None
            last_err = ""
            for attempt in range(max_retries):
                try:
                    resp = client.get(ADZUNA_URL.format(country=country, page=page), params=params)
                    if resp.status_code == 429 or resp.status_code >= 500:
                        last_err = f"HTTP {resp.status_code}"
                        sleep(2 ** attempt)
                        continue
                    if resp.status_code >= 400:
                        raise JobsAPIError(f"Adzuna HTTP {resp.status_code}: {resp.text[:200]}")
                    data = resp.json()
                    break
                except (httpx.TimeoutException, httpx.TransportError) as e:
                    last_err = type(e).__name__
                    sleep(2 ** attempt)
                except ValueError as e:  # bad JSON
                    last_err = f"invalid JSON: {e}"
                    sleep(2 ** attempt)
            if data is None:
                if postings:  # keep partial results
                    log.warning("page %s failed (%s); keeping %s postings", page, last_err, len(postings))
                    break
                raise JobsAPIError(f"Adzuna request failed after {max_retries} attempts: {last_err}")
            total = int(data.get("count") or 0)
            results = data.get("results") or []
            postings.extend(_parse_result(r, what) for r in results if r.get("title"))
            if len(results) < RESULTS_PER_PAGE:
                break  # no more pages
    finally:
        if own_client:
            client.close()
    return postings, total


# ---------------------------------------------------------------------------
# LangChain tool
# ---------------------------------------------------------------------------
_SEARCH_IMPL = adzuna_search  # swapped out in tests


def set_search_impl(fn) -> None:
    global _SEARCH_IMPL
    _SEARCH_IMPL = fn


@tool(response_format="content_and_artifact")
def search_jobs(what: str, country: str, where: str = "", max_days_old: int = 30,
                pages: int = 2) -> tuple[str, list[Posting]]:
    """Search live job postings on Adzuna.

    Args:
        what: job title or keywords, e.g. "data analyst".
        country: two-letter Adzuna country code, e.g. "in", "us", "gb".
        where: city or region; leave empty to search the whole country.
        max_days_old: only postings newer than this many days.
        pages: pages of 50 results to fetch (1-4). Use more for common roles.
    """
    try:
        found, total = _SEARCH_IMPL(what=what, country=country, where=where,
                                    max_days_old=max_days_old, pages=pages)
    except Exception as e:  # never let a tool error crash the graph
        return f"ERROR searching '{what}' in '{where or country}': {e}", []
    sample = "; ".join(f"{p.title} @ {p.company}" for p in found[:5])
    return (f"OK '{what}' in '{where or country.upper()}' (last {max_days_old}d): "
            f"{len(found)} fetched of {total} reported. e.g. {sample}"), found
