"""Adzuna jobs API client and the LangChain tool the model calls.

The tool uses LangChain's "content_and_artifact" format: the model sees a short
summary string (content), while the full postings travel as the ToolMessage
``artifact`` that the fetch node collects. This keeps hundreds of postings out
of the model's context while still letting the model decide what to search.

API quota protection (free Adzuna keys have small limits):
* every page response is cached on disk, so re-running the same search costs
  zero calls (``ADZUNA_CACHE_DIR``, ``ADZUNA_CACHE_TTL_HOURS``);
* a per-run call budget (``ADZUNA_MAX_CALLS``) that the fetch node sets before
  running tool calls; once spent, searches return what they have;
* every real HTTP request (retries included) is counted in ``CALLS``.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Callable, Optional

import httpx
from langchain_core.tools import tool

from .config import SETTINGS
from .schemas import ADZUNA_COUNTRIES, Posting

log = logging.getLogger(__name__)

ADZUNA_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
RESULTS_PER_PAGE = 50  # Adzuna's maximum
MAX_PAGES_PER_QUERY = 2


class JobsAPIError(RuntimeError):
    pass


class CallCounter:
    """Counts network calls and cache hits, and enforces a budget."""

    def __init__(self) -> None:
        self.network = 0
        self.cached = 0
        self.budget: Optional[int] = None  # max value of ``network``; None = unlimited
        self.auth_failed = False  # set on 401/403: stop calling, the keys are wrong
        self.rate_limited = False  # set after a repeated 429: Adzuna's quota or rate limit is reached
        self.lifetime_network = 0  # never reset: enforces ADZUNA_GLOBAL_MAX_CALLS

    def can_call(self) -> bool:
        if self.auth_failed or self.rate_limited:
            return False
        if SETTINGS.adzuna_global_max_calls and self.lifetime_network >= SETTINGS.adzuna_global_max_calls:
            return False
        return self.budget is None or self.network < self.budget

    def global_quota_left(self) -> bool:
        cap = SETTINGS.adzuna_global_max_calls
        return not cap or self.lifetime_network < cap


CALLS = CallCounter()


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------
def _cache_path(country: str, page: int, params: dict) -> Path:
    key = json.dumps({"c": country, "p": page, **{k: params.get(k) for k in
                      ("what", "where", "max_days_old", "results_per_page")}}, sort_keys=True)
    return Path(SETTINGS.adzuna_cache_dir) / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"


def _cache_get(path: Path) -> Optional[dict]:
    if not SETTINGS.adzuna_cache_dir or not path.exists():
        return None
    if time.time() - path.stat().st_mtime > SETTINGS.adzuna_cache_ttl_hours * 3600:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _cache_put(path: Path, data: dict) -> None:
    if not SETTINGS.adzuna_cache_dir:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
    except OSError as e:
        log.warning("could not write cache: %s", e)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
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
    pages: int = 1,
    *,
    client: Optional[httpx.Client] = None,
    max_retries: int = 3,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[list[Posting], int]:
    """Fetch up to ``pages`` pages. Returns (postings, total_count_reported).

    Cached pages cost no API call. Retries a 429 once, and 5xx / timeouts with
    exponential backoff. If a later page fails or the call budget runs out,
    the pages already fetched are returned rather than raising.
    """
    if not (SETTINGS.adzuna_app_id and SETTINGS.adzuna_app_key):
        raise JobsAPIError("ADZUNA_APP_ID / ADZUNA_APP_KEY are not set (see .env.example)")
    if CALLS.auth_failed:
        raise JobsAPIError("skipped: Adzuna already rejected the keys in this run")
    if CALLS.rate_limited:
        raise JobsAPIError("skipped: Adzuna's rate limit or quota was already reached in this run")
    country = country.lower()
    if country not in ADZUNA_COUNTRIES:
        raise JobsAPIError(f"Country '{country}' is not supported by Adzuna")

    own_client = client is None
    client = client or httpx.Client(timeout=httpx.Timeout(15.0))
    postings: list[Posting] = []
    total = 0
    try:
        for page in range(1, max(1, min(pages, MAX_PAGES_PER_QUERY)) + 1):
            params = {"what": what, "results_per_page": RESULTS_PER_PAGE,
                      "max_days_old": max_days_old, "content-type": "application/json"}
            if where:
                params["where"] = where
            cache_file = _cache_path(country, page, params)
            data = _cache_get(cache_file)
            if data is not None:
                CALLS.cached += 1
            else:
                last_err = ""
                seen_429 = False
                for attempt in range(max_retries):
                    if not CALLS.can_call():
                        last_err = "API call budget is used up"
                        break
                    CALLS.network += 1
                    CALLS.lifetime_network += 1
                    try:
                        resp = client.get(ADZUNA_URL.format(country=country, page=page), params={
                            **params, "app_id": SETTINGS.adzuna_app_id, "app_key": SETTINGS.adzuna_app_key})
                        if resp.status_code == 429:
                            # Retry once: a burst limit may clear, a spent quota won't. Don't
                            # burn the rest of the budget finding out.
                            if seen_429:
                                CALLS.rate_limited = True
                                raise JobsAPIError(
                                    "Adzuna refused the search (HTTP 429): its rate limit or quota is "
                                    "reached. Try again later.")
                            seen_429 = True
                            last_err = "HTTP 429"
                            sleep(2)
                            continue
                        if resp.status_code >= 500:
                            last_err = f"HTTP {resp.status_code}"
                            sleep(2 ** attempt)
                            continue
                        if resp.status_code in (401, 403):
                            CALLS.auth_failed = True
                            raise JobsAPIError(f"Adzuna rejected the credentials (HTTP {resp.status_code}); "
                                               "check ADZUNA_APP_ID and ADZUNA_APP_KEY in .env")
                        if resp.status_code >= 400:
                            raise JobsAPIError(f"Adzuna HTTP {resp.status_code}: {resp.text[:200]}")
                        data = resp.json()
                        _cache_put(cache_file, data)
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
                    raise JobsAPIError(f"Adzuna request failed: {last_err}")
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
                pages: int = 1) -> tuple[str, list[Posting]]:
    """Search live job postings on Adzuna. Each page is one API call; calls are limited.

    Args:
        what: job title or keywords, e.g. "data analyst".
        country: two-letter Adzuna country code, e.g. "in", "us", "gb".
        where: city or region; leave empty to search the whole country.
        max_days_old: only postings newer than this many days.
        pages: pages of 50 results to fetch (1 or 2). Use 1 unless the role is very common.
    """
    try:
        found, total = _SEARCH_IMPL(what=what, country=country, where=where,
                                    max_days_old=max_days_old, pages=pages)
    except Exception as e:  # never let a tool error crash the graph
        return f"ERROR searching '{what}' in '{where or country}': {e}", []
    sample = "; ".join(f"{p.title} @ {p.company}" for p in found[:5])
    return (f"OK '{what}' in '{where or country.upper()}' (last {max_days_old}d): "
            f"{len(found)} fetched of {total} reported. e.g. {sample}"), found
