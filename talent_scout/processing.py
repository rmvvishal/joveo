"""Deterministic data work: dedupe, relevance, salary normalisation, skill
merging, statistics and evidence. No LLM here - every number in the brief is
computed in this module from the fetched postings, so it can be traced back.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from datetime import date, datetime
from typing import Iterable, Optional

from .schemas import (ADZUNA_COUNTRIES, EvidenceItem, MarketStats, Posting,
                      PostingSkills, SkillCount)

# ---------------------------------------------------------------------------
# Dedupe and relevance
# ---------------------------------------------------------------------------
_WS = re.compile(r"[^a-z0-9+#]+")


def _norm(text: str) -> str:
    return _WS.sub(" ", (text or "").lower()).strip()


def dedupe(existing: list[Posting], new: Iterable[Posting]) -> tuple[list[Posting], int]:
    """Merge ``new`` into ``existing``. Duplicates are the same Adzuna id, or the
    same (title, company, location) - the same ad syndicated on several boards.
    Returns (merged list, number of duplicates dropped)."""
    seen_ids = {p.id for p in existing}
    seen_keys = {(_norm(p.title), _norm(p.company), _norm(p.location)) for p in existing}
    merged = list(existing)
    dropped = 0
    for p in new:
        key = (_norm(p.title), _norm(p.company), _norm(p.location))
        if (p.id and p.id in seen_ids) or key in seen_keys:
            dropped += 1
            continue
        seen_ids.add(p.id)
        seen_keys.add(key)
        merged.append(p)
    return merged, dropped


def is_relevant(p: Posting, keywords: list[str]) -> bool:
    if not keywords:
        return True
    # Word-prefix match: "analyst" matches "Analyst" and "Analysts", not "catalyst".
    title = _norm(p.title)
    return any(re.search(rf"\b{re.escape(_norm(k))}", title) for k in keywords if _norm(k))


def relevant_postings(postings: list[Posting], keywords: list[str]) -> list[Posting]:
    return [p for p in postings if is_relevant(p, keywords)]


# ---------------------------------------------------------------------------
# Salary normalisation
# ---------------------------------------------------------------------------
# Approximate USD value of one unit of each currency. Used only to (a) decide
# whether a number looks hourly/monthly/annual and (b) convert when the user
# asks for a currency other than the country's own. Stated in run notes.
USD_PER_UNIT = {
    "USD": 1.0, "GBP": 1.27, "EUR": 1.08, "INR": 0.012, "AUD": 0.66, "CAD": 0.73,
    "CHF": 1.13, "BRL": 0.18, "MXN": 0.055, "NZD": 0.60, "PLN": 0.25,
    "SGD": 0.74, "ZAR": 0.054,
}
_PERIOD_TO_YEAR = {"hour": 2080, "day": 260, "month": 12, "year": 1}


def guess_period(amount_usd: float) -> str:
    """Heuristic when the posting text doesn't state a period."""
    if amount_usd < 150:
        return "hour"
    if amount_usd < 9000:
        return "month"
    return "year"


def annual_salary(p: Posting, currency: str, stated_period: str = "unknown") -> Optional[float]:
    """Midpoint annual salary in the posting's currency, or None if not usable."""
    lo, hi = p.salary_min, p.salary_max
    if lo is None and hi is None:
        return None
    mid = (lo + hi) / 2 if lo is not None and hi is not None else (lo if lo is not None else hi)
    if not mid or mid <= 0:
        return None
    rate = USD_PER_UNIT.get(currency, 1.0)
    period = stated_period if stated_period in _PERIOD_TO_YEAR else guess_period(mid * rate)
    annual = mid * _PERIOD_TO_YEAR[period]
    if not (1_000 <= annual * rate <= 1_500_000):  # implausible -> drop
        return None
    return annual


def convert(amount: Optional[float], src: str, dst: str) -> Optional[float]:
    if amount is None or src == dst:
        return amount
    return amount * USD_PER_UNIT.get(src, 1.0) / USD_PER_UNIT.get(dst, 1.0)


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
SKILL_ALIASES = {
    "postgres": "postgresql", "postgre sql": "postgresql", "psql": "postgresql",
    "ms excel": "excel", "microsoft excel": "excel", "advanced excel": "excel",
    "power bi": "power bi", "powerbi": "power bi", "ms power bi": "power bi",
    "js": "javascript", "java script": "javascript", "ts": "typescript",
    "node": "node.js", "nodejs": "node.js", "node js": "node.js",
    "react js": "react", "reactjs": "react", "react.js": "react",
    "k8s": "kubernetes", "aws cloud": "aws", "amazon web services": "aws",
    "gcp": "google cloud", "google cloud platform": "google cloud",
    "ms sql": "sql server", "mssql": "sql server", "microsoft sql server": "sql server",
    "ml": "machine learning", "dl": "deep learning", "ai": "artificial intelligence",
    "golang": "go", "c sharp": "c#", "py": "python", "python3": "python",
    "tableau desktop": "tableau", "autocad 2d": "autocad", "auto cad": "autocad",
    "ci cd": "ci/cd", "cicd": "ci/cd", "scikit learn": "scikit-learn", "sklearn": "scikit-learn",
    "communication skills": "communication", "stakeholder management": "stakeholder management",
}


def canonical_skill(name: str) -> str:
    key = re.sub(r"[^a-z0-9+#./ ]+", " ", (name or "").lower())
    key = re.sub(r"\s+", " ", key).strip(" .")
    key = SKILL_ALIASES.get(key, SKILL_ALIASES.get(key.replace(".", " ").strip(), key))
    return key


def count_skills(extractions: list[PostingSkills], analysed_ids: set[str]) -> list[SkillCount]:
    """Count each canonical skill once per posting; display the most common spelling."""
    per_skill: dict[str, set[str]] = defaultdict(set)  # skill -> posting ids
    spellings: dict[str, Counter] = defaultdict(Counter)
    for ex in extractions:
        if ex.posting_id not in analysed_ids:
            continue  # model invented or mangled an id - ignore
        for raw in ex.skills:
            key = canonical_skill(raw)
            if not key or len(key) > 40:
                continue
            per_skill[key].add(ex.posting_id)
            spellings[key][raw.strip()] += 1
    n = max(1, len(analysed_ids))
    rows = []
    for key, ids in per_skill.items():
        display = _display_name(key, spellings[key])
        rows.append(SkillCount(skill=display, postings=len(ids), share=round(len(ids) / n, 3),
                               posting_ids=sorted(ids)))
    rows.sort(key=lambda r: (-r.postings, r.skill.lower()))
    return rows


def _display_name(key: str, counter: Counter) -> str:
    alias_target = key
    best = counter.most_common(1)[0][0] if counter else key
    # Prefer the canonical form if a spelling of it was used verbatim.
    for spelling, _ in counter.most_common():
        if spelling.lower() == alias_target:
            return spelling
    return best if canonical_skill(best) == key else key


# ---------------------------------------------------------------------------
# Statistics and evidence
# ---------------------------------------------------------------------------
CONFIDENCE_RULES = (
    "Confidence is set by code from the number of postings behind each fact: "
    "High >= 30, Medium 10-29, Low < 10. For a skill, that is the postings that mention it. "
    "A salary figure is downgraded one level when disclosed pay covers under 40% of relevant "
    "postings, and no salary band is suggested from fewer than 5 disclosed salaries."
)


def confidence_for(n: int, coverage: float = 1.0) -> str:
    level = 2 if n >= 30 else 1 if n >= 10 else 0
    if coverage < 0.4:
        level = max(0, level - 1)
    return ["Low", "Medium", "High"][level]


def _pct(x: float) -> str:
    return f"{round(x * 100)}%"


def fmt_money(x: Optional[float], cur: str) -> str:
    if x is None:
        return "n/a"
    if cur == "INR" and x >= 100_000:
        return f"INR {x / 100_000:.1f} lakh"
    return f"{cur} {x:,.0f}"


def _parse_date(s: str) -> Optional[date]:
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def compute_stats(
    all_postings: list[Posting],
    relevant: list[Posting],
    analysed: list[Posting],
    extractions: list[PostingSkills],
    country_code: str,
    target_currency: str = "",
    today: Optional[date] = None,
    screening: Optional[dict] = None,
) -> tuple[MarketStats, list[str]]:
    """Return (stats, warnings)."""
    today = today or date.today()
    warnings: list[str] = []
    n_rel = len(relevant)
    n_an = len(analysed)
    src_cur = ADZUNA_COUNTRIES.get(country_code, "USD")
    cur = (target_currency or src_cur).upper()
    if cur not in USD_PER_UNIT:
        warnings.append(f"Unknown currency '{cur}', reporting in {src_cur}.")
        cur = src_cur
    if cur != src_cur:
        warnings.append(f"Salaries converted from {src_cur} to {cur} at fixed approximate rates.")

    # Demand and recency
    dates = [d for d in (_parse_date(p.created) for p in analysed) if d]
    last7 = sum(1 for d in dates if (today - d).days <= 7)
    last30 = sum(1 for d in dates if (today - d).days <= 30)
    ages = [(today - d).days for d in dates]
    old21 = sum(1 for a in ages if a >= 21)
    employers = Counter(p.company for p in analysed if p.company and p.company != "Unknown")
    titles = Counter(p.title.strip() for p in analysed)
    remote = sum(1 for p in analysed if re.search(r"\b(remote|hybrid|work from home|wfh)\b",
                                                   f"{p.title} {p.description}".lower()))

    # Pay: only employer-disclosed salaries; Adzuna's predicted ones are excluded.
    period_by_id = {e.posting_id: e.pay_period for e in extractions}
    salaries: list[float] = []
    predicted = 0
    disclosed_ids: list[str] = []
    salary_ids: list[str] = []
    for p in analysed:
        if p.salary_min is None and p.salary_max is None:
            continue
        if p.salary_is_predicted:
            predicted += 1
            continue
        disclosed_ids.append(p.id)
        a = annual_salary(p, src_cur, period_by_id.get(p.id, "unknown"))
        if a is not None:
            salaries.append(convert(a, src_cur, cur))
            salary_ids.append(p.id)
    disclosed = len(disclosed_ids)
    if disclosed and len(salaries) < disclosed:
        warnings.append(f"{disclosed - len(salaries)} disclosed salaries were implausible after "
                        "normalisation and were dropped.")
    med = p25 = p75 = None
    if salaries:
        med = statistics.median(salaries)
        if len(salaries) >= 4:
            q = statistics.quantiles(salaries, n=4)
            p25, p75 = q[0], q[2]
        else:
            p25, p75 = min(salaries), max(salaries)

    skills = count_skills(extractions, {p.id for p in analysed})

    screening = screening or {}
    stats = MarketStats(
        total_fetched=len(all_postings), relevant_postings=n_rel, analysed_postings=n_an,
        screened_postings=screening.get("screened", 0),
        adjacent_excluded=screening.get("adjacent", 0), off_target_excluded=screening.get("off_target", 0),
        newest_posting=max(dates).isoformat() if dates else "",
        oldest_posting=min(dates).isoformat() if dates else "",
        posted_last_7_days=last7, posted_last_30_days=last30,
        open_21_days_plus=old21, median_ad_age_days=statistics.median(ages) if ages else None,
        top_employers=employers.most_common(8), distinct_employers=len(employers),
        currency=cur, pay_period="year",
        salary_disclosed=disclosed, salary_disclosed_share=round(disclosed / n_an, 3) if n_an else 0.0,
        salary_predicted_excluded=predicted,
        salary_median=med, salary_p25=p25, salary_p75=p75, salary_sample=len(salaries),
        top_titles=titles.most_common(5), top_skills=skills[:15], remote_mentions=remote,
    )
    top5_names = {e for e, _ in employers.most_common(5)}
    top_title = titles.most_common(1)[0][0] if titles else None
    ids = {
        "all": [p.id for p in analysed],
        "recent7": [p.id for p, d in ((p, _parse_date(p.created)) for p in analysed) if d and (today - d).days <= 7],
        "top_employers": [p.id for p in analysed if p.company in top5_names],
        "disclosed": disclosed_ids,
        "salary": salary_ids,
        "remote": [p.id for p in analysed if re.search(r"\b(remote|hybrid|work from home|wfh)\b",
                                                        f"{p.title} {p.description}".lower())],
        "titles": [p.id for p in analysed if p.title.strip() == top_title],
        "open21": [p.id for p in analysed if (d := _parse_date(p.created)) and (today - d).days >= 21],
    }
    stats.evidence = build_evidence(stats, ids)
    return stats, warnings


def build_evidence(s: MarketStats, ids: Optional[dict] = None) -> list[EvidenceItem]:
    """Turn stats into citable facts. ``posting_ids`` = the postings each fact counts."""
    ids = ids or {}
    n = s.analysed_postings
    ev: list[EvidenceItem] = []
    if n == 0:
        return [EvidenceItem(id="volume", fact="No relevant postings were found.", n_postings=0,
                             confidence="Low")]
    screened = ""
    if s.screened_postings:
        screened = (f" Of {s.screened_postings} postings screened by the model, {s.adjacent_excluded} "
                    f"adjacent-role and {s.off_target_excluded} off-target postings were excluded.")
    ev.append(EvidenceItem(
        id="volume", n_postings=n, confidence=confidence_for(n), posting_ids=ids.get("all", []),
        fact=f"{n} relevant postings analysed ({s.total_fetched} fetched after de-duplication).{screened}"))
    ev.append(EvidenceItem(
        id="recency", n_postings=n, confidence=confidence_for(n), posting_ids=ids.get("recent7", []),
        fact=f"{s.posted_last_7_days} of {n} postings ({_pct(s.posted_last_7_days / n)}) were posted "
             f"in the last 7 days and {s.posted_last_30_days} in the last 30 days "
             f"(range {s.oldest_posting} to {s.newest_posting})."))
    if s.top_employers:
        top5 = sum(c for _, c in s.top_employers[:5])
        names = ", ".join(f"{e} ({c})" for e, c in s.top_employers[:5])
        ev.append(EvidenceItem(
            id="employers", n_postings=n, confidence=confidence_for(n), posting_ids=ids.get("top_employers", []),
            fact=f"{s.distinct_employers} distinct employers; the top 5 hold {top5} of {n} postings "
                 f"({_pct(top5 / n)}): {names}."))
    ev.append(EvidenceItem(
        id="pay_disclosure", n_postings=n, confidence=confidence_for(n), posting_ids=ids.get("disclosed", []),
        fact=f"{s.salary_disclosed} of {n} postings ({_pct(s.salary_disclosed_share)}) disclose pay; "
             f"{s.salary_predicted_excluded} more carried only an Adzuna-estimated salary and were excluded."))
    if s.salary_median is not None:
        cov = s.salary_sample / n
        ev.append(EvidenceItem(
            id="salary", n_postings=s.salary_sample, confidence=confidence_for(s.salary_sample, cov),
            posting_ids=ids.get("salary", []),
            fact=f"Annual pay median {fmt_money(s.salary_median, s.currency)}, middle 50% "
                 f"{fmt_money(s.salary_p25, s.currency)} to {fmt_money(s.salary_p75, s.currency)}, "
                 f"from only {s.salary_sample} postings with usable disclosed pay." if s.salary_sample < 10 else
                 f"Annual pay median {fmt_money(s.salary_median, s.currency)}, middle 50% "
                 f"{fmt_money(s.salary_p25, s.currency)} to {fmt_money(s.salary_p75, s.currency)}, "
                 f"from {s.salary_sample} postings with usable disclosed pay."))
    for i, sk in enumerate(s.top_skills[:6]):
        # Confidence follows the postings that actually mention the skill.
        ev.append(EvidenceItem(
            id=f"skill_{i + 1}", n_postings=sk.postings, confidence=confidence_for(sk.postings),
            posting_ids=sk.posting_ids,
            fact=f"'{sk.skill}' is requested in {sk.postings} of {n} postings ({_pct(sk.share)})."))
    if s.median_ad_age_days is not None:
        # Long-open ads are the only fill-difficulty signal in posting data. It is a proxy:
        # candidate supply (applicants, profiles) is not observed.
        ev.append(EvidenceItem(
            id="ad_age", n_postings=n, confidence=confidence_for(n), posting_ids=ids.get("open21", []),
            fact=f"{s.open_21_days_plus} of {n} postings ({_pct(s.open_21_days_plus / n)}) were first posted "
                 f"21 or more days ago and are still listed; the median ad is {s.median_ad_age_days:g} days old. "
                 "Ads that stay open longer suggest roles that are slower to fill."))
    if s.top_titles:
        ev.append(EvidenceItem(
            id="titles", n_postings=n, confidence=confidence_for(n), posting_ids=ids.get("titles", []),
            fact="Most common titles: " + ", ".join(f"'{t}' ({c})" for t, c in s.top_titles[:3]) + "."))
    ev.append(EvidenceItem(
        # Like a skill, this counts mentions; Adzuna's ~500-character snippets undercount them.
        id="work_mode", n_postings=s.remote_mentions, confidence=confidence_for(s.remote_mentions),
        posting_ids=ids.get("remote", []),
        fact=f"{s.remote_mentions} of {n} postings ({_pct(s.remote_mentions / n)}) mention remote, "
             f"hybrid or work-from-home in the ad text Adzuna returns (about 500 characters per ad, "
             f"so this undercounts)."))
    return ev
