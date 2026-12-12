"""Pydantic models.

Two kinds live here:
* LLM output schemas (used with ``with_structured_output``) - the model fills
  these, never free text that we parse.
* Data records (postings, stats, the final brief) - built by our code.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

# Countries supported by the Adzuna API, with their native currency.
ADZUNA_COUNTRIES: dict[str, str] = {
    "gb": "GBP", "us": "USD", "at": "EUR", "au": "AUD", "be": "EUR",
    "br": "BRL", "ca": "CAD", "ch": "CHF", "de": "EUR", "es": "EUR",
    "fr": "EUR", "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR",
    "nz": "NZD", "pl": "PLN", "sg": "SGD", "za": "ZAR",
}

Seniority = Literal["intern", "junior", "mid", "senior", "lead", "any"]
WorkMode = Literal["remote", "hybrid", "onsite", "any"]
Confidence = Literal["High", "Medium", "Low"]
Outlook = Literal["Favourable", "Competitive", "Hard to fill", "Not enough data"]


# ---------------------------------------------------------------------------
# Step 1-2: intake + clarification
# ---------------------------------------------------------------------------
class HiringRequest(BaseModel):
    """The normalised hiring request, as understood so far."""

    role: str = Field(description="Job role as precise as known, e.g. 'Data Analyst'. Empty if unknown.")
    location: str = Field(description="City or region to search, e.g. 'Bangalore'. Empty string means the whole country.")
    country_code: str = Field(description=f"Two-letter Adzuna country code, one of {sorted(ADZUNA_COUNTRIES)}. Empty if unknown.")
    seniority: Seniority = "any"
    work_mode: WorkMode = "any"
    currency: str = Field(default="", description="ISO currency the user wants, e.g. 'INR'. Empty = country default.")


class RequestAssessment(BaseModel):
    """LLM decision on whether the request is clear enough to search."""

    request: HiringRequest
    is_clear: bool = Field(description="True if the role and location are specific enough to run a meaningful job search.")
    ambiguities: list[str] = Field(default_factory=list, description="What is ambiguous, if anything.")
    questions: list[str] = Field(
        default_factory=list, max_length=3,
        description="1-3 short, targeted questions to resolve the ambiguities. Empty if is_clear.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions you made to fill gaps (e.g. 'Texas = whole state'). Always list them.",
    )


# ---------------------------------------------------------------------------
# Step 3: plan + broaden
# ---------------------------------------------------------------------------
class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        min_length=1, max_length=5,
        description="1-5 job title search strings employers actually use for this role.",
    )
    relevance_keywords: list[str] = Field(
        min_length=1,
        description="Lower-case words; a posting title must contain at least one to count as relevant.",
    )
    country_code: str
    location: str = Field(description="Adzuna 'where' value; empty for whole country.")
    max_days_old: int = Field(default=30, ge=1, le=365)
    target_postings: int = Field(default=100, ge=10, le=500)
    rationale: str = Field(default="", description="One line on why this plan.")


class BroadenDecision(BaseModel):
    extra_title_variants: list[str] = Field(default_factory=list, max_length=4)
    extra_relevance_keywords: list[str] = Field(default_factory=list)
    note: str = Field(description="One line describing how the search was broadened.")


# ---------------------------------------------------------------------------
# Postings
# ---------------------------------------------------------------------------
class Posting(BaseModel):
    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    created: str = ""  # ISO date
    description: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False
    contract_time: str = ""
    url: str = ""
    query: str = ""  # which search produced it


# ---------------------------------------------------------------------------
# Step 4: batched analysis
# ---------------------------------------------------------------------------
class PostingSkills(BaseModel):
    posting_id: str
    relevance: Literal["relevant", "adjacent", "off_target", "unknown"] = Field(
        default="unknown",
        description="relevant = the target role (any seniority); adjacent = a related but different "
                    "role; off_target = a different profession.")
    skills: list[str] = Field(description="Canonical skill names required or preferred in this posting.")
    pay_period: Literal["hour", "day", "month", "year", "unknown"] = Field(
        default="unknown", description="Pay period if the text states one, else 'unknown'.")


class BatchExtraction(BaseModel):
    postings: list[PostingSkills]


class SkillCount(BaseModel):
    skill: str
    postings: int
    share: float
    posting_ids: list[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    """A computed fact the brief writer may cite. Numbers come from code."""

    id: str
    fact: str
    n_postings: int
    confidence: Confidence
    posting_ids: list[str] = Field(default_factory=list)  # the postings behind the fact


class MarketStats(BaseModel):
    total_fetched: int
    screened_postings: int = 0      # postings the LLM classified for relevance
    adjacent_excluded: int = 0
    off_target_excluded: int = 0
    relevant_postings: int
    analysed_postings: int
    newest_posting: str = ""
    oldest_posting: str = ""
    posted_last_7_days: int = 0
    posted_last_30_days: int = 0
    open_21_days_plus: int = 0      # ads first posted 21+ days ago and still listed
    median_ad_age_days: Optional[float] = None
    top_employers: list[tuple[str, int]] = Field(default_factory=list)
    distinct_employers: int = 0
    currency: str = ""
    pay_period: str = "year"
    salary_disclosed: int = 0
    salary_disclosed_share: float = 0.0
    salary_predicted_excluded: int = 0
    salary_median: Optional[float] = None
    salary_p25: Optional[float] = None
    salary_p75: Optional[float] = None
    salary_sample: int = 0
    top_titles: list[tuple[str, int]] = Field(default_factory=list)
    top_skills: list[SkillCount] = Field(default_factory=list)
    remote_mentions: int = 0
    evidence: list[EvidenceItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Step 5: the brief
# ---------------------------------------------------------------------------
class InsightDraft(BaseModel):
    evidence_id: str = Field(description="id of the EvidenceItem this insight is based on.")
    statement: str = Field(description="The insight in one sentence, using only numbers from that evidence item.")


class OutlookDraft(BaseModel):
    label: Outlook
    reason: str = Field(description="One line, citing the evidence.")


class BriefDraft(BaseModel):
    """What the LLM writes. Numbers and confidence are attached by code later."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft] = Field(min_length=3, max_length=8)
    suggested_job_title: str
    title_rationale: str
    lead_skills: list[str] = Field(min_length=1, max_length=6, description="Pick from the top skills list only.")
    salary_rationale: str = Field(description="One line on the salary band; say if pay data is thin.")
    hiring_outlook: OutlookDraft


class PostingRef(BaseModel):
    id: str
    title: str
    company: str
    url: str = ""


class Insight(BaseModel):
    statement: str
    confidence: Confidence
    supporting_postings: int
    evidence_id: str
    posting_ids: list[str] = Field(default_factory=list, description="Every posting behind this insight.")
    sources: list[PostingRef] = Field(default_factory=list, description="Up to 3 example postings with links.")


class SalaryBand(BaseModel):
    currency: str
    period: str
    low: Optional[float]
    high: Optional[float]
    median: Optional[float]
    based_on_postings: int
    confidence: Confidence = "Low"
    # recommended: safe to share; indicative: Low confidence, validate before sharing;
    # withheld: too few disclosed salaries to suggest a band at all.
    status: Literal["recommended", "indicative", "withheld"] = "withheld"
    rationale: str


class Recommendations(BaseModel):
    job_title: str
    title_rationale: str
    salary_band: SalaryBand
    lead_skills: list[str]


class RunNotes(BaseModel):
    questions_asked: list[str]
    answers_given: list[str]
    postings_fetched: int
    postings_relevant: int
    postings_analysed: int
    search_queries: list[str]
    broaden_attempts: int
    api_calls: int = 0
    api_cache_hits: int = 0
    claims_checked: int = 0          # model texts whose numbers were checked against evidence
    claims_repaired: int = 0         # ... and replaced because a number wasn't in the evidence
    assumptions: list[str]
    warnings: list[str]
    confidence_rules: str


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: OutlookDraft
    outlook_basis: str = (
        "Based on employer demand (posting volume, recency, employer spread, pay) and how long ads stay "
        "open, a proxy for fill difficulty. Candidate supply (applicants, available profiles) is not "
        "measured, because no free source covers it, so scarcity is inferred, not observed. Check a supply "
        "source such as LinkedIn Talent Insights or a job board's resume database before quoting scarcity.")
    run_notes: RunNotes
