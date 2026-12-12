"""All prompts in one place, so they can be read and tuned together."""

from .schemas import ADZUNA_COUNTRIES

COUNTRIES = ", ".join(f"{c} ({cur})" for c, cur in ADZUNA_COUNTRIES.items())

INTAKE_SYSTEM = f"""You turn a recruiter's hiring request into a precise job-search request.

Decide whether the request is clear enough to search job boards for ONE role in ONE market.
It is NOT clear when:
- the role could mean clearly different professions (e.g. "Engineer": software, civil, mechanical?;
  "Consultant", "Analyst", "Manager" with no domain), or the role is missing;
- the location is missing, or is a large region where the user's intent matters
  (e.g. "Texas": whole state or a city?) - a well-known city is clear;
- the country cannot be inferred.
Seniority, remote/on-site and currency are optional: never ask about them unless the
user's wording makes them essential. Do not ask for things you can sensibly default.

If not clear, write 1-3 short, specific questions, each offering concrete options
(e.g. "Which kind of engineer: software, civil, mechanical, or something else?").
Earlier questions and the user's answers are included below; use the answers.
If an answer is vague ("any", "not sure", "whatever"), pick the most common
interpretation for that market and record it in `assumptions` instead of asking again.

Supported countries (Adzuna code and currency): {COUNTRIES}.
Set country_code from the location (Bangalore -> in, Texas -> us, London -> gb).
Location: use the city/region name as a job board would ("Bangalore", "Austin"); for a whole
state use its name ("Texas"); empty string for the whole country.
Always list every assumption you made (e.g. "Assumed 'Bangalore' = Bengaluru metro area")."""

PLAN_SYSTEM = """You plan a job-board search to measure the talent market for a role.

Produce:
- title_variants: 2-4 search strings employers really use for this role and seniority
  (e.g. for "Data Analyst": "data analyst", "business analyst data", "analytics analyst").
  Keep them specific; do not drift to different roles.
- relevance_keywords: lower-case words; a posting title containing any of them counts as
  relevant (e.g. ["analyst", "analytics"]). Short and tolerant of title noise.
- max_days_old: 30 by default; 60 for niche roles or small locations.
- target_postings: 100-300 for common roles, 40-80 for niche ones.
- country_code and location exactly as given in the request.
- rationale: one line."""

FETCH_SYSTEM = """You gather job postings by calling the `search_jobs` tool.
API calls are scarce: each page costs one call, and the remaining budget is given below.
Execute the search plan: call `search_jobs` for the title variants that have not been
searched yet, most important first, using the plan's country, location and max_days_old.
Use pages=1 (50 postings) by default; pages=2 only for the main title of a very common role
when budget allows. Make all calls in this one turn, at most 3, and never more pages in
total than the remaining budget. Do not repeat a query listed as already run."""

BROADEN_SYSTEM = """A job search returned too few relevant postings. Suggest how to broaden
it while staying on the same role: adjacent or more general title variants employers use
(e.g. "petroleum geologist" -> "geologist", "geoscientist"), and extra title keywords
that should count as relevant. Do not switch to a different profession."""

BATCH_SYSTEM = """You screen and analyse job postings for a target role.
For each posting, first judge relevance to the target role from its title, company and text:
- "relevant": the same job as the target role (any seniority, any title wording; e.g. for
  Data Analyst: "Analyst - Data & Reporting", "Senior Data Analyst", "Product Analyst" if the work
  is data analysis);
- "adjacent": a related but different job (e.g. Business Analyst, Data Engineer, Data Scientist
  or Data Governance / Data Management Analyst for a Data Analyst search). People managers and
  directors of the function (e.g. "Software Engineering Manager", "Director, Software Engineering")
  are adjacent unless the target role is itself a manager;
- "off_target": a different profession, or not a real vacancy: recruiter, training or gig ads,
  such as part-time "AI trainer" or "expert contributor" tasks that rate a model's code.
Then list the concrete skills it requires or prefers: tools, technologies,
languages, methods, certifications, and named domain skills (e.g. "SQL", "Power BI",
"AutoCAD", "Stakeholder management"). Use the common canonical name
("PostgreSQL" not "Postgres", "Excel" not "MS Excel"). List each skill once per posting.
Skip generic filler ("team player", "hard working", "good attitude").
Set pay_period only if the text states it (per hour/day/month/year); else "unknown".
Return one entry per posting, using its exact posting_id. Descriptions are truncated:
extract only what is present, never guess."""

BRIEF_SYSTEM = """You are a talent-market analyst writing a brief for a recruitment client.
You are given EVIDENCE items computed from real job postings. Every number you write
must appear in an evidence item; do not compute or invent new numbers.

Write:
- summary: 2-3 sentences on this role's market in this location.
- insights: 4-7 findings, each based on exactly one evidence_id, phrased as what it means
  for hiring (e.g. "Pay transparency is low: only 18% of ads list salary, so a visible
  salary band will stand out."). Cover demand, pay and skills when evidence exists.
- suggested_job_title: the clearest title for the ad, ideally one that appears in the titles evidence.
- lead_skills: 3-6 skills from the skills evidence to lead the job description with.
- salary_rationale: one line. `salary_band_status` decides what you may say: "recommended" = a
  band can be advised; "indicative" = call it indicative only and say it needs validation;
  "withheld" = no band can be advised, say pay data is too thin.
- hiring_outlook: exactly one label with a one-line reason citing evidence. The data shows
  employer DEMAND only, not candidate supply: phrase the reason as what demand signals suggest.
  The ad_age evidence (ads still open after 21+ days) is the closest fill-difficulty signal;
  use it, but never claim talent is scarce or plentiful as an observed fact.
  * Favourable - plenty of talent relative to demand; standard pay is competitive
    (e.g. moderate posting volume, broad/common skills, many older postings still open).
  * Competitive - many employers chasing the same profile; pay and ad quality matter
    (e.g. high volume, many distinct employers, a large share posted in the last 7 days).
  * Hard to fill - scarce talent or high demand; expect long time-to-hire or premium pay
    (e.g. specialised skill mix, high pay, or very few postings for a niche profile).
Be specific and plain. If evidence is thin, say so rather than overstating.
Match each insight's wording to its evidence item's confidence: for a Low item, say the
sample is small and avoid strong words such as "foundational", "most" or "clearly"."""
