"""Finding, cleaning, de-duplicating and ranking job postings.

Sources are limited to channels that allow automated reading:
  * Greenhouse, Lever and Ashby public job-board APIs (many tech employers use them)
  * Job-alert emails that LinkedIn, Indeed, SimplyHired, CareerBeacon and Job Bank
    send to your inbox (read over IMAP, so HireSignal never scrapes those sites)
  * Postings you paste in yourself (`hiresignal add`)
"""
from __future__ import annotations

import email
import hashlib
import html
import imaplib
import json
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from email.header import decode_header
from html.parser import HTMLParser

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Job:
    source: str
    company: str
    title: str
    location: str = ""
    url: str = ""
    description: str = ""
    requirements: str = ""
    benefits: str = ""
    company_profile: str = ""
    salary: str = ""
    posted_at: str = ""
    company_site: str = ""
    contact_email: str = ""
    work_model: str = ""          # onsite / hybrid / remote / "" (unknown)
    province: str = ""            # two-letter code when known
    country: str = ""
    skills: list[str] = field(default_factory=list)
    years_required: int | None = None
    tier: int = 0
    match: float = 0.0
    fraud_level: str = ""
    fraud_score: int = 0
    fraud_reasons: list[str] = field(default_factory=list)
    lead_only: bool = False       # came from an alert email: description must be pasted in before tailoring

    @property
    def id(self) -> str:
        key = f"{norm(self.company)}|{norm(self.title)}|{norm(self.location)}"
        return hashlib.sha1(key.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["id"] = self.id
        return d


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def company_key(s: str) -> str:
    """'Example Co.', 'ExampleCo Inc' and 'EXAMPLECO' are the same employer."""
    s = re.sub(r"\b(inc|incorporated|ltd|limited|llc|corp|corporation)\b\.?", " ", (s or "").lower())
    return re.sub(r"[^a-z0-9]", "", s) or norm(s)


class _Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("p", "br", "li", "div", "h1", "h2", "h3", "h4", "tr"):
            self.parts.append("\n")
        if tag == "li":
            self.parts.append("• ")

    def handle_data(self, data):
        self.parts.append(data)


def html_to_text(s: str) -> str:
    if not s:
        return ""
    p = _Text()
    p.feed(html.unescape(s))
    text = "".join(p.parts)
    return re.sub(r"\n\s*\n+", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()


# ---------------- sources ----------------
def _get_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "HireSignal/1.0 (personal job search tool)"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def from_greenhouse(board: str, company: str = "", data: dict | None = None) -> list[Job]:
    """https://boards-api.greenhouse.io/v1/boards/<board>/jobs?content=true"""
    data = data or _get_json(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true")
    out = []
    for j in data.get("jobs", []):
        out.append(Job("greenhouse", company or board, j.get("title", ""), (j.get("location") or {}).get("name", ""),
                       j.get("absolute_url", ""), html_to_text(j.get("content", "")), posted_at=j.get("updated_at", "")))
    return out


def from_lever(board: str, company: str = "", data: list | None = None) -> list[Job]:
    """https://api.lever.co/v0/postings/<board>?mode=json"""
    data = data if data is not None else _get_json(f"https://api.lever.co/v0/postings/{board}?mode=json")
    out = []
    for j in data:
        cats = j.get("categories") or {}
        lists = "\n".join(f"{l.get('text', '')}\n{html_to_text(l.get('content', ''))}" for l in j.get("lists", []))
        posted = ""
        if j.get("createdAt"):
            posted = datetime.fromtimestamp(j["createdAt"] / 1000, tz=timezone.utc).date().isoformat()
        wm = {"onsite": "onsite", "hybrid": "hybrid", "remote": "remote"}.get(str(j.get("workplaceType", "")).lower(), "")
        out.append(Job("lever", company or board, j.get("text", ""), cats.get("location", ""), j.get("hostedUrl", ""),
                       j.get("descriptionPlain", "") or html_to_text(j.get("description", "")), requirements=lists,
                       posted_at=posted, work_model=wm))
    return out


def from_ashby(board: str, company: str = "", data: dict | None = None) -> list[Job]:
    """https://api.ashbyhq.com/posting-api/job-board/<board>?includeCompensation=true"""
    data = data or _get_json(f"https://api.ashbyhq.com/posting-api/job-board/{board}?includeCompensation=true")
    out = []
    for j in data.get("jobs", []):
        wm = "remote" if j.get("isRemote") else {"OnSite": "onsite", "Hybrid": "hybrid", "Remote": "remote"}.get(j.get("workplaceType", ""), "")
        comp = (j.get("compensation") or {}).get("compensationTierSummary", "") or ""
        out.append(Job("ashby", company or board, j.get("title", ""), j.get("location", ""), j.get("jobUrl", ""),
                       j.get("descriptionPlain", "") or html_to_text(j.get("descriptionHtml", "")),
                       salary=comp, posted_at=(j.get("publishedAt") or "")[:10], work_model=wm))
    return out


SOURCE_FUNCS = {"greenhouse": from_greenhouse, "lever": from_lever, "ashby": from_ashby}

# Alert-email senders and the link patterns that point at a job
ALERT_LINKS = [
    ("linkedin", re.compile(r"https://[\w.]*linkedin\.com/(?:comm/)?jobs/view/\d+")),
    ("indeed", re.compile(r"https://[\w.]*indeed\.(?:com|ca)/(?:rc/clk|viewjob|pagead/clk)[^\s\"'<>]*")),
    ("simplyhired", re.compile(r"https://[\w.]*simplyhired\.(?:com|ca)/job/[^\s\"'<>]*")),
    ("careerbeacon", re.compile(r"https://[\w.]*careerbeacon\.com/[^\s\"'<>]*job[^\s\"'<>]*")),
    ("jobbank", re.compile(r"https://[\w.]*jobbank\.gc\.ca/jobsearch/jobposting/\d+")),
]


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._href, self._buf = None, []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self._href, self._buf = dict(attrs).get("href"), []

    def handle_data(self, data):
        if self._href is not None:
            self._buf.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._href:
            self.links.append((self._href, " ".join("".join(self._buf).split())))
            self._href = None


def parse_alert_email(html_body: str, sender: str = "") -> list[Job]:
    """Pull job leads (title, company, location, link) out of a job-alert email.

    Alert emails usually render each job as a link whose text is the title,
    followed by short lines for company and location. We take the link text as
    the title and the next two non-empty text lines as company and location.
    """
    p = _Links()
    p.feed(html_body)
    text_lines = [l.strip() for l in html_to_text(html_body).splitlines() if l.strip()]
    jobs, seen = [], set()
    for href, label in p.links:
        for site, rx in ALERT_LINKS:
            m = rx.match(href or "")
            if not m or not label or len(label) < 4:
                continue
            url = m.group(0).split("?")[0] if site in ("linkedin", "jobbank") else href
            if url in seen:
                break
            seen.add(url)
            company = location = ""
            try:
                i = next(k for k, l in enumerate(text_lines) if l == label)
                rest = [l for l in text_lines[i + 1:i + 4] if l != label]
                company = rest[0] if rest else ""
                location = rest[1] if len(rest) > 1 else ""
            except StopIteration:
                pass
            jobs.append(Job(site, company, label, location, url, lead_only=True))
            break
    return jobs


def from_imap(host: str, user: str, password: str, days: int = 3, folder: str = "INBOX") -> list[Job]:
    """Read recent job-alert emails over IMAP (use a Gmail *app password*, not your real password)."""
    senders = ["jobalerts-noreply@linkedin.com", "jobs-noreply@linkedin.com", "alert@indeed.com",
               "noreply@simplyhired.com", "careerbeacon", "jobbank"]
    since = (datetime.now() - timedelta(days=days)).strftime("%d-%b-%Y")
    jobs: list[Job] = []
    with imaplib.IMAP4_SSL(host) as M:
        M.login(user, password)
        M.select(folder, readonly=True)
        for s in senders:
            typ, data = M.search(None, f'(SINCE {since} FROM "{s}")')
            for num in (data[0].split() if typ == "OK" else []):
                _, msg_data = M.fetch(num, "(RFC822)")
                msg = email.message_from_bytes(msg_data[0][1])
                for part in msg.walk():
                    if part.get_content_type() == "text/html":
                        body = part.get_payload(decode=True).decode(part.get_content_charset() or "utf-8", "replace")
                        jobs.extend(parse_alert_email(body, s))
    return jobs


# ---------------- cleaning ----------------
HRM = re.compile(r"\b(halifax|dartmouth|bedford|sackville|cole harbour|timberlea|fall river|eastern passage|goffs|"
                 r"hammonds plains|clayton park|spryfield|burnside|waverley|porters lake|tantallon|beaver bank|hrm)\b", re.I)
NS = re.compile(r"(nova scotia|,\s*ns\b|\bns,|truro|sydney, ns|wolfville|kentville|antigonish|yarmouth|bridgewater|"
                r"new glasgow|lunenburg|amherst|enfield|stellarton|\bns$)", re.I)
PROVINCES = {"ab": "alberta", "bc": "british columbia", "mb": "manitoba", "nb": "new brunswick", "nl": "newfoundland",
             "ns": "nova scotia", "nt": "northwest territories", "nu": "nunavut", "on": "ontario", "pe": "prince edward island",
             "qc": "quebec", "sk": "saskatchewan", "yt": "yukon"}
CANADA_CITIES = re.compile(r"\b(toronto|ottawa|montreal|vancouver|calgary|edmonton|winnipeg|waterloo|kitchener|quebec|"
                           r"moncton|fredericton|saint john|st\.? john's|charlottetown|regina|saskatoon|victoria|mississauga)\b", re.I)
OUTSIDE = re.compile(r"\b(united states|usa|u\.s\.|us only|uk|united kingdom|india|europe|emea|apac|germany|"
                     r"new york|san francisco|seattle|austin|london|bangalore|bengaluru)\b", re.I)

SKILL_VOCAB = [
    "python", "java", "javascript", "typescript", "sql", "php", "c#", "c++", "go", "ruby", "kotlin", "swift",
    "react", "react native", "angular", "vue", "node.js", "express", "flask", "django", "fastapi", ".net", "spring",
    "html", "css", "rest", "graphql", "microservices", "aws", "azure", "gcp", "lambda", "s3", "dynamodb", "ec2",
    "docker", "kubernetes", "terraform", "ci/cd", "git", "linux", "postgresql", "mysql", "mongodb", "redis",
    "firebase", "pandas", "numpy", "scikit-learn", "pytorch", "tensorflow", "machine learning", "deep learning",
    "nlp", "llm", "rag", "langchain", "data analysis", "tableau", "power bi", "excel", "etl", "airflow", "dbt",
    "spark", "kafka", "agile", "scrum", "jira", "figma", "wcag", "accessibility", "sagemaker", "bedrock",
    "next.js", "jquery", "redux", "bootstrap", "wordpress", "cloudformation", "cloudwatch", "sqs", "eventbridge",
    "api gateway", "step functions", "kms", "sns", "splunk", "datadog", "iis", "apache", "lamp", "vite", "npm",
    "confluence", "visual studio code", "vs code", "adobe xd", "photoshop", "illustrator", "ms sql", "sql server",
    "coldfusion", "matplotlib", "seaborn", "feature engineering", "regression", "classification", "eda",
    "system design", "code review", "unit testing", "testing", "object-oriented", "oop", "api", "mobile",
    "ios", "android", "app store", "testflight", "power automate", "sharepoint", "playwright",
]


def detect_work_model(job: Job) -> str:
    if job.work_model:
        return job.work_model
    blob = f"{job.title} {job.location} {job.description[:3000]}".lower()
    if re.search(r"\bhybrid\b", blob):
        return "hybrid"
    if re.search(r"\b(fully remote|100% remote|remote[- ]first|work from anywhere|remote \(canada\)|remote,? canada|remote)\b", f"{job.title} {job.location}".lower()):
        return "remote"
    if re.search(r"\b(on[- ]?site|in[- ]office|in person)\b", blob):
        return "onsite"
    if re.search(r"\bremote\b", blob):
        return "remote"
    return ""


def detect_place(job: Job) -> tuple[str, str]:
    loc = f"{job.location}".strip()
    low = loc.lower()
    if HRM.search(low) or NS.search(low):
        return "NS", "Canada"
    for code, name in PROVINCES.items():
        if re.search(rf"(,\s*{code}\b|\b{name}\b)", low):
            return code.upper(), "Canada"
    if CANADA_CITIES.search(low) or "canada" in low:
        return "", "Canada"
    if OUTSIDE.search(low):
        return "", "Other"
    return "", ""


ALIASES = [(r"\bhtml5\b", "html"), (r"\bcss3\b", "css"), (r"\bvue(\.js|js)\b", "vue"), (r"\bnodejs\b", "node.js"),
           (r"\breactjs\b", "react"), (r"\bpostgres\b", "postgresql"), (r"\bk8s\b", "kubernetes"), (r"\bsklearn\b", "scikit-learn"),
           (r"\brestful\b", "rest"), (r"\bnext\.?js\b", "next.js")]


def extract_skills(text: str) -> list[str]:
    low = f" {text.lower()} "
    for rx, rep in ALIASES:
        low = re.sub(rx, rep, low)
    found = []
    for s in SKILL_VOCAB:
        pat = re.escape(s)
        if re.search(rf"(?<![a-z0-9]){pat}(?![a-z0-9])", low):
            found.append(s)
    return found


YEARS = re.compile(r"(\d{1,2})\s*\+?\s*(?:-|to|–)?\s*(?:\d{1,2})?\s*\+?\s*(?:years?|yrs?)\.?\s*(?:of\s+)?"
                   r"(?:\w+[\s,/-]+){0,5}?(?:experience|exp\b|in (?:a|an|the)? ?(?:similar|related|professional|software|development))", re.I)


def extract_years(text: str) -> int | None:
    """Years of experience the job asks for ("5+ years of professional experience" -> 5).
    Only counts years tied to experience, so "founded 30 years ago" or "a 2-year contract" don't count."""
    nums = [int(x) for x in YEARS.findall(text or "") if 0 < int(x) < 25]
    return min(nums) if nums else None


# Titles that are above your level whatever the posting says about years
LEADERSHIP = re.compile(r"\b(principal|staff|director|head of|vice president|vp|chief|cto|manager|team lead|tech(nical)? lead|"
                        r"lead (developer|engineer|software|data|ai|ml)|engineering lead|architect)\b", re.I)
SENIOR_WORD = re.compile(r"\b(senior|sr\.?)\b", re.I)


def level_check(job: Job, max_years: int = 5) -> tuple[bool, str]:
    """(fits, reason). Fits = the role is at your level: up to `max_years` years asked, no leadership title,
    and a "Senior" title only when the posting asks for no more than `max_years` years."""
    t = job.title or ""
    if LEADERSHIP.search(t):
        return False, f"leadership/architect title ({LEADERSHIP.search(t).group(0)})"
    y = job.years_required
    if y and y > max_years:
        return False, f"asks for {y}+ years of experience"
    if SENIOR_WORD.search(t) and y is None and re.search(r"\b(mentor|lead a team|people leader|direct reports)\b", job.description or "", re.I):
        return False, "senior role that manages or mentors a team"
    return True, ""


def _has_word(text: str, kw: str) -> bool:
    kw = kw.strip().lower()
    return bool(kw) and re.search(r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])", text) is not None


def rules_check(job: Job, s: dict) -> tuple[bool, str]:
    """Your own filters (set in Settings or by asking HireSignal): level, words, companies, places."""
    ok, why = level_check(job, int(s.get("max_years_required", 5) or 5))
    if not ok:
        return False, why
    title = (job.title or "").lower()
    if s.get("hide_senior_titles") and SENIOR_WORD.search(title):
        return False, "Senior title (your rule: hide all Senior roles)"
    text = f"{title}\n{(job.description or '').lower()}\n{(job.requirements or '').lower()}"
    for kw in s.get("exclude_title_words") or []:
        if _has_word(title, kw):
            return False, f'title has "{kw}" (your rule)'
    for kw in s.get("exclude_keywords") or []:
        if _has_word(text, kw):
            return False, f'mentions "{kw}" (your rule)'
    ck = company_key(job.company or "")
    for c in s.get("blocked_companies") or []:
        if ck and (company_key(c) == ck or (len(c) > 3 and c.lower() in (job.company or "").lower())):
            return False, f"company {job.company} (your rule)"
    allowed = s.get("allowed_tiers")
    if allowed:
        t = tier(job)
        if t not in allowed and t != 0:
            return False, f"location ({TIER_NAMES.get(t, t)}) not in the places you chose"
    return True, ""


def clean(job: Job) -> Job:
    job.title = " ".join(job.title.split())
    job.company = " ".join(job.company.split())
    job.description = job.description.strip()
    job.work_model = detect_work_model(job)
    job.province, job.country = detect_place(job)
    full = f"{job.title}\n{job.description}\n{job.requirements}"
    job.skills = extract_skills(full)
    job.years_required = extract_years(f"{job.description}\n{job.requirements}")
    if not job.salary:
        m = re.search(r"\$\s?\d[\d,]{3,}(?:\.\d+)?\s*(?:-|to|–)\s*\$?\s?\d[\d,]{3,}", full)
        job.salary = m.group(0) if m else ""
    return job


def dedupe(jobs: list[Job]) -> list[Job]:
    """Same job posted on several sites: keep the copy with the longest description."""
    kept: list[Job] = []
    for j in sorted(jobs, key=lambda x: -len(x.description)):
        dup = False
        for k in kept:
            if company_key(j.company) == company_key(k.company) and SequenceMatcher(None, norm(j.title), norm(k.title)).ratio() > 0.9:
                if not j.location or not k.location or norm(j.location)[:6] == norm(k.location)[:6]:
                    dup = True
                    break
        if not dup:
            kept.append(j)
    return kept


# ---------------- ranking ----------------
EXCLUDED = 9
TIER_NAMES = {1: "Halifax, remote", 2: "Halifax, hybrid", 3: "Halifax, on-site", 4: "Near Halifax", 5: "Nova Scotia, remote",
              6: "Nova Scotia, on-site", 7: "Remote, other province", 0: "Location unknown", EXCLUDED: "Outside your areas"}
# Commutable from Halifax but outside the municipality (East Hants, West Hants, Chester, Stewiacke area)
NEAR_HFX = re.compile(r"\b(elmsdale|enfield|lantz|milford|mount uniacke|windsor|falmouth|hantsport|chester|hubbards|stewiacke|"
                      r"shubenacadie|musquodoboit|east hants|west hants|nine mile river|brooklyn)\b", re.I)


def tier(job: Job) -> int:
    """Location order: 1 Halifax remote, 2 Halifax hybrid, 3 Halifax on-site, 4 near Halifax, 5 NS remote,
    6 NS on-site/hybrid, 7 remote from another province. Everything else (on-site or hybrid in another
    province, or outside Canada) is EXCLUDED and never shown."""
    loc = job.location or ""
    remote = job.work_model == "remote"
    if job.country == "Other":
        return EXCLUDED
    if HRM.search(loc):
        return 1 if remote else 2 if job.work_model == "hybrid" else 3
    if NEAR_HFX.search(loc):
        return 4
    if job.province == "NS":
        return 5 if remote else 6
    if remote:
        return 7
    if not loc.strip():
        return 0
    return EXCLUDED


def rank(jobs: list[Job], resume_text: str, my_skills: list[str], my_years: float = 4.0) -> list[Job]:
    """Score skill match (0-100) and sort by tier, then match."""
    if not jobs:
        return jobs
    docs = [f"{j.title} {j.title} {j.description} {j.requirements}" for j in jobs]
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    m = vec.fit_transform(docs + [resume_text])
    sims = cosine_similarity(m[-1], m[:-1]).ravel()
    mine = {s.lower() for s in my_skills}
    for j, sim in zip(jobs, sims):
        j.tier = tier(j)
        need = set(j.skills)
        overlap = len(need & mine) / len(need) if need else 0.5
        score = 55 * overlap + 45 * min(1.0, sim / 0.35)
        if j.years_required and j.years_required > my_years + 1:
            score -= min(25, 6 * (j.years_required - my_years - 1))   # e.g. "8+ years" when you have about 4
        j.match = round(max(0.0, min(100.0, score)), 1)
    return sorted(jobs, key=lambda j: (j.fraud_level == "High", j.tier, -j.match))
