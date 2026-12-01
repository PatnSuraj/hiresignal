"""Job-search APIs (Adzuna, Jooble) and full-description lookup.

Both APIs are free with a key and return many sources at once (company sites, job boards, recruiters),
so HireSignal doesn't need to log in to SimplyHired, Indeed or LinkedIn.

They only return a short summary of each job, so `enrich()` opens the job's own page once and reads
the full description, preferring the structured JobPosting data most careers sites publish for Google.
Pages on sites that forbid automated access (LinkedIn, Indeed, Glassdoor, SimplyHired) are never opened:
those jobs keep their summary and land in "Needs details" if they score well.
"""
from __future__ import annotations

import json
import re
import urllib.parse
import time
import urllib.request
from datetime import datetime

from .jobs import Job, html_to_text

UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0.0.0 Safari/537.36")
NO_FETCH = ("linkedin.com", "indeed.", "glassdoor.", "simplyhired.", "ziprecruiter.", "monster.")

REMOTE_WORDS = {"remote", "remote canada", "canada (remote)", "anywhere in canada"}


def _http(url: str, data: bytes | None = None, headers: dict | None = None, timeout: int = 25):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.geturl(), r.read().decode(r.headers.get_content_charset() or "utf-8", "replace")


# ---------------- Adzuna ----------------
def adzuna_url(app_id: str, app_key: str, what: str, where: str, page: int = 1, max_days: int = 7,
               per_page: int = 50, country: str = "ca") -> str:
    q = {"app_id": app_id, "app_key": app_key, "what": what, "results_per_page": per_page,
         "max_days_old": max_days, "sort_by": "date", "content-type": "application/json"}
    if where.lower() in REMOTE_WORDS:
        q["what"] = f"{what} remote"
        q["where"] = "Canada"
    else:
        q["where"] = where
        if "," in where:
            q["distance"] = 40      # km around a city: Halifax covers HRM, Bedford, Dartmouth, Sackville, Elmsdale
    return f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}?" + urllib.parse.urlencode(q)


def parse_adzuna(data: dict, remote_search: bool = False) -> list[Job]:
    out = []
    for r in data.get("results", []):
        sal = ""
        if r.get("salary_min") and not r.get("salary_is_predicted") in ("1", 1, True):
            lo, hi = int(float(r["salary_min"])), int(float(r.get("salary_max") or r["salary_min"]))
            sal = f"${lo:,}" + (f" - ${hi:,}" if hi != lo else "")
        j = Job("adzuna", (r.get("company") or {}).get("display_name", ""), html_to_text(r.get("title", "")),
                (r.get("location") or {}).get("display_name", ""), r.get("redirect_url", ""),
                html_to_text(r.get("description", "")), salary=sal, posted_at=(r.get("created") or "")[:10])
        if remote_search and re.search(r"\bremote\b", f"{j.title} {j.description}", re.I):
            j.work_model = "remote"
        out.append(j)
    return out


def plan(roles: list[str], locations: list[str], cap: int, offset: int = 0) -> tuple[list[tuple[str, str]], int]:
    """Which (role, place) searches to run this time. Halifax searches run every time; the others take turns,
    so every combination is covered over a day without going over the API's limit."""
    pairs = [(r, l) for l in locations for r in roles]
    first = [p for p in pairs if "halifax" in p[1].lower()][:cap]
    rest = [p for p in pairs if p not in first]
    room = max(0, cap - len(first))
    if rest and room:
        offset %= len(rest)
        take = (rest[offset:] + rest[:offset])[:room]
        return first + take, (offset + room) % len(rest)
    return first, 0


def _wait_turn(budget, sleep, gap: float):
    if budget is None:
        return
    for _ in range(30):                     # never more than the per-minute limit
        if not budget.must_wait():
            break
        sleep(5)
    if budget.used_this_run:
        sleep(gap)


def adzuna(app_id: str, app_key: str, roles: list[str], locations: list[str], max_days: int = 7,
           budget=None, sleep=time.sleep, offset: int = 0, http=None) -> tuple[list[Job], list[str]]:
    from .limits import LIMITS, http_code
    http = http or _http
    jobs, errors = [], []
    cap = budget.lim["per_run"] if budget else len(roles) * len(locations)
    pairs, nxt = plan(roles, locations, cap, offset)
    for role, loc in pairs:
        if budget:
            ok, why = budget.allow()
            if not ok:
                if budget.paused():
                    errors.append(f"Adzuna paused: {why}")
                break
        _wait_turn(budget, sleep, LIMITS["adzuna"]["gap"])
        try:
            if budget:
                budget.record()
            _, body = http(adzuna_url(app_id, app_key, role, loc, max_days=max_days))
            jobs += parse_adzuna(json.loads(body), loc.lower() in REMOTE_WORDS)
        except Exception as e:
            code = http_code(e)
            errors.append(f"Adzuna '{role}' in {loc}: {e.__class__.__name__}: {e}"[:200])
            if code in (401, 403, 429):                     # wrong key or over the limit: stop and pause
                if budget:
                    budget.pause(f"Adzuna refused the key ({code})")
                break
    if budget is not None:
        budget.next_offset = nxt
    return jobs, errors


# ---------------- Jooble ----------------
JOOBLE_HOSTS = ("https://ca.jooble.org", "https://jooble.org")


def jooble_body(role: str, where: str, page: int = 1) -> dict:
    remote = where.lower() in REMOTE_WORDS
    return {"keywords": f"{role} remote" if remote else role, "location": "Canada" if remote else where,
            "radius": "40" if (not remote and "," in where) else "0", "page": page, "ResultOnPage": 50}


def parse_jooble(data: dict, remote_search: bool = False) -> list[Job]:
    out = []
    for r in data.get("jobs", []):
        j = Job("jooble", r.get("company", "") or "", html_to_text(r.get("title", "")), r.get("location", "") or "",
                r.get("link", ""), html_to_text(r.get("snippet", "")), salary=r.get("salary", "") or "",
                posted_at=(r.get("updated") or "")[:10])
        if remote_search and re.search(r"\bremote\b", f"{j.title} {j.location} {j.description}", re.I):
            j.work_model = "remote"
        out.append(j)
    return out


def jooble_post(key: str, body: dict, host: str, http=None) -> str:
    _, txt = (http or _http)(f"{host}/api/{key}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return txt


def jooble(key: str, roles: list[str], locations: list[str], host: str | None = None, budget=None,
           sleep=time.sleep, offset: int = 0, http=None) -> tuple[list[Job], list[str]]:
    """host: the Jooble site this key is known to work on (remembered after the first success).
    A Canadian key is only valid on ca.jooble.org; sending it to jooble.org returns 403, so a working host is
    never swapped for another, and a 429 (daily limit) is never retried elsewhere."""
    from .limits import LIMITS, http_code
    jobs, errors = [], []
    cap = budget.lim["per_run"] if budget else len(roles) * len(locations)
    pairs, nxt = plan(roles, locations, cap, offset)
    hosts = [host] if host else list(JOOBLE_HOSTS)
    for role, loc in pairs:
        if budget:
            ok, why = budget.allow()
            if not ok:
                if budget.paused():
                    errors.append(f"Jooble paused: {why}")
                break
        _wait_turn(budget, sleep, LIMITS["jooble"]["gap"])
        body = jooble_body(role, loc)
        last = None
        for h in hosts:
            try:
                if budget:
                    budget.record()
                txt = jooble_post(key, body, h, http)
                jobs += parse_jooble(json.loads(txt), loc.lower() in REMOTE_WORDS)
                if len(hosts) > 1:
                    hosts = [h]              # found the site this key belongs to: use only that one
                last = None
                break
            except Exception as e:
                last = e
                if http_code(e) != 403:      # only a 403 means "wrong site for this key"
                    break
        if last is not None:
            code = http_code(last)
            errors.append(f"Jooble '{role}' in {loc}: {last.__class__.__name__}: {last}"[:200])
            if code in (403, 429):
                if budget:
                    budget.pause("Jooble daily limit reached (429)" if code == 429 else "Jooble refused the key (403)",
                                 None if code == 429 else 24)
                break
    if budget is not None:
        budget.next_offset = nxt
        budget.host = hosts[0] if len(hosts) == 1 else None
    return jobs, errors


# ---------------- full description ----------------
def can_fetch(url: str) -> bool:
    host = urllib.parse.urlparse(url or "").netloc.lower()
    return bool(host) and not any(b in host for b in NO_FETCH)


def _jsonld_posting(html: str) -> dict | None:
    for block in re.findall(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', html, re.S | re.I):
        try:
            data = json.loads(block.strip())
        except Exception:
            continue
        items = data if isinstance(data, list) else data.get("@graph", [data]) if isinstance(data, dict) else []
        for it in items:
            if isinstance(it, dict) and "JobPosting" in str(it.get("@type", "")):
                return it
    return None


def _main_text(html: str) -> str:
    html = re.sub(r"(?is)<(script|style|nav|header|footer|noscript|svg|form)[^>]*>.*?</\1>", " ", html)
    blocks = re.split(r"(?i)</(?:div|section|article|main)>", html)
    best = max(blocks, key=lambda b: len(re.sub(r"<[^>]+>", "", b)), default="")
    return html_to_text(best)[:12000]


def enrich(job: Job, fetch=None) -> bool:
    """Replace a short summary with the full posting from the job's own page. Returns True if improved."""
    if not can_fetch(job.url):
        return False
    try:
        final_url, html = (fetch or _http)(job.url)
    except Exception:
        return False
    if not can_fetch(final_url):            # redirected to a site we don't read
        job.url = final_url
        return False
    job.url = final_url
    p = _jsonld_posting(html)
    if p:
        desc = html_to_text(p.get("description", ""))
        if len(desc) > len(job.description):
            job.description = desc
        org = p.get("hiringOrganization") or {}
        if isinstance(org, dict):
            job.company = job.company or org.get("name", "")
            same = org.get("sameAs") or org.get("url") or ""
            if isinstance(same, list):
                same = same[0] if same else ""
            if str(same).startswith("https://"):
                job.company_site = job.company_site or same
        if "TELECOMMUTE" in str(p.get("jobLocationType", "")).upper():
            job.work_model = "remote"
        base = p.get("baseSalary") or {}
        if isinstance(base, dict) and not job.salary:
            v = base.get("value") or {}
            if isinstance(v, dict) and (v.get("minValue") or v.get("value")):
                lo, hi = v.get("minValue") or v.get("value"), v.get("maxValue")
                unit = str(v.get("unitText", "")).lower()
                job.salary = f"${float(lo):,.0f}" + (f" - ${float(hi):,.0f}" if hi else "") + (f" per {unit}" if unit and unit != "year" else "")
        job.posted_at = job.posted_at or str(p.get("datePosted", ""))[:10]
        return len(desc) > 300
    text = _main_text(html)
    if len(text) > max(600, len(job.description) * 2):
        job.description = text
        return True
    return False


def age_days(posted: str) -> int | None:
    try:
        return (datetime.now().date() - datetime.fromisoformat(posted[:10]).date()).days
    except Exception:
        return None
