"""Recruiters & direct outreach: who is hiring tech people around Halifax, and how to reach them.

Three sources, all public:
1. Your own job data. Staffing agencies that posted Halifax / Nova Scotia tech jobs (Adzuna, Jooble, email alerts),
   with any contact email or phone printed in the posting itself.
2. Employers with recent Halifax-area postings: pitching them directly means competing with fewer people than
   a big job board, and it reaches roles that are about to open.
3. A web search (with your Anthropic key) for Halifax tech recruiters, keeping only business contact details that
   the firm publishes itself, each with the page it came from.

It never scrapes LinkedIn or personal profiles, and it never sends anything: you get a short pitch to copy into
your own email, and a follow-up reminder when you mark someone as contacted.
"""
from __future__ import annotations

import json
import os
import re
from datetime import date, datetime, timedelta

from .jobs import company_key, extract_skills
from .store import add_days

# Firms with a Halifax presence that recruit for technology roles (checked Dec 2026; confirm on their site).
STARTER = [
    {"name": "Robert Half (Technology)", "website": "https://www.roberthalf.com/ca/en/technology",
     "focus": "IT and technology placements, contract and permanent; lists Halifax tech jobs",
     "contact_page": "https://www.roberthalf.com/ca/en/jobs/all/halifax-ns", "phone": ""},
    {"name": "Randstad (Halifax)", "website": "https://randstad.ca/locations/halifax-nova-scotia_1114",
     "focus": "Staffing agency with a Halifax branch; IT jobs in Halifax",
     "contact_page": "https://www.randstad.com/jobs/canada/s-information-technology/nova-scotia/halifax/l-english/", "phone": ""},
    {"name": "Aplin", "website": "https://www.aplin.com/locations-halifax/",
     "focus": "Recruitment firm with IT recruitment; Halifax team", "contact_page": "https://www.aplin.com/contact-us/",
     "phone": "(902) 461-1616"},
    {"name": "Insight Global (Halifax)", "website": "https://insightglobal.com/locations/nova-scotia/staffing-agency-halifax-ns/",
     "focus": "Staffing agency with IT staffing in Halifax", "contact_page": "https://insightglobal.com/contact/",
     "phone": "855-485-8853"},
    {"name": "Targeted Talent", "website": "https://clutch.co/profile/targeted-talent",
     "focus": "Recruitment firm that hires technical recruiters in Halifax", "contact_page": "", "phone": ""},
    {"name": "KBRS & Meridia Recruitment Solutions", "website": "https://business.halifaxchamber.com/list/member/kbrs-meridia-recruitment-solutions-3705",
     "focus": "Halifax recruitment firm (mostly business, HR and management roles; some tech)", "contact_page": "", "phone": ""},
    {"name": "Digital Nova Scotia job portal", "website": "https://digitalnovascotia.com",
     "focus": "Nova Scotia's tech industry association; member companies post jobs here", "contact_page": "", "phone": ""},
]

AGENCY_NAMES = re.compile(
    r"\b(robert half|randstad|aplin|insight global|procom|teksystems|tek systems|hays|kelly services|adecco|manpower|"
    r"experis|design group|ian martin|meridia|kbrs|targeted talent|s\.?i\.? systems|bluestone|modis|akkodis|altis|"
    r"recruit\w*|staffing|personnel|talent (?:group|partners|solutions)|headhunt\w*|search group|placement)\b", re.I)
CLIENT_TEXT = re.compile(r"\b(our client|on behalf of (?:our|a|one of our) clients?|our valued client|a client of ours|"
                         r"we are recruiting for|we're recruiting for|recruitment agency|staffing agency|contract-to-hire)\b", re.I)
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE = re.compile(r"(?<!\d)(?:\+?1[\s.-]?)?\(?([2-9]\d{2})\)?[\s.-]?(\d{3})[\s.-]?(\d{4})(?!\d)")
SKIP_EMAIL = re.compile(r"noreply|no-reply|donotreply|privacy|accommodat|example\.|unsubscribe|support@|info@indeed|adzuna|jooble", re.I)
NS_TIERS = {1, 2, 3, 4, 5, 6}
TECH = re.compile(r"\b(develop|engineer|software|data|analyst|machine learning|\bml\b|\bai\b|cloud|devops|web|full.?stack|"
                  r"python|java|programm|it\b|technolog|qa|test|cyber|systems)\w*", re.I)


def rid(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", company_key(name) or name.lower()).strip("-")[:60] or "unknown"


def _contacts(text: str) -> tuple[list[str], list[str]]:
    emails = sorted({e for e in EMAIL.findall(text or "") if not SKIP_EMAIL.search(e)})[:3]
    phones = sorted({f"({a}) {b}-{c}" for a, b, c in PHONE.findall(text or "")})[:2]
    return emails, phones


def from_jobs(rows: list[dict], days: int = 60) -> tuple[list[dict], list[dict]]:
    """(agencies, employers) built from saved postings in Nova Scotia."""
    since = (date.today() - timedelta(days=days)).isoformat()
    agencies, employers = {}, {}
    for r in rows:
        j = r["job"]
        name = (j.get("company") or "").strip()
        if not name or name.lower() in ("confidential", "undisclosed", "company"):
            continue
        if r["tier"] not in NS_TIERS:
            continue
        if (r.get("found_at") or "9999")[:10] < since and r["status"] not in ("applied",):
            continue
        desc = j.get("description") or ""
        is_agency = bool(AGENCY_NAMES.search(name)) or bool(CLIENT_TEXT.search(desc))
        if not is_agency and not TECH.search(j.get("title") or ""):
            continue
        book = agencies if is_agency else employers
        k = rid(name)
        e = book.setdefault(k, {"id": k, "name": name, "kind": "agency" if is_agency else "employer", "roles": [],
                                "emails": [], "phones": [], "website": "", "source": "Your job search results",
                                "last_seen": "", "best_score": 0, "applied": 0})
        em, ph = _contacts(desc)
        e["emails"] = sorted(set(e["emails"]) | set(em))[:3]
        e["phones"] = sorted(set(e["phones"]) | set(ph))[:2]
        if j.get("company_site", "").startswith("https://") and not e["website"]:
            e["website"] = j["company_site"]
        if j.get("contact_email") and not SKIP_EMAIL.search(j["contact_email"]):
            e["emails"] = sorted(set(e["emails"]) | {j["contact_email"]})[:3]
        e["roles"].append({"title": j.get("title"), "job_id": r["id"], "url": j.get("url", ""), "where": j.get("location", ""),
                           "found": (r.get("found_at") or "")[:10], "status": r["status"]})
        e["last_seen"] = max(e["last_seen"], (r.get("found_at") or "")[:10])
        e["best_score"] = max(e["best_score"], round(r["ai_score"] or 0))
        e["applied"] += r["status"] == "applied"
    for book in (agencies, employers):
        for e in book.values():
            e["roles"].sort(key=lambda x: x["found"], reverse=True)
            e["roles"] = e["roles"][:8]
    ag = sorted(agencies.values(), key=lambda e: (-len(e["roles"]), e["name"]))
    emp = sorted(employers.values(), key=lambda e: (-e["best_score"], -len(e["roles"])))
    return ag, emp


# ------------------------------------------------------------ web search (needs an Anthropic key)
SEARCH_PROMPT = """Find recruiters and recruitment or staffing firms that are actively hiring software developers,
data, AI/ML or cloud people for roles in Halifax, Nova Scotia (or remote roles open to Nova Scotia), as of {today}.
Also include up to 5 Halifax tech employers that are growing or hiring developers right now.

Use only contact details a firm or employer publishes itself (its own website, its own job posting, or the
Halifax Chamber / Digital Nova Scotia directory): a general or recruiter email printed there, an office phone,
or the contact page. Do not take details from LinkedIn or other personal profiles, and do not guess email formats.
Leave a field empty if it isn't published.

Reply with JSON only: a list of objects with keys
name, kind ("agency" or "employer"), focus (one line: what tech roles they hire for in Halifax),
person (a named recruiter only if the firm's own page lists them for tech roles, else ""), email, phone,
contact_page, website, source_url (the page you took the details from), evidence (one line, what the page says)."""


def discover_online(api_key: str, model: str | None = None, max_searches: int = 6) -> list[dict]:
    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    model = model or os.environ.get("HIRESIGNAL_MODEL", "claude-sonnet-5-5")
    msgs = [{"role": "user", "content": SEARCH_PROMPT.format(today=date.today().strftime("%B %Y"))}]
    text = ""
    for _ in range(4):                       # the search tool may pause a long turn; let it continue
        r = client.messages.create(model=model, max_tokens=4000, messages=msgs,
                                   tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": max_searches}])
        text += "".join(getattr(b, "text", "") for b in r.content if getattr(b, "type", "") == "text")
        if r.stop_reason != "pause_turn":
            break
        msgs = msgs + [{"role": "assistant", "content": r.content}]
    return parse_found(text)


def parse_found(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text or "", re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or not str(it.get("name", "")).strip():
            continue
        src = str(it.get("source_url") or "")
        if not src.startswith("http"):
            continue                          # every result must say where it came from
        email = str(it.get("email") or "").strip()
        if email and (not EMAIL.fullmatch(email) or SKIP_EMAIL.search(email)):
            email = ""
        if re.search(r"linkedin\.com/in/", src + str(it.get("contact_page", ""))):
            continue                          # personal profiles are left out
        clean_url = lambda u: u if str(u or "").startswith("https://") else ""
        out.append({"id": rid(it["name"]), "name": str(it["name"]).strip()[:80],
                    "kind": "employer" if str(it.get("kind", "")).lower().startswith("emp") else "agency",
                    "focus": str(it.get("focus") or "")[:200], "person": str(it.get("person") or "")[:60],
                    "emails": [email] if email else [], "phones": [str(it.get("phone") or "").strip()[:30]] if it.get("phone") else [],
                    "contact_page": clean_url(it.get("contact_page")), "website": clean_url(it.get("website")),
                    "source_url": src, "evidence": str(it.get("evidence") or "")[:240], "source": "Found online",
                    "roles": []})
    return out


# ------------------------------------------------------------ combine
def combined(eng) -> dict:
    ag, emp = from_jobs(eng.store.all())
    online = eng.store.get_kv("recruiters_online", {}) or {}
    outreach = eng.store.get_kv("outreach", {}) or {}
    by = {}
    for e in ag + emp:
        by[e["id"]] = e
    for e in online.get("items", []):
        if e["id"] in by:
            b = by[e["id"]]
            for k in ("focus", "person", "contact_page", "source_url", "evidence"):
                b[k] = b.get(k) or e.get(k, "")
            b["emails"] = sorted(set(b["emails"]) | set(e["emails"]))[:3]
            b["phones"] = sorted(set(b["phones"]) | set(e["phones"]))[:2]
            b["website"] = b["website"] or e["website"]
            b["source"] = "Your job search results + found online"
        else:
            by[e["id"]] = e
    for s in STARTER:
        k = rid(s["name"])
        first = s["name"].lower().split()[0]
        if k not in by and not any(e["name"].lower().split()[0] == first for e in by.values()):
            by[k] = {"id": k, "name": s["name"], "kind": "agency" if "portal" not in s["name"].lower() else "board",
                     "focus": s["focus"], "emails": [], "phones": [s["phone"]] if s["phone"] else [], "website": s["website"],
                     "contact_page": s["contact_page"], "source": "HireSignal's Halifax starter list", "source_url": s["website"],
                     "roles": []}
    items = list(by.values())
    for e in items:
        e["outreach"] = outreach.get(e["id"], {})
    t = date.today().isoformat()
    due = [e for e in items if e["outreach"].get("status") == "contacted" and (e["outreach"].get("follow_up_on") or "9") <= t]
    return {"agencies": [e for e in items if e["kind"] in ("agency", "board")],
            "employers": [e for e in items if e["kind"] == "employer"],
            "due": due, "online": {"at": online.get("at", ""), "error": online.get("error", ""), "count": len(online.get("items", []))},
            "status": eng.store.get_kv("recruiters_status", "")}


def set_outreach(eng, rec_id: str, status: str, note: str = "") -> dict:
    book = eng.store.get_kv("outreach", {}) or {}
    o = book.get(rec_id, {"history": []})
    t = date.today().isoformat()
    o["status"] = status
    if status == "contacted":
        o["contacted_on"] = o.get("contacted_on") or t
        o["follow_up_on"] = add_days(t, 7)
        o["history"].append({"on": t, "what": "contacted"})
    elif status == "followed_up":
        o["status"] = "contacted"
        o["follow_up_on"] = add_days(t, 7) if len([h for h in o["history"] if h["what"] == "followed up"]) < 1 else None
        o["history"].append({"on": t, "what": "followed up"})
    elif status in ("replied", "not_a_fit", "new"):
        o["follow_up_on"] = None
        o["history"].append({"on": t, "what": status.replace("_", " ")})
    if note:
        o["notes"] = note
    book[rec_id] = o
    eng.store.set_kv("outreach", book)
    return o


# ------------------------------------------------------------ the pitch
def _facts(eng) -> tuple[str, set[str], dict]:
    from .tailor import master_text, master_vocab
    m = eng.master()
    return master_text(m), set(master_vocab(m)), eng.profile()


def _lc(s: str) -> str:
    s = s[:1].lower() + s[1:]
    return re.sub(r"\bResident\b", "resident", s)


def template_pitch(rec: dict, prof: dict, master: dict) -> dict:
    roles = [r["title"] for r in rec.get("roles", [])][:2]
    years = master.get("years_experience", 4)
    if rec.get("kind") == "employer":
        subj = f"Halifax software developer interested in {rec['name']}"
        hook = (f"I noticed {rec['name']} is hiring" + (f" for {' and '.join(roles)}" if roles else " in Halifax") +
                ", and I'd like to be considered for this or any upcoming developer, data or AI role on your team.")
    else:
        subj = "Halifax software developer open to tech roles"
        hook = (f"I saw that {rec['name']} recruits for technology roles in Halifax" +
                (f", including {' and '.join(roles)}" if roles else "") +
                ". I'd like to be on your list for software, data or AI/ML positions with your clients.")
    greet = f"Hi {rec['person'].split()[0]}," if rec.get("person") else "Hello,"
    cl = [c for c in (master.get("certifications") or []) if "practitioner" not in c.lower()][:2]
    certs = (f"I hold the {' and '.join(cl)} certification{'s' if len(cl) > 1 else ''}, " if cl else "")
    body = (f"{greet}\n\nMy name is {prof.get('full_name') or master.get('name', '')} and I'm a software developer in {prof.get('city') or 'Halifax'} "
            f"with around {years} years of experience in Python, JavaScript/TypeScript, AWS and full-stack development, plus "
            f"machine learning work. {hook}\n\n"
            f"A few things that may help: {certs}I'm a {_lc(prof.get('citizenship_status') or 'Permanent resident of Canada')} "
            f"(no sponsorship needed), and I can start {_lc(str(prof.get('earliest_start') or 'soon'))}.\n\n"
            f"Would you have 10 minutes this week or next for a quick call? My resume is attached.\n\n"
            f"Thank you,\n{prof.get('full_name', '')}\n{prof.get('phone', '')}\n{prof.get('email', '')}\n{prof.get('linkedin', '')}")
    return {"subject": subj, "body": body, "by": "template"}


def pitch(eng, rec: dict) -> dict:
    from .engine import secret
    facts, vocab, prof = _facts(eng)
    base = template_pitch(rec, prof, eng.master())
    key = secret("ANTHROPIC_API_KEY")
    if not key:
        return base
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        model = os.environ.get("HIRESIGNAL_MODEL", "claude-sonnet-5-5")
        who = json.dumps({k: rec.get(k) for k in ("name", "kind", "focus", "person", "evidence")} |
                         {"roles": [r["title"] for r in rec.get("roles", [])][:4]})
        msg = client.messages.create(
            model=model, max_tokens=700,
            system=("Write a short cold email (110-160 words) from a job seeker to a recruiter or employer. Plain, warm, "
                    "specific, no hype, no clichés. Use ONLY facts from CANDIDATE FACTS; never add numbers, tools or "
                    "employers that aren't there. End by asking for a 10-minute call and say the resume is attached. "
                    "Reply as JSON: {\"subject\": \"...\", \"body\": \"...\"} with the sign-off and contact lines in the body."),
            messages=[{"role": "user", "content": f"RECIPIENT: {who}\n\nCANDIDATE FACTS:\n{facts}\n\nPROFILE: "
                       + json.dumps({k: prof.get(k) for k in ("full_name", "phone", "email", "linkedin", "citizenship_status",
                                                              "earliest_start", "commute")})}])
        txt = "".join(getattr(b, "text", "") for b in msg.content)
        m = re.search(r"\{.*\}", txt, re.S)
        d = json.loads(m.group(0)) if m else {}
        body, subj = str(d.get("body", "")).strip(), str(d.get("subject", "")).strip()
        if not body or not subj:
            return base
        allowed_nums = set(re.findall(r"\d+(?:\.\d+)?", facts + json.dumps(prof)))
        extra = set(re.findall(r"\d+(?:\.\d+)?", body)) - allowed_nums
        new_skills = set(extract_skills(body)) - set(extract_skills(facts)) - {v.lower() for v in vocab}
        if extra or new_skills:
            base["note"] = "The AI draft added details that aren't in your resume, so this is the safe template."
            return base
        return {"subject": subj, "body": body, "by": "ai"}
    except Exception as e:
        from .limits import explain_llm
        base["note"] = "AI draft unavailable: " + explain_llm(str(e))
        return base


def run_discovery(eng):
    """Background job for the 'Find recruiters' button."""
    from .engine import secret
    eng.store.set_kv("recruiters_status", "running")
    try:
        key = secret("ANTHROPIC_API_KEY")
        if not key:
            eng.store.set_kv("recruiters_online", {"at": datetime.now().isoformat(timespec="minutes"), "items": [],
                                                   "error": "Add an Anthropic API key in Settings to search the web. "
                                                            "The list below comes from your own job results and the Halifax starter list."})
            return
        items = discover_online(key)
        eng.store.set_kv("recruiters_online", {"at": datetime.now().isoformat(timespec="minutes"), "items": items,
                                               "error": "" if items else "The web search returned nothing usable this time. Try again later."})
    except Exception as e:
        from .limits import explain_llm
        msg = str(e)
        if "web_search" in msg or "tool" in msg.lower():
            msg = ("Web search isn't enabled for this Anthropic key; it can be turned on in the Anthropic Console. "
                   + explain_llm(msg))
        else:
            msg = explain_llm(msg)
        eng.store.set_kv("recruiters_online", {"at": datetime.now().isoformat(timespec="minutes"), "items": [], "error": msg})
    finally:
        eng.store.set_kv("recruiters_status", "")
