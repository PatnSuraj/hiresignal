"""Tailored resumes and cover letters that never invent anything.

Pipeline for one job:
  1. select  – score every master-resume bullet against the job and keep the most relevant
  2. reword  – (optional) an LLM rephrases the kept bullets to match the job's language
  3. verify  – every reworded line is fact-checked against the bullet it came from:
               numbers must match, and no tool or skill may appear that the master
               resume doesn't already contain. A line that fails goes back to the original.
  4. score   – ATS keyword coverage: which of the job's skills the resume shows, and which
               ones you genuinely don't have (listed so you can decide, never added)
  5. render  – PDF and Word, single column, no tables or graphics, so ATS parsers read it
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .jobs import SKILL_VOCAB, Job, extract_skills

NUM = re.compile(r"\d[\d,.]*\s?(?:%|\+|k|m|M)?")


def load_master(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


def master_text(m: dict) -> str:
    parts = [m.get("summary", "")]
    for g, items in m.get("skills", {}).items():
        parts.append(" ".join(items))
    for r in m.get("experience", []):
        parts += r["bullets"]
    for p in m.get("projects", []):
        parts += [p["name"], p.get("tech", ""), p["text"]]
    return "\n".join(parts)


def master_vocab(m: dict) -> set[str]:
    """Every tool/skill term the master resume can honestly claim."""
    return set(extract_skills(master_text(m)))


# ---------------- LLM (optional) ----------------
class LLM:
    """Thin wrapper so the rest of the code is testable without an API key."""

    def __init__(self, model: str | None = None):
        self.model = model or os.environ.get("HIRESIGNAL_MODEL", "claude-sonnet-5-5")
        self.client = None
        if os.environ.get("ANTHROPIC_API_KEY"):
            import anthropic
            self.client = anthropic.Anthropic()

    @property
    def available(self) -> bool:
        return self.client is not None

    def complete(self, system: str, prompt: str, max_tokens: int = 2000) -> str:
        msg = self.client.messages.create(model=self.model, max_tokens=max_tokens, system=system,
                                          messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


# ---------------- truth check ----------------
@dataclass
class Check:
    ok: bool
    problems: list[str] = field(default_factory=list)


def numbers(s: str) -> set[str]:
    return {re.sub(r"[,\s]", "", n).rstrip(".") for n in NUM.findall(s)}


def verify_line(new: str, source: str, allowed_skills: set[str], allow_drop: bool = False) -> Check:
    """allow_drop: a summary or letter may leave numbers out; a bullet must keep its results."""
    probs = []
    extra_nums = numbers(new) - numbers(source)
    if extra_nums:
        probs.append(f"new numbers {sorted(extra_nums)}")
    if not allow_drop and numbers(source) - numbers(new):
        probs.append(f"dropped numbers {sorted(numbers(source) - numbers(new))}")
    new_skills = set(extract_skills(new)) - set(extract_skills(source)) - allowed_skills
    if new_skills:
        probs.append(f"skills not in master resume {sorted(new_skills)}")
    sim = cosine_similarity(*TfidfVectorizer().fit_transform([new, source])[[0, 1]])[0, 0] if new and source else 0
    if sim < 0.2:
        probs.append(f"meaning drifted (similarity {sim:.2f})")
    return Check(not probs, probs)


# ---------------- selection ----------------
def job_text(job: Job) -> str:
    return f"{job.title}\n{job.description}\n{job.requirements}"


def score_lines(lines: list[str], job: Job, prior: dict | None = None) -> list[float]:
    jt = job_text(job)
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    m = vec.fit_transform(lines + [jt])
    sims = cosine_similarity(m[-1], m[:-1]).ravel()
    jskills = set(job.skills or extract_skills(jt))
    out = []
    for line, s in zip(lines, sims):
        overlap = len(set(extract_skills(line)) & jskills)
        out.append(float(s) + 0.15 * overlap + (0.05 if NUM.search(line) else 0)   # measurable results read better
                   + 0.25 * float((prior or {}).get(line, 0)))                     # bullets you chose most in past resumes
    return out


@dataclass
class Tailored:
    job: Job
    summary: str
    skills: dict[str, list[str]]
    experience: list[dict]
    projects: list[dict]
    ats_coverage: float
    matched: list[str]
    missing: list[str]
    reworded: int = 0
    reverted: list[dict] = field(default_factory=list)
    cover_letter: str = ""


def limited_skills(master: dict) -> set[str]:
    """Skills listed with a qualifier like '(academic coursework)' or '(basic)': shown in the skills list,
    but never claimed as everyday or production experience in the summary or cover letter."""
    out = set()
    for items in master.get("skills", {}).values():
        for it in items:
            if re.search(r"\((academic|coursework|basic|familiar|learning)", it, re.I):
                out.update(extract_skills(it))
    return out


def _aligned_summary(master: dict, job_skills: list[str]) -> str:
    """Rewrite only the summary's opening sentence to lead with the job's skills that the master resume backs up."""
    base = master["summary"].strip()
    if not job_skills:
        return base
    names = [pretty(k) for k in job_skills[:6]]
    lst = ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else names[0]
    first, _, rest = base.partition(". ")
    title = master.get("headline", "Software Developer").split("|")[0].strip()
    return f"{title} with around {master.get('years_experience', 4)} years of experience building production software with {lst}. {rest}".strip()


def tailor(master: dict, job: Job, llm: LLM | None = None, max_bullets: int = 6, max_projects: int = 4,
           prior: dict | None = None) -> Tailored:
    allowed = master_vocab(master)
    exp = []
    for i, role in enumerate(master["experience"]):
        bullets = role["bullets"]
        sc = score_lines(bullets, job, prior)
        keep_n = max_bullets if i < 2 else max(3, max_bullets - 1)       # recent roles get more room
        order = sorted(range(len(bullets)), key=lambda k: -sc[k])[:keep_n]
        exp.append({**role, "bullets": [bullets[k] for k in sorted(order)], "_sources": [bullets[k] for k in sorted(order)]})

    projs = master.get("projects", [])
    psc = score_lines([f"{p['name']} {p.get('tech', '')} {p['text']}" for p in projs], job)
    projects = [projs[k] for k in sorted(range(len(projs)), key=lambda k: -psc[k])[:max_projects]]

    jskills = set(job.skills or extract_skills(job_text(job)))
    skills = {}
    for g, items in master["skills"].items():
        hit = [s for s in items if set(extract_skills(s)) & jskills]
        skills[g] = hit + [s for s in items if s not in hit]
    skills = dict(sorted(skills.items(), key=lambda kv: -sum(1 for s in kv[1] if set(extract_skills(s)) & jskills)))

    have = set(extract_skills(master_text(master)))
    job_order = [k for k in extract_skills(job_text(job)) if k in have and k not in limited_skills(master)]  # skills you really use
    if job_order:
        cap = lambda x: x[0].upper() + x[1:] if x else x
        skills = {"Key Skills for This Role": [cap(pretty(k)) for k in job_order[:12]], **skills}
    summary = _aligned_summary(master, job_order)
    t = Tailored(job, summary, skills, exp, projects, 0, [], [])

    if llm and llm.available:
        _reword(t, master, llm, allowed)

    final = "\n".join([t.summary] + [" ".join(v) for v in t.skills.values()]
                      + [b for r in t.experience for b in r["bullets"]] + [p["text"] + " " + p.get("tech", "") for p in t.projects])
    have = set(extract_skills(final))
    t.matched = sorted(jskills & have)
    t.missing = sorted(jskills - have)
    t.ats_coverage = round(100 * len(t.matched) / len(jskills), 1) if jskills else 100.0
    return t


REWORD_SYSTEM = """You tailor resume bullet points to a job posting. Hard rules:
- Use ONLY facts in the given bullet. Never add tools, technologies, numbers, team sizes or outcomes.
- Keep every number exactly as written.
- You may reorder clauses and swap in the job's wording for the SAME thing (e.g. "REST APIs" -> "RESTful services").
- One line each, start with a strong past-tense verb (present tense for the current role), under 30 words.
Return JSON: {"summary": "...", "bullets": ["...", ...]} with bullets in the same order as given."""


def _reword(t: Tailored, master: dict, llm: LLM, allowed: set[str]):
    sources = [b for r in t.experience for b in r["_sources"]]
    prompt = (f"JOB TITLE: {t.job.title}\nCOMPANY: {t.job.company}\nJOB POSTING:\n{job_text(t.job)[:6000]}\n\n"
              f"CURRENT SUMMARY (may be refocused for this job, same facts only):\n{t.summary}\n\n"
              "BULLETS:\n" + "\n".join(f"{i + 1}. {b}" for i, b in enumerate(sources)))
    try:
        raw = llm.complete(REWORD_SYSTEM, prompt)
        data = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
    except Exception as e:  # network, quota, bad JSON: keep the selected originals
        t.reverted.append({"line": "(all)", "problems": [f"rewording skipped: {e}"]})
        return
    new = data.get("bullets", [])
    k = 0
    for r in t.experience:
        out = []
        for src in r["_sources"]:
            cand = new[k] if k < len(new) else src
            chk = verify_line(cand, src, set())   # bullets may not borrow skills from elsewhere
            if chk.ok and cand != src:
                t.reworded += 1
                out.append(cand)
            else:
                out.append(src)
                if not chk.ok:
                    t.reverted.append({"line": cand, "problems": chk.problems})
            k += 1
        r["bullets"] = out
    s = data.get("summary", "")
    if s:
        chk = verify_line(s, master_text(master), allowed, allow_drop=True)
        if chk.ok:
            t.summary = s
        else:
            t.reverted.append({"line": s, "problems": chk.problems})


# ---------------- cover letter ----------------
COVER_SYSTEM = """You write specific cover letters (280-380 words, 4-5 paragraphs, no headings, no bullet points).
The core of the letter explains WHERE and HOW the candidate used each of the job's key skills, using the
evidence lines given (employer or project + what he did with it, results included).
Use ONLY facts from the candidate material. No invented numbers, tools, employers, or claims of familiarity
with the company beyond what the posting says. Plain, confident Canadian English, first person.
No clichés like "I am writing to express my interest". Return only the letter body, starting "Dear Hiring Team,"
and ending with "Sincerely,\\nNAME_HERE"."""


PRETTY = {"aws": "AWS", "gcp": "GCP", "sql": "SQL", "php": "PHP", "html": "HTML", "css": "CSS", "rest": "REST APIs",
          "ci/cd": "CI/CD", "llm": "LLMs", "rag": "RAG", "nlp": "NLP", "etl": "ETL", "postgresql": "PostgreSQL",
          "mysql": "MySQL", "mongodb": "MongoDB", "dynamodb": "DynamoDB", "javascript": "JavaScript", "typescript": "TypeScript",
          "node.js": "Node.js", "react native": "React Native", "scikit-learn": "scikit-learn", "power bi": "Power BI",
          "wcag": "WCAG", "ec2": "EC2", "s3": "S3", "graphql": "GraphQL", "fastapi": "FastAPI", "pytorch": "PyTorch",
          "tensorflow": "TensorFlow", "numpy": "NumPy", "sagemaker": "SageMaker", "c#": "C#", "c++": "C++", ".net": ".NET",
          "cloudformation": "AWS CloudFormation", "cloudwatch": "CloudWatch", "sqs": "SQS", "eventbridge": "EventBridge",
          "datadog": "Datadog", "jquery": "jQuery", "vue": "Vue.js", "next.js": "Next.js", "wordpress": "WordPress",
          "iis": "IIS", "lamp": "LAMP", "api gateway": "API Gateway", "sns": "SNS", "kms": "KMS", "eda": "EDA", "oop": "OOP",
          "ios": "iOS", "ms sql": "MS SQL", "sql server": "SQL Server", "vs code": "VS Code", "sharepoint": "SharePoint",
          "testflight": "TestFlight", "coldfusion": "ColdFusion", "github": "GitHub", "gitlab": "GitLab", "api": "APIs",
          "adobe xd": "Adobe XD", "step functions": "AWS Step Functions", "power automate": "Power Automate",
          "machine learning": "machine learning", "data analysis": "data analysis", "system design": "system design",
          "code review": "code review", "unit testing": "unit testing", "feature engineering": "feature engineering",
          "deep learning": "deep learning", "app store": "the App Store", "object-oriented": "object-oriented design",
          "accessibility": "accessibility", "testing": "testing", "mobile": "mobile development", "agile": "Agile",
          "scrum": "Scrum", "microservices": "microservices", "regression": "regression", "classification": "classification",
          "lambda": "AWS Lambda", "firebase": "Firebase", "figma": "Figma", "linux": "Linux", "git": "Git", "jira": "Jira"}


def pretty(s: str) -> str:
    return PRETTY.get(s, s if not s.islower() else s.capitalize() if " " not in s else s)


def _join(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _lc_first(s: str) -> str:
    return s[0].lower() + s[1:] if s and not s[:2].isupper() else s


def skill_evidence(t: Tailored, master: dict, limit: int = 4) -> list[dict]:
    """For the job's skills you have, find the strongest place you used each one (job order first)."""
    jt = job_text(t.job)
    wanted = [k for k in extract_skills(jt) if k in set(t.matched) and k not in limited_skills(master)]
    pool = []
    for r in master["experience"]:
        for b in r["bullets"]:
            pool.append({"where": r["company"], "kind": "job", "text": b})
    for p in master.get("projects", []):
        pool.append({"where": p["name"].split(" — ")[0], "kind": "project", "text": p["text"], "tech": p.get("tech", "")})
    groups: list[dict] = []
    used = set()
    for sk in wanted:
        if sk in used:
            continue
        hits = [e for e in pool if sk in extract_skills(e["text"] + " " + e.get("tech", ""))]
        if not hits:
            continue
        hits.sort(key=lambda e: (-len(set(extract_skills(e["text"] + " " + e.get("tech", ""))) & set(wanted)), 0 if NUM.search(e["text"]) else 1))
        best = hits[0]
        covered = [k for k in wanted if k in extract_skills(best["text"] + " " + best.get("tech", "")) and k not in used]
        used.update(covered)
        groups.append({**best, "skills": covered})
        if len(groups) >= limit:
            break
    return groups


def _evidence_sentence(g: dict) -> str:
    sk = _join([pretty(s) for s in g["skills"][:3]])
    text = g["text"].strip().rstrip(".")
    verb_first = bool(re.match(r"^[A-Z][a-z]+(ed|t)\b", text)) or text.split()[0] in ("Work", "Participate", "Led", "Built")
    if g["kind"] == "job":
        return f"I've used {sk} at {g['where']}, where I {_lc_first(text)}."
    if verb_first:
        return f"I used {sk} in my {g['where']} project, where I {_lc_first(text)}."
    return f"I used {sk} in my {g['where']} project: {_lc_first(text)}."


def cover_letter(t: Tailored, master: dict, llm: LLM | None = None) -> str:
    ev = skill_evidence(t, master)
    if llm and llm.available:
        prompt = (f"JOB: {t.job.title} at {t.job.company} ({t.job.location}, {t.job.work_model or 'work model not stated'})\n"
                  f"POSTING:\n{job_text(t.job)[:5000]}\n\nCANDIDATE SUMMARY:\n{t.summary}\n\n"
                  "EVIDENCE (skill -> where he used it -> what he did):\n"
                  + "\n".join(f"- {', '.join(pretty(s) for s in g['skills'])} -> {g['where']} ({g['kind']}) -> {g['text']}" for g in ev)
                  + f"\n\nOTHER MATCHED SKILLS: {', '.join(pretty(s) for s in t.matched)}\n"
                  "He is based in Halifax, NS, has around 4 years of experience, holds AWS Machine Learning Engineer and "
                  "Solutions Architect Associate certifications, and can start in late December 2026.")
        try:
            letter = llm.complete(COVER_SYSTEM.replace("NAME_HERE", master.get("name", "")), prompt, 1500).strip()
            src = "\n".join([master_text(master), t.job.title, t.job.company, job_text(t.job), "Halifax 2026 4"])
            chk = verify_line(letter, src, master_vocab(master), allow_drop=True)
            if chk.ok:
                return letter
            t.reverted.append({"line": "(cover letter)", "problems": chk.problems})
        except Exception as e:
            t.reverted.append({"line": "(cover letter)", "problems": [str(e)]})

    # Template letter: every sentence comes from a fact in the master resume
    years = master.get("years_experience", 4)
    lim = limited_skills(master)
    top = [pretty(k) for k in [k for k in extract_skills(job_text(t.job)) if k in set(t.matched) and k not in lim][:5]]
    p1 = (f"I'm applying for the {t.job.title} role at {t.job.company}. I'm a software developer based in Halifax with "
          f"around {years} years of experience building production software"
          + (f". The skills your posting asks for, including {_join(top)}, are ones I've used in my work." if top else "."))
    p2 = " ".join(_evidence_sentence(g) for g in ev[:2])
    p3 = " ".join(_evidence_sentence(g) for g in ev[2:4])
    used_texts = {g["text"] for g in ev}
    extra = next((b for r in master["experience"] for b in r["bullets"] if NUM.search(b) and b not in used_texts), "")
    rest = [pretty(s) for s in t.matched if s not in lim and not any(s in g["skills"] for g in ev)][:4]
    studied = [pretty(s) for s in t.matched if s in lim]
    p_more = []
    if extra:
        role = next(r for r in master["experience"] if extra in r["bullets"])
        p_more.append(f"Beyond the tools, I care about results: at {role['company']} I {_lc_first(extra.rstrip('.'))}.")
    if rest:
        p_more.append(f"I'm also comfortable with {_join(rest)}.")
    if studied:
        p_more.append(f"I've also worked with {_join(studied)} in my university coursework.")
    certs = [c for c in (master.get("certifications") or []) if "practitioner" not in c.lower()][:2]
    if certs:
        p_more.append(f"I hold the {_join(certs)} certification{'s' if len(certs) > 1 else ''}.")
    p4 = (f"I'd bring the same ownership to {t.job.company}: understanding the problem, shipping carefully and working "
          f"closely with product, design and business partners. "
          f"{('I am available to start ' + _lc_first(str(master['availability'])) + ', and I') if master.get('availability') else 'I'}'d "
          f"welcome the chance to talk about how I can help your team.")
    paras = ["Dear Hiring Team,", p1] + [p for p in (p2, p3) if p] + [" ".join(p_more), p4, f"Sincerely,\n{master.get('name', '')}"]
    return "\n\n".join(paras)


# ---------------- rendering (a classic one-column resume layout) ----------------
NAVY = "#1F4E79"
LINK = "#0563C1"


def _contact_parts(m: dict) -> list[tuple[str, str | None]]:
    c = m["contact"]
    parts = [(c.get("location", ""), None), (c.get("phone", ""), None), (c.get("email", ""), None)]
    for key, label in (("linkedin", "LinkedIn"), ("github", "GitHub"), ("portfolio", "Portfolio")):
        if c.get(key):
            parts.append((label, c[key]))
    return [p for p in parts if p[0]]


def _contact_line(m: dict) -> str:
    return " | ".join(x if not u else u.replace("https://", "").replace("www.", "") for x, u in _contact_parts(m))


def _edu_lines(ed: dict) -> list[str]:
    lines = []
    if ed.get("focus"):
        lines.append(f"Focus Areas: {ed['focus']}")
    if ed.get("honors"):
        lines.append(f"Honors: {ed['honors']}")
    if not lines and ed.get("details"):
        lines.append(ed["details"])
    return lines


def render_pdf(t: Tailored, m: dict, path: Path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_RIGHT
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import (HRFlowable, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate,
                                    Spacer, Table, TableStyle)
    from xml.sax.saxutils import escape as e
    W = LETTER[0] - 90
    body = ParagraphStyle("body", fontName="Times-Roman", fontSize=10, leading=12.6)
    just = ParagraphStyle("just", parent=body, alignment=TA_JUSTIFY)
    right = ParagraphStyle("right", parent=body, alignment=TA_RIGHT)
    ital = ParagraphStyle("ital", parent=body, fontName="Times-Italic", spaceAfter=2)
    skill = ParagraphStyle("skill", parent=body, spaceAfter=3.2)
    name = ParagraphStyle("name", fontName="Times-Bold", fontSize=16, leading=19, alignment=TA_CENTER)
    sub = ParagraphStyle("sub", fontName="Times-Roman", fontSize=11, leading=14, alignment=TA_CENTER)
    contact = ParagraphStyle("contact", fontName="Times-Roman", fontSize=10.5, leading=13, alignment=TA_CENTER)
    head = ParagraphStyle("head", fontName="Times-Bold", fontSize=12, leading=14, textColor=colors.HexColor(NAVY), spaceBefore=9)
    link = lambda text, url: f'<link href="{e(url)}" color="{LINK}"><u>{e(text)}</u></link>'

    def section(title):
        return [Paragraph(e(title.upper()), head),
                HRFlowable(width="100%", thickness=0.9, color=colors.HexColor(NAVY), spaceBefore=2, spaceAfter=6)]

    def bullets(items, style=just):
        return ListFlowable([ListItem(Paragraph(x, style), leftIndent=22, bulletColor=colors.black) for x in items],
                            bulletType="bullet", start="•", leftIndent=22, bulletIndent=8, bulletFontSize=9, spaceAfter=2)

    def row(left, right_text):
        tb = Table([[Paragraph(left, body), Paragraph(e(right_text), right)]], colWidths=[W - 130, 130])
        tb.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                                ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                                ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return tb

    cl = " | ".join(e(x) if not u else link(x, u) for x, u in _contact_parts(m))
    s = [Paragraph(e(m["display_name"]), name), Spacer(1, 2), Paragraph(e(m["headline"]), sub), Paragraph(cl, contact), Spacer(1, 4)]
    s += section("Summary") + [Paragraph(e(t.summary), just)]
    s += section("Technical Skills") + [Paragraph(f"<b>{e(g)}:</b> {e(', '.join(v))}", skill) for g, v in t.skills.items()]
    s += section("Experience")
    for r in t.experience:
        block = [row(f"<b>{e(r['title'])} — {e(r['company'])}</b>", r["dates"])]
        if r.get("location"):
            block.append(Paragraph(e(r["location"]), ital))
        block += [bullets([e(b) for b in r["bullets"]]), Spacer(1, 5)]
        s.append(KeepTogether(block[:3]))
        s += block[3:]
    s += section("Education")
    for ed in m["education"]:
        s.append(row(f"<b>{e(ed['degree'])} — {e(ed['school'])}</b>", ed["dates"]))
        s += [Paragraph(e(x), body) for x in _edu_lines(ed)]
    s += section("Selected Projects")
    s.append(bullets([f"<b>{e(p['name'])} -</b> {e(p['text'].strip())} ({e(p.get('tech', ''))})"
                      + (" " + link("Project details", p["url"]) if str(p.get("url", "")).startswith("https://") else "")
                      for p in t.projects]))
    s += section("Certifications") + [bullets([e(c) for c in m.get("certifications", [])])]
    if m.get("awards"):
        s += section("Awards and Achievements") + [bullets([e(a) for a in m["awards"]])]
    SimpleDocTemplate(str(path), pagesize=LETTER, leftMargin=45, rightMargin=45, topMargin=34, bottomMargin=36,
                      title=f"{m['name']} Resume", author=m["name"]).build(s)


def _docx_base():
    from docx import Document
    from docx.shared import Pt, Inches
    d = Document()
    for sec in d.sections:
        sec.left_margin = sec.right_margin = Inches(0.625)
        sec.top_margin, sec.bottom_margin = Inches(0.47), Inches(0.5)
    for st in ("Normal", "List Bullet"):
        style = d.styles[st]
        style.font.name, style.font.size = "Times New Roman", Pt(10)
        rpr = style.element.get_or_add_rPr()
        rfonts = rpr.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rFonts')
        if rfonts is None:
            from docx.oxml import OxmlElement
            rfonts = OxmlElement("w:rFonts"); rpr.append(rfonts)
        from docx.oxml.ns import qn
        for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            rfonts.set(qn(a), "Times New Roman")
        style.paragraph_format.space_after = Pt(2)
    return d


def _hyperlink(par, text: str, url: str):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    r_id = par.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), r_id)
    r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
    c = OxmlElement("w:color"); c.set(qn("w:val"), LINK.lstrip("#")); rpr.append(c)
    u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rpr.append(u)
    r.append(rpr); tx = OxmlElement("w:t"); tx.text = text; r.append(tx); h.append(r)
    par._p.append(h)


def _docx_header(d, m: dict):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(m["display_name"]); r.bold = True; r.font.size = Pt(16)
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(m["headline"]); r.font.size = Pt(11)
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for i, (x, u) in enumerate(_contact_parts(m)):
        if i:
            p.add_run(" | ").font.size = Pt(10.5)
        if u:
            _hyperlink(p, x, u)
        else:
            p.add_run(x).font.size = Pt(10.5)


def _docx_section(d, title: str):
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor
    p = d.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(9), Pt(5)
    r = p.add_run(title.upper()); r.bold = True; r.font.size = Pt(12); r.font.color.rgb = RGBColor.from_string(NAVY.lstrip("#"))
    ppr = p._p.get_or_add_pPr(); bdr = OxmlElement("w:pBdr"); b = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", "8"), ("w:space", "1"), ("w:color", NAVY.lstrip("#"))):
        b.set(qn(k), v)
    bdr.append(b); ppr.append(bdr)


def _docx_row(d, left: str, right: str):
    from docx.enum.text import WD_TAB_ALIGNMENT
    from docx.shared import Inches, Pt
    p = d.add_paragraph()
    p.paragraph_format.tab_stops.add_tab_stop(Inches(7.25), WD_TAB_ALIGNMENT.RIGHT)
    p.paragraph_format.space_before = Pt(4)
    r = p.add_run(left); r.bold = True
    p.add_run("\t" + right)
    return p


def render_docx(t: Tailored, m: dict, path: Path):
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    d = _docx_base()
    _docx_header(d, m)
    _docx_section(d, "Summary")
    d.add_paragraph(t.summary).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    _docx_section(d, "Technical Skills")
    for g, items in t.skills.items():
        p = d.add_paragraph(); p.add_run(f"{g}: ").bold = True; p.add_run(", ".join(items))
    _docx_section(d, "Experience")
    for r in t.experience:
        _docx_row(d, f"{r['title']} — {r['company']}", r["dates"])
        if r.get("location"):
            d.add_paragraph().add_run(r["location"]).italic = True
        for b in r["bullets"]:
            d.add_paragraph(b, style="List Bullet").alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    _docx_section(d, "Education")
    for ed in m["education"]:
        _docx_row(d, f"{ed['degree']} — {ed['school']}", ed["dates"])
        for x in _edu_lines(ed):
            d.add_paragraph(x)
    _docx_section(d, "Selected Projects")
    for pj in t.projects:
        p = d.add_paragraph(style="List Bullet"); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.add_run(pj["name"] + " - ").bold = True
        p.add_run(f"{pj['text'].strip()} ({pj.get('tech', '')}) ")
        if str(pj.get("url", "")).startswith("https://"):
            _hyperlink(p, "Project details", pj["url"])
    _docx_section(d, "Certifications")
    for c in m.get("certifications", []):
        d.add_paragraph(c, style="List Bullet")
    if m.get("awards"):
        _docx_section(d, "Awards and Achievements")
        for a in m["awards"]:
            d.add_paragraph(a, style="List Bullet")
    d.save(path)


def render_letter(text: str, m: dict, job: Job, docx_path: Path, pdf_path: Path):
    from datetime import date
    d0 = date.today()
    today = f"{d0:%B} {d0.day}, {d0.year}"
    to_lines = ["Hiring Team", job.company] + ([job.location] if job.location else [])
    paras = text.split("\n\n")
    # Word
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt
    d = _docx_base()
    for st in ("Normal",):
        d.styles[st].font.size = Pt(11)
    _docx_header(d, m)
    _docx_section(d, "Cover Letter")
    d.add_paragraph(today)
    d.add_paragraph("\n".join(to_lines))
    p = d.add_paragraph(); p.add_run(f"Re: {job.title}").bold = True
    for para in paras:
        q = d.add_paragraph(para); q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        q.paragraph_format.space_after = Pt(8)
    d.save(docx_path)
    # PDF
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer
    from xml.sax.saxutils import escape as e
    body = ParagraphStyle("b", fontName="Times-Roman", fontSize=11, leading=15, alignment=TA_JUSTIFY, spaceAfter=9)
    name = ParagraphStyle("n", fontName="Times-Bold", fontSize=16, leading=19, alignment=TA_CENTER)
    sub = ParagraphStyle("s", fontName="Times-Roman", fontSize=11, leading=14, alignment=TA_CENTER)
    contact = ParagraphStyle("c", fontName="Times-Roman", fontSize=10.5, leading=13, alignment=TA_CENTER)
    cl = " | ".join(e(x) if not u else f'<link href="{e(u)}" color="{LINK}"><u>{e(x)}</u></link>' for x, u in _contact_parts(m))
    s = [Paragraph(e(m["display_name"]), name), Spacer(1, 2), Paragraph(e(m["headline"]), sub), Paragraph(cl, contact),
         HRFlowable(width="100%", thickness=0.9, color=colors.HexColor(NAVY), spaceBefore=8, spaceAfter=14),
         Paragraph(e(today), body), Paragraph("<br/>".join(e(x) for x in to_lines), body),
         Paragraph(f"<b>Re: {e(job.title)}</b>", body)]
    s += [Paragraph(e(p).replace("\n", "<br/>"), body) for p in paras]
    SimpleDocTemplate(str(pdf_path), pagesize=LETTER, leftMargin=60, rightMargin=60, topMargin=40, bottomMargin=50,
                      title=f"Cover letter — {job.company}", author=m["name"]).build(s)



def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:40]


def build_documents(master: dict, job: Job, out_dir: str | Path, llm: LLM | None = None, prior: dict | None = None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t = tailor(master, job, llm, prior=prior)
    t.cover_letter = cover_letter(t, master, llm)
    who = "_".join(slug(master.get("name", "")).split("_")[-2:]) or "Resume"     # e.g. Suraj_Patnaikuni
    base = f"{who}_{slug(job.company)}"
    files = {"resume_pdf": out / f"{base}_Resume.pdf", "resume_docx": out / f"{base}_Resume.docx",
             "cover_pdf": out / f"{base}_Cover_Letter.pdf", "cover_docx": out / f"{base}_Cover_Letter.docx",
             "report": out / f"{base}_report.json"}
    render_pdf(t, master, files["resume_pdf"])
    render_docx(t, master, files["resume_docx"])
    render_letter(t.cover_letter, master, job, files["cover_docx"], files["cover_pdf"])
    report = {"job": f"{job.title} — {job.company}", "ats_keyword_coverage": t.ats_coverage, "matched_skills": t.matched,
              "skills_in_posting_you_dont_list": t.missing, "bullets_reworded": t.reworded, "lines_reverted_by_fact_check": t.reverted}
    files["report"].write_text(json.dumps(report, indent=2))
    return {k: str(v) for k, v in files.items()} | {"ats_coverage": t.ats_coverage, "missing": t.missing}
