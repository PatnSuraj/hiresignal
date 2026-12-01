"""Job market insights from the postings HireSignal has collected for you.

Every search adds Halifax, Nova Scotia and remote postings to your database, so over a few weeks
it becomes a small, personal dataset of your job market. This module summarises it:
postings per week, demand by kind of role, salary ranges, who's hiring, which skills employers
ask for (and which of those your resume doesn't show yet), where the jobs are, and your own funnel.
"""
from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta

FAMILIES = [
    ("AI and machine learning", re.compile(r"\b(ai|a\.i\.|artificial intelligence|machine learning|ml|mlops|data scien\w*|llm|nlp|computer vision|deep learning)\b", re.I)),
    ("Data engineering", re.compile(r"\b(data engineer\w*|etl|analytics engineer|big data|data platform|data architect)\b", re.I)),
    ("Data analysis and BI", re.compile(r"\b(data analyst|business intelligence|bi developer|bi analyst|reporting analyst|business analyst|data analytics|insights analyst)\b", re.I)),
    ("Cloud and DevOps", re.compile(r"\b(devops|cloud|site reliability|sre|platform engineer|infrastructure|systems administrator)\b", re.I)),
    ("Full stack", re.compile(r"\bfull[- ]?stack\b", re.I)),
    ("Web and front end", re.compile(r"\b(front[- ]?end|web developer|web designer|ui developer|react|wordpress|web application)\b", re.I)),
    ("Software development", re.compile(r"\b(software|developer|engineer|programmer|application|back[- ]?end|python|java|\.net)\b", re.I)),
]
OTHER = "Other roles"
HOURS_PER_YEAR = 1950          # 37.5 hours x 52 weeks, the usual Canadian full-time year


def family(title: str) -> str:
    for name, rx in FAMILIES:
        if rx.search(title or ""):
            return name
    return OTHER


def parse_salary(s: str) -> tuple[float, float] | None:
    """'$75,000 - $90,000', '$55k-$65k', '$28 to $32 an hour', '$30/hr' -> yearly (low, high) in dollars."""
    if not s:
        return None
    t = s.lower().replace(",", "")
    nums = [float(n) * (1000 if k else 1) for n, k in re.findall(r"\$?\s*(\d+(?:\.\d+)?)\s*(k)?\b", t)]
    nums = [n for n in nums if n >= 10]
    if not nums:
        return None
    hourly = bool(re.search(r"hour|/hr|\bhr\b|per h", t)) or max(nums) < 200
    if hourly:
        nums = [n * HOURS_PER_YEAR for n in nums]
    lo, hi = min(nums[:2]), max(nums[:2])
    if lo < 25000 or hi > 400000:            # not a full-time salary (stipend, typo, or a range we misread)
        return None
    return lo, hi


def _week(d: date) -> date:
    return d - timedelta(days=d.weekday())


def _day(row: dict) -> date | None:
    for v in (row.get("found_at"), row["job"].get("posted_at")):
        try:
            return datetime.fromisoformat(str(v)[:10]).date()
        except Exception:
            continue
    return None


def compute(rows: list[dict], my_skills: set[str], target: tuple[int, int] = (75000, 85000), weeks: int = 12) -> dict:
    today = date.today()
    seen = [r for r in rows if r["status"] != "filtered" or r.get("tier") not in (9,)]
    recent_cut = today - timedelta(days=90)
    recent = [r for r in seen if (_day(r) or today) >= recent_cut]

    # postings per week
    start = _week(today) - timedelta(weeks=weeks - 1)
    per_week = {start + timedelta(weeks=i): 0 for i in range(weeks)}
    for r in seen:
        d = _day(r)
        if d and d >= start:
            per_week[_week(d)] = per_week.get(_week(d), 0) + 1
    weekly = [{"week": w.isoformat(), "count": n} for w, n in sorted(per_week.items())]

    # demand and salary by kind of role
    fam_count = Counter(family(r["job"].get("title", "")) for r in recent)
    sal = defaultdict(list)
    for r in recent:
        p = parse_salary(r["job"].get("salary", ""))
        if p:
            sal[family(r["job"].get("title", ""))].append((p[0] + p[1]) / 2)
    families = []
    for name, n in fam_count.most_common():
        vals = sorted(sal.get(name, []))
        row = {"family": name, "count": n, "share": round(100 * n / max(1, len(recent)), 1), "salary_n": len(vals)}
        if len(vals) >= 3:
            q = statistics.quantiles(vals, n=4)
            row.update(salary_p25=round(q[0], -3), salary_median=round(statistics.median(vals), -3), salary_p75=round(q[2], -3))
        elif vals:
            row.update(salary_median=round(statistics.median(vals), -3))
        families.append(row)

    # who's hiring
    comp = Counter((r["job"].get("company") or "").strip() for r in recent if (r["job"].get("company") or "").strip())
    applied_to = Counter((r["job"].get("company") or "").strip() for r in seen if r["status"] == "applied")
    companies = [{"company": c, "count": n, "applied": applied_to.get(c, 0)} for c, n in comp.most_common(10)]

    # skills employers ask for
    sk = Counter()
    with_skills = 0
    for r in recent:
        s = set(r["job"].get("skills") or [])
        if s:
            with_skills += 1
            sk.update(s)
    from .tailor import pretty
    skills = [{"skill": pretty(s), "count": n, "share": round(100 * n / max(1, with_skills), 1), "have": s in my_skills}
              for s, n in sk.most_common(20)]
    learn = [x for x in skills if not x["have"]][:6]

    # where the jobs are
    tiers = Counter(r.get("tier") or 0 for r in recent)

    # your funnel
    applied = [r for r in seen if r["status"] == "applied"]
    outcome = Counter((r.get("outcome") or "waiting") for r in applied)
    replied = outcome.get("interview", 0) + outcome.get("offer", 0) + outcome.get("rejected", 0)
    funnel = {"found": len(seen), "prepared": sum(1 for r in seen if r.get("docs")), "applied": len(applied),
              "interview": outcome.get("interview", 0) + outcome.get("offer", 0), "offer": outcome.get("offer", 0),
              "response_rate": round(100 * replied / len(applied), 1) if applied else None}

    # plain-English findings
    notes = []
    if families:
        f0 = families[0]
        notes.append(f"{f0['family']} is the most common kind of role: {f0['share']}% of {len(recent)} postings in the last 90 days.")
    paid = [f for f in families if f.get("salary_median")]
    if paid:
        top = max(paid, key=lambda f: f["salary_median"])
        notes.append(f"{top['family']} pays the most where a salary is listed (median ${top['salary_median']:,.0f}).")
        inside = [f["family"] for f in paid if target[0] <= f["salary_median"] <= target[1] + 10000]
        if inside:
            notes.append(f"Medians in or near your ${target[0] // 1000}k–${target[1] // 1000}k target: {', '.join(inside)}.")
    if skills:
        s0 = skills[0]
        notes.append(f"{s0['skill']} is the most requested skill ({s0['share']}% of postings)" + (", and you have it." if s0["have"] else "."))
    if learn:
        notes.append("Most requested skills your resume doesn't show: " + ", ".join(f"{x['skill']} ({x['share']}%)" for x in learn[:3]) + ".")
    if len(weekly) >= 4:
        last4 = sum(w["count"] for w in weekly[-4:])
        prev4 = sum(w["count"] for w in weekly[-8:-4])
        if prev4:
            ch = round(100 * (last4 - prev4) / prev4)
            notes.append(f"New postings in the last 4 weeks are {'up' if ch >= 0 else 'down'} {abs(ch)}% on the 4 weeks before.")
    if funnel["applied"] >= 5 and funnel["response_rate"] is not None:
        notes.append(f"{funnel['response_rate']}% of your {funnel['applied']} applications have had a reply so far." if replied
                     else f"No replies yet on {funnel['applied']} applications. Mark interviews and rejections under Applied so this tracks.")

    return {"total_recent": len(recent), "with_salary": sum(len(v) for v in sal.values()), "weekly": weekly,
            "families": families, "companies": companies, "skills": skills, "learn": learn,
            "tiers": {str(k): v for k, v in sorted(tiers.items())}, "funnel": funnel, "notes": notes,
            "target": list(target), "since": recent_cut.isoformat()}
