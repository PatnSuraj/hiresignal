"""Ask HireSignal: a chat box that answers questions about your job search and changes the app for you.

"Show me fewer jobs that need 10+ years", "never show jobs from Acme", "only Halifax jobs", "why is search failing?",
"undo" ... Every change goes through the same whitelisted settings as the Settings page, is applied to the jobs
already saved, and can be undone. With an Anthropic key it understands free-form requests (Claude with tools);
without one it still understands the common commands.

It can't submit applications, solve CAPTCHAs, or change anything outside HireSignal.
"""
from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime

from .jobs import TIER_NAMES

LIST_KEYS = {"exclude_keywords": "words that hide a job when the posting mentions them",
             "exclude_title_words": "words that hide a job when they're in the title",
             "blocked_companies": "companies you never want to see",
             "boost_keywords": "words that move a job up the list",
             "search_roles": "job titles HireSignal searches for",
             "search_locations": "places HireSignal searches",
             "target_roles": "kinds of role that count as a good match"}
NUM_KEYS = {"max_years_required": (1, 20, "most years of experience a job may ask for"),
            "hide_below": (0, 90, "match score below which jobs are hidden"),
            "auto_prepare_threshold": (30, 95, "match score at which resumes are written automatically"),
            "auto_prepare_per_run": (0, 30, "resumes written per search"),
            "max_days_old": (1, 30, "oldest posting age in days"),
            "autopilot_min_score": (50, 100, "match score Autopilot needs"),
            "autopilot_daily_max": (0, 30, "most Autopilot applications a day"),
            "follow_up_days": (3, 21, "days before a follow-up reminder"),
            "weekly_goal": (1, 60, "applications you aim for each week")}
BOOL_KEYS = {"hide_senior_titles": "hide every job with Senior in the title",
             "autopilot": "apply automatically to top matches after each search",
             "auto_submit": "press Submit after filling (you still do any human check)",
             "review_ai_answers": "stop for you to read AI-written answers before submitting"}
RULE_KEYS = {"max_years_required", "hide_senior_titles", "exclude_keywords", "exclude_title_words", "blocked_companies",
             "allowed_tiers", "hide_below", "boost_keywords"}
TIER_SETS = {"halifax": [1, 2, 3], "halifax_and_near": [1, 2, 3, 4], "nova_scotia": [1, 2, 3, 4, 5, 6],
             "remote": [1, 5, 7], "all": []}


class Assistant:
    def __init__(self, eng, start_search=None, start_recruiters=None):
        self.eng = eng
        self.start_search = start_search or (lambda k="", p="": threading.Thread(
            target=eng.find, kwargs={"roles": [k] if k else None, "locations": [p] if p else None, "query": k}, daemon=True).start())
        self.start_recruiters = start_recruiters
        self.lock = threading.Lock()

    # ------------------------------------------------------------ memory
    def history(self) -> list[dict]:
        return self.eng.store.get_kv("chat", []) or []

    def _remember(self, role: str, text: str, extra: dict | None = None):
        h = self.history()
        h.append({"role": role, "text": text, "at": datetime.now().isoformat(timespec="seconds"), **(extra or {})})
        self.eng.store.set_kv("chat", h[-60:])

    def clear(self):
        self.eng.store.set_kv("chat", [])

    # ------------------------------------------------------------ tools
    def tool_overview(self) -> dict:
        o = self.eng.overview()
        s = self.eng.settings()
        last = o["runs"][0] if o["runs"] else {}
        from .limits import explain
        return {"counts": o["counts"], "searching": "only when the user starts a search (no automatic searches)",
                "connected": {k: o[k] for k in ("adzuna", "jooble", "email", "llm")},
                "last_search": {"started": last.get("started"), "found": last.get("found"), "new": last.get("new"),
                                "problems": [explain(e) for e in (last.get("errors") or [])][:4]},
                "filters": self.rules(s)}

    @staticmethod
    def rules(s: dict) -> dict:
        return {"max_years_required": s.get("max_years_required"), "hide_senior_titles": s.get("hide_senior_titles"),
                "exclude_keywords": s.get("exclude_keywords") or [], "exclude_title_words": s.get("exclude_title_words") or [],
                "blocked_companies": s.get("blocked_companies") or [], "boost_keywords": s.get("boost_keywords") or [],
                "allowed_places": [TIER_NAMES[t] for t in (s.get("allowed_tiers") or [])] or "all your areas",
                "hide_below": s.get("hide_below")}

    def tool_list_jobs(self, status: str = "review", contains: str = "", limit: int = 10) -> list[dict]:
        st = {"ready": "review", "more": "found", "hidden": "filtered", "details": "needs_info"}.get(status, status)
        rows = self.eng.store.all(st if st != "all" else None)
        if contains:
            c = contains.lower()
            rows = [r for r in rows if c in f"{r['job'].get('title', '')} {r['job'].get('company', '')} "
                                            f"{r['job'].get('description', '')}".lower()]
        rows.sort(key=lambda r: -(r["ai_score"] or 0))
        return [{"id": r["id"], "title": r["job"].get("title"), "company": r["job"].get("company"),
                 "where": TIER_NAMES.get(r["tier"], ""), "score": round(r["ai_score"] or 0),
                 "years_asked": r["job"].get("years_required"), "status": r["status"],
                 "note": (r.get("notes") or "")[:120]} for r in rows[: max(1, min(int(limit or 10), 30))]]

    def tool_job_details(self, job_id: str) -> dict:
        r = self.eng.store.get(job_id)
        if not r:
            return {"error": "No job with that id."}
        j = r["job"]
        return {"title": j.get("title"), "company": j.get("company"), "location": j.get("location"),
                "where": TIER_NAMES.get(r["tier"], ""), "score": round(r["ai_score"] or 0), "why": r["ai_reasons"],
                "years_asked": j.get("years_required"), "fake_risk": r["fraud_level"], "status": r["status"],
                "salary": j.get("salary"), "url": j.get("url"), "description_start": (j.get("description") or "")[:900]}

    def tool_change_settings(self, **kw) -> dict:
        """Validated change to settings (kw: set, add, remove). Returns what changed and its effect on saved jobs."""
        sets, add, remove = kw.get("set") or {}, kw.get("add") or {}, kw.get("remove") or {}
        s = self.eng.settings()
        before = json.loads(json.dumps(s))
        changes, problems = [], []
        for k, v in sets.items():
            if k in NUM_KEYS:
                lo, hi, what = NUM_KEYS[k]
                try:
                    n = int(float(v))
                except (TypeError, ValueError):
                    problems.append(f"{k} needs a number")
                    continue
                n = max(lo, min(hi, n))
                if s.get(k) != n:
                    changes.append(f"{what}: {s.get(k)} → {n}")
                    s[k] = n
            elif k in BOOL_KEYS:
                b = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
                if bool(s.get(k)) != b:
                    changes.append(f"{BOOL_KEYS[k]}: {'on' if b else 'off'}")
                    s[k] = b
            elif k == "allowed_tiers":
                tiers = TIER_SETS.get(v, v) if isinstance(v, str) else v
                tiers = sorted({int(t) for t in (tiers or []) if int(t) in range(0, 8)})
                if (s.get("allowed_tiers") or []) != tiers:
                    changes.append("places shown: " + (", ".join(TIER_NAMES[t] for t in tiers) if tiers else "all your areas"))
                    s["allowed_tiers"] = tiers
            elif k in LIST_KEYS:
                vals = [str(x).strip() for x in (v or []) if str(x).strip()]
                s[k] = vals
                changes.append(f"{LIST_KEYS[k]}: {', '.join(vals) or 'none'}")
            else:
                problems.append(f"'{k}' can't be changed from the chat")
        for op, items in (("add", add), ("remove", remove)):
            for k, vals in items.items():
                if k not in LIST_KEYS:
                    problems.append(f"'{k}' isn't a list I can change")
                    continue
                cur = list(s.get(k) or [])
                for x in ([vals] if isinstance(vals, str) else vals or []):
                    x = str(x).strip().strip("\"'")
                    if not x:
                        continue
                    low = [c.lower() for c in cur]
                    if op == "add" and x.lower() not in low:
                        cur.append(x)
                        changes.append(f"added “{x}” to {LIST_KEYS[k]}")
                    elif op == "remove" and x.lower() in low:
                        cur.pop(low.index(x.lower()))
                        changes.append(f"removed “{x}” from {LIST_KEYS[k]}")
                s[k] = cur
        if not changes:
            return {"changed": [], "problems": problems or ["Nothing to change: that's already how it's set."]}
        undo = self.eng.store.get_kv("settings_undo", []) or []
        undo.append(before)
        self.eng.store.set_kv("settings_undo", undo[-10:])
        self.eng.save_settings(s)
        effect = {}
        touched = set(sets) | set(add) | set(remove)
        if touched & RULE_KEYS:
            if "boost_keywords" in touched:
                self.eng.rescore()
            effect = self.eng.apply_rules()
        return {"changed": changes, "problems": problems, "effect": effect}

    def tool_undo(self) -> dict:
        undo = self.eng.store.get_kv("settings_undo", []) or []
        if not undo:
            return {"changed": [], "problems": ["There's no earlier change to undo."]}
        prev = undo.pop()
        self.eng.store.set_kv("settings_undo", undo)
        self.eng.save_settings(prev)
        self.eng.rescore()
        effect = self.eng.apply_rules()
        return {"changed": ["went back to your settings before the last change"], "effect": effect}

    def tool_skip_jobs(self, job_ids: list[str], reason: str = "Not interested in this role") -> dict:
        n = 0
        for jid in job_ids or []:
            r = self.eng.store.get(jid)
            if r and r["status"] in ("found", "review", "needs_info"):
                self.eng.skip(jid, reason)
                n += 1
        return {"skipped": n, "note": "Skipped jobs are under More matches > Skipped and can be restored."}

    def tool_restore_job(self, job_id: str) -> dict:
        r = self.eng.store.get(job_id)
        if not r:
            return {"error": "No job with that id."}
        self.eng.restore(job_id)
        return {"restored": job_id}

    def tool_start_search(self, keywords: str = "", place: str = "") -> dict:
        if self.eng.status.get("running"):
            return {"started": False, "note": "A search is already running."}
        self.start_search(keywords, place)
        what = f" for “{keywords}”" if keywords else ""
        return {"started": True, "note": f"Searching now{what}{' in ' + place if place else ''}. Results appear on the Search page in a minute or two."}

    def tool_check_connections(self) -> dict:
        from .health import run
        res = run(self.eng)
        return {"checks": [{k: c[k] for k in ("name", "state", "message", "fix")} for c in res["checks"]],
                "last_search_problems": [p["plain"] for p in res["last_problems"]][:4]}

    def tool_find_recruiters(self) -> dict:
        if self.start_recruiters:
            self.start_recruiters()
            return {"started": True, "note": "Looking for Halifax recruiters and employers. Open the Recruiters page."}
        return {"started": False}

    TOOLS = [
        {"name": "overview", "description": "Counts (ready, applied, follow-ups due...), last search, connections and the user's current filters.",
         "input_schema": {"type": "object", "properties": {}}},
        {"name": "list_jobs", "description": "List saved jobs. status: review (ready to apply), found (more matches), needs_info, applied, skipped, filtered (hidden), all.",
         "input_schema": {"type": "object", "properties": {"status": {"type": "string"}, "contains": {"type": "string"},
                                                           "limit": {"type": "integer"}}}},
        {"name": "job_details", "description": "Why a job scored how it did, years asked, fake-job risk, start of the description.",
         "input_schema": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}},
        {"name": "change_settings",
         "description": ("Change HireSignal's settings and filters, then re-check saved jobs (hides what no longer fits, "
                         "brings back what fits again). set: numbers " + ", ".join(NUM_KEYS) + "; booleans " + ", ".join(BOOL_KEYS) +
                         "; allowed_tiers as one of " + ", ".join(TIER_SETS) + " or a list of tier numbers "
                         + json.dumps({k: v for k, v in TIER_NAMES.items() if k < 8}) + ". add/remove: lists " + ", ".join(LIST_KEYS) +
                         ". max_years_required hides jobs asking for MORE than that many years (so 'hide 10+ years' means 9)."),
         "input_schema": {"type": "object", "properties": {"set": {"type": "object"}, "add": {"type": "object"},
                                                           "remove": {"type": "object"}}}},
        {"name": "undo", "description": "Undo the last settings change.", "input_schema": {"type": "object", "properties": {}}},
        {"name": "skip_jobs", "description": "Skip jobs (reversible). Use only when the user asks to skip specific jobs.",
         "input_schema": {"type": "object", "properties": {"job_ids": {"type": "array", "items": {"type": "string"}},
                                                           "reason": {"type": "string"}}, "required": ["job_ids"]}},
        {"name": "restore_job", "description": "Bring back a skipped or hidden job.",
         "input_schema": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}},
        {"name": "start_search", "description": "Search job sites now. Optional keywords (e.g. 'data analyst') and place ('Halifax, NS', 'Nova Scotia' or 'Remote Canada'); without them it uses the saved search.",
         "input_schema": {"type": "object", "properties": {"keywords": {"type": "string"}, "place": {"type": "string"}}}},
        {"name": "check_connections", "description": "Test Adzuna, Jooble, Gmail, the AI key and the browser; explains errors such as Forbidden (403).",
         "input_schema": {"type": "object", "properties": {}}},
        {"name": "find_recruiters", "description": "Start looking for recruiters and employers hiring tech roles in Halifax.",
         "input_schema": {"type": "object", "properties": {}}},
    ]

    def _call(self, name: str, args: dict):
        fn = getattr(self, f"tool_{name}", None)
        if not fn:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**(args or {}))
        except TypeError as e:
            return {"error": f"bad arguments: {e}"}

    # ------------------------------------------------------------ chat
    def ask(self, text: str) -> dict:
        text = (text or "").strip()[:2000]
        if not text:
            return {"reply": "Ask me anything about your job search, or tell me what to change."}
        with self.lock:
            self._remember("user", text)
            res = None
            from .engine import secret
            if secret("ANTHROPIC_API_KEY"):
                try:
                    res = self._ask_llm(text, secret("ANTHROPIC_API_KEY"))
                except Exception as e:
                    from .limits import explain_llm
                    res = self.offline(text)
                    res["reply"] += f"\n\n(The AI couldn't answer, so I used simple commands: {explain_llm(str(e))})"
            if res is None:
                res = self.offline(text)
            self._remember("assistant", res["reply"], {"actions": res.get("actions", [])})
            return res

    def _ask_llm(self, text: str, key: str) -> dict:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        model = os.environ.get("HIRESIGNAL_MODEL", "claude-sonnet-5-5")
        s = self.eng.settings()
        prof, mr = self.eng.profile(), self.eng.master()
        who = prof.get("preferred_name") or prof.get("first_name") or "the user"
        system = (
            f"You are the assistant inside HireSignal, {who}'s personal job-search app on their computer "
            f"({prof.get('city', '')}, {prof.get('province', '')}; about {mr.get('years_experience', '?')} years of experience; "
            f"target roles: {', '.join(s.get('target_roles') or [])}). You answer questions about "
            "their saved jobs and change the app's settings and filters with tools. Location order: "
            + ", ".join(TIER_NAMES[t] for t in range(1, 8)) + ". Current filters: " + json.dumps(self.rules(s)) + ". "
            "Rules: act when the request is clear; ask one short question only when it truly isn't. After a change, say "
            "in one or two sentences what changed and how many saved jobs were hidden or brought back, and that they can "
            "say 'undo'. Don't invent jobs or numbers: use tools. You cannot submit applications, solve or skip CAPTCHAs, "
            "or change anything outside HireSignal. Plain, short sentences; no markdown headings.")
        msgs = []
        for m in self.history()[-13:-1]:
            if m["role"] in ("user", "assistant") and m.get("text"):
                if msgs and msgs[-1]["role"] == m["role"]:
                    msgs[-1]["content"] += "\n" + m["text"]
                else:
                    msgs.append({"role": m["role"], "content": m["text"]})
        if msgs and msgs[0]["role"] == "assistant":
            msgs = msgs[1:]
        if msgs and msgs[-1]["role"] == "user":
            msgs[-1]["content"] += "\n" + text
        else:
            msgs.append({"role": "user", "content": text})
        actions, nav = [], None
        for _ in range(6):
            r = client.messages.create(model=model, max_tokens=900, system=system, tools=self.TOOLS, messages=msgs)
            uses = [b for b in r.content if getattr(b, "type", "") == "tool_use"]
            if not uses:
                reply = "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()
                return {"reply": reply or "Done.", "actions": actions, "refresh": bool(actions), "navigate": nav}
            msgs.append({"role": "assistant", "content": r.content})
            results = []
            for u in uses:
                out = self._call(u.name, u.input)
                if u.name in ("change_settings", "undo", "skip_jobs", "restore_job") and isinstance(out, dict) and \
                        (out.get("changed") or out.get("skipped") or out.get("restored")):
                    actions += out.get("changed") or ([f"skipped {out['skipped']} job(s)"] if out.get("skipped") else ["restored a job"])
                if u.name == "find_recruiters":
                    nav = "#recruiters"
                if u.name == "start_search":
                    nav = "#search"
                if u.name == "start_search":
                    actions.append("started a search")
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": json.dumps(out, default=str)[:12000]})
            msgs.append({"role": "user", "content": results})
        return {"reply": "Done.", "actions": actions, "refresh": True, "navigate": nav}

    # ------------------------------------------------------------ without an AI key
    HELP = ("Here's what I can do (just type it):\n"
            "• “Hide jobs that need 8+ years”  • “Hide all Senior roles”\n"
            "• “Hide jobs mentioning security clearance”  • “Never show jobs from Acme”\n"
            "• “Only show Halifax jobs” / “Show all my areas again”  • “More Python jobs”\n"
            "• “Search data analyst jobs in Halifax”  • “Search now”  • “Why is search failing?”  • “Find Halifax recruiters”\n"
            "• “What are my filters?”  • “Summary”  • “Undo”")

    def _effect(self, out: dict) -> str:
        if out.get("problems") and not out.get("changed"):
            return out["problems"][0]
        e = out.get("effect") or {}
        bits = []
        if e.get("hidden"):
            bits.append(f"hid {e['hidden']} saved job{'s' if e['hidden'] != 1 else ''}")
        if e.get("restored"):
            bits.append(f"brought back {e['restored']}")
        msg = "Done: " + "; ".join(out["changed"]) + "."
        if bits:
            msg += " That " + " and ".join(bits) + "."
        return msg + " Say “undo” to reverse it."

    def offline(self, text: str) -> dict:
        m = text.lower().strip().rstrip("?.! ")
        s = self.eng.settings()

        def done(out, nav=None):
            return {"reply": self._effect(out), "actions": out.get("changed", []), "refresh": bool(out.get("changed")), "navigate": nav}

        if re.search(r"^(help|\?|what can you do|commands?)$", m):
            return {"reply": self.HELP}
        if re.search(r"\b(undo|revert|put it back)\b", m):
            return done(self.tool_undo())
        if re.search(r"forbidden|\b403\b|\berror|not working|isn'?t working|fail|broken|check (the )?connection|health|diagnos", m):
            r = self.tool_check_connections()
            first = lambda t: re.split(r"(?<=\.)\s", t, 1)[0]
            lines = [f"⚠ {c['name']}: {first(c['message'])}" + (f" Fix: {c['fix']}" if c['fix'] else "")
                     for c in r["checks"] if c["state"] in ("bad", "warn")]
            off = [c["name"] for c in r["checks"] if c["state"] == "off"]
            if off:
                lines.append("Not set up yet: " + ", ".join(off) + ".")
            for pr in r["last_search_problems"][:2]:
                lines.append("Last search: " + pr)
            if not lines:
                lines = ["Everything is working."]
            lines.append("Full details are on the Connections page.")
            return {"reply": "\n".join(lines), "navigate": "#health"}
        if re.search(r"recruit|agenc|headhunt|staffing|hiring managers?|who.*hiring", m):
            self.tool_find_recruiters()
            return {"reply": "Looking for recruiters and employers hiring tech roles around Halifax. Results are on the Recruiters page.",
                    "navigate": "#recruiters"}
        q = re.search(r"^(?:search|look|find)(?: for| me)?(?: new)?\s+(.+?)(?:\s+(?:jobs|roles|positions))?(?:\s+in\s+(.+))?$", m)
        if q and q.group(1) not in ("jobs", "new jobs", "now", "a job", "roles"):
            kw, place = q.group(1).strip(), (q.group(2) or "").strip()
            place = {"halifax": "Halifax, NS", "ns": "Nova Scotia", "nova scotia": "Nova Scotia", "remote": "Remote Canada",
                     "canada": "Remote Canada"}.get(place, place.title() if place else "")
            return {"reply": self.tool_start_search(kw, place)["note"], "actions": ["started a search"], "navigate": "#search"}
        if re.search(r"\b(search|look)( for)?( new)? jobs\b|run (a )?search|search now|find (new )?jobs|refresh", m):
            return {"reply": self.tool_start_search()["note"], "actions": ["started a search"], "navigate": "#search"}
        if re.search(r"(my )?(filters|rules)\b|what (am i|are you) (hiding|filtering)", m):
            r = self.rules(s)
            return {"reply": (f"Hiding jobs that ask for more than {r['max_years_required']} years"
                              + ("; all Senior titles" if r["hide_senior_titles"] else "")
                              + (f"; posts mentioning {', '.join(r['exclude_keywords'])}" if r["exclude_keywords"] else "")
                              + (f"; titles with {', '.join(r['exclude_title_words'])}" if r["exclude_title_words"] else "")
                              + (f"; companies {', '.join(r['blocked_companies'])}" if r["blocked_companies"] else "")
                              + f". Places: {r['allowed_places'] if isinstance(r['allowed_places'], str) else ', '.join(r['allowed_places'])}."
                              + (f" Moving up: {', '.join(r['boost_keywords'])}." if r["boost_keywords"] else "")
                              + f" Jobs scoring under {r['hide_below']} are hidden.")}
        # years of experience
        y = re.search(r"(\d{1,2})\s*\+?\s*(?:or more\s+)?(?:years?|yrs?)", m)
        if y:
            n = int(y.group(1))
            neg = re.search(r"\b(hide|less|fewer|no|don'?t|remove|filter|exclude|stop|too senior|over|more than|above|not)\b", m)
            pos = re.search(r"\b(up to|max(imum)?|at most|no more than|allow|show|include|limit|upto)\b", m)
            if neg and not re.search(r"\bup to\b|at most|no more than", m):
                new = n if re.search(r"\b(over|more than|above)\b", m) else n - 1
                cur = int(s.get("max_years_required", 5))
                if cur <= new:
                    return {"reply": f"Those are already hidden: your limit is {cur} years, so anything asking for more than "
                                     f"{cur} years is filtered out. Say “up to {max(1, cur - 1)} years” to be stricter."}
                return done(self.tool_change_settings(set={"max_years_required": new}))
            if pos:
                return done(self.tool_change_settings(set={"max_years_required": n}))
        if re.search(r"\bsenior\b", m):
            if re.search(r"\b(hide|no|remove|exclude|don'?t|stop|without)\b", m):
                return done(self.tool_change_settings(set={"hide_senior_titles": True}))
            if re.search(r"\b(show|allow|include|bring back|let)\b", m):
                return done(self.tool_change_settings(set={"hide_senior_titles": False}))
        # places
        if re.search(r"\b(all|any|every)( my)? (locations?|areas?|places)\b|location filter off|reset (the )?location", m):
            return done(self.tool_change_settings(set={"allowed_tiers": "all"}))
        if re.search(r"\bonly\b", m):
            if re.search(r"remote", m):
                return done(self.tool_change_settings(set={"allowed_tiers": "remote"}))
            if re.search(r"nova scotia|\bns\b", m):
                return done(self.tool_change_settings(set={"allowed_tiers": "nova_scotia"}))
            if re.search(r"halifax|hrm", m):
                return done(self.tool_change_settings(set={"allowed_tiers": "halifax_and_near" if "near" in m or "around" in m else "halifax"}))
        # companies
        c = re.search(r"(?:hide|block|never show|exclude|no more|skip|don'?t show)(?: me)?(?: any)?(?: jobs| roles| postings)?\s+(?:from|at|by)\s+(.+)", m)
        if c:
            name = text[text.lower().find(c.group(1)):].strip().strip("\"'.") or c.group(1)
            return done(self.tool_change_settings(add={"blocked_companies": [name]}))
        c = re.search(r"(?:unblock|show (?:jobs )?from|allow)\s+(.+?)\s*(?:again)?$", m)
        if c and any(c.group(1).lower() == b.lower() for b in s.get("blocked_companies") or []):
            return done(self.tool_change_settings(remove={"blocked_companies": [c.group(1)]}))
        # words
        w = re.search(r"(?:hide|exclude|remove|filter out|no|don'?t show(?: me)?)\s+(?:any\s+)?(?:jobs|roles|postings|ones)?\s*(?:that\s+)?"
                      r"(?:mention(?:s|ing)?|with|containing|contain|about|requir(?:e|es|ing)|need(?:s|ing)?|asking for)\s+(.+)", m)
        if w:
            kw = w.group(1).strip().strip("\"'")
            return done(self.tool_change_settings(add={"exclude_keywords": [kw]}))
        w = re.search(r"^(?:hide|no|remove|exclude|don'?t show(?: me)?|stop showing)\s+(?:any\s+|me\s+)?(.+?)\s+(?:jobs|roles|positions|postings)$", m)
        if w:
            return done(self.tool_change_settings(add={"exclude_title_words": [w.group(1).strip()]}))
        w = re.search(r"(?:show|bring back|allow)\s+(.+?)\s+(?:jobs|roles)\s+again$", m)
        if w:
            kw = w.group(1).strip()
            return done(self.tool_change_settings(remove={"exclude_title_words": [kw], "exclude_keywords": [kw]}))
        w = re.search(r"(?:^more|prefer|boost|prioriti[sz]e|show me more|i like|focus on)\s+(.+?)(?:\s+(?:jobs|roles|positions))?$", m)
        if w:
            return done(self.tool_change_settings(add={"boost_keywords": [w.group(1).strip()]}))
        # automation
        if re.search(r"autopilot", m):
            on = not re.search(r"\b(off|stop|disable|pause)\b", m)
            return done(self.tool_change_settings(set={"autopilot": on}))
        h = re.search(r"every\s+(\d{1,2})\s*h", m)
        if h:
            return {"reply": "HireSignal no longer searches on a timer. It searches only when you click Search (or ask me to search)."}
        h = re.search(r"(?:below|under|less than)\s+(\d{1,2})\b", m)
        if h and re.search(r"score|match", m):
            return done(self.tool_change_settings(set={"hide_below": int(h.group(1))}))
        if re.search(r"summary|status|how (am i|is it) doing|how many|overview|today", m):
            o = self.tool_overview()
            c = o["counts"]
            msg = (f"{c['review']} ready to apply, {c['needs_info']} need details, {c['found']} more matches. "
                   f"Applied {c['applied']} ({c['applied_this_week']} this week), {c['follow_ups_due']} follow-ups due, "
                   f"{c['interviews']} interviews.")
            if o["last_search"]["problems"]:
                msg += " Last search had a problem: " + o["last_search"]["problems"][0]
            return {"reply": msg}
        return {"reply": "I didn't catch that. " + self.HELP}
