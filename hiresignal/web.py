"""HireSignal dashboard server. Runs only on your Mac (http://127.0.0.1:8765)."""
from __future__ import annotations

import json
import os
import platform
import subprocess
import tempfile
import threading
import webbrowser
from pathlib import Path

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse

from . import engine as E
from .worker import ApplyWorker

VERSION = "2.5"
app = FastAPI(title="HireSignal", docs_url=None, redoc_url=None)
eng: E.Engine | None = None
worker: ApplyWorker | None = None
STATIC = Path(__file__).parent / "static"


def E_() -> E.Engine:
    global eng, worker
    if eng is None:
        eng = E.Engine()
        worker = ApplyWorker(on_submitted=_auto_submitted)
    return eng


def _auto_submitted(job_id: str, sent: list | None = None):
    r = eng.store.get(job_id) if eng else None
    if sent:
        eng.store.set_kv(f"sent:{job_id}", sent)        # what HireSignal typed into the form, shown under Applied
    if r and r["status"] != "applied":
        eng.submitted(job_id)
        E.notify("HireSignal", f"Applied: {r['job'].get('title')} at {r['job'].get('company')}. Follow-up set.")


def _row(job_id: str) -> dict:
    r = E_().store.get(job_id)
    if not r:
        raise HTTPException(404, "Job not found")
    return r


def _bg(fn, *a):
    threading.Thread(target=fn, args=a, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC / "index.html").read_text()


@app.get("/api/insights")
def insights():
    from .insights import compute, parse_salary
    from .tailor import master_vocab
    e = E_()
    t = parse_salary(str(e.profile().get("salary_expectation", ""))) or (75000, 85000)
    return compute(e.store.all(), set(master_vocab(e.master())), (int(t[0]), int(t[1])))


@app.get("/api/overview")
def overview():
    from .limits import Budget, explain
    o = E_().overview()
    o["quota"] = [Budget(E_().store, x).summary() for x in ("adzuna", "jooble")]
    o["last_search"] = {k: v for k, v in (E_().store.get_kv("last_search", {}) or {}).items() if k != "ids"}
    for r in o.get("runs", []):
        plain = []
        for e in r.get("errors") or []:
            x = explain(e)
            if x not in plain:
                plain.append(x)
        r["plain"] = plain
    return o


@app.get("/api/jobs")
def jobs(status: str | None = None):
    rows = E_().store.all(status)
    rows.sort(key=lambda r: (-(r["ai_score"] or 0)))
    return rows


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    return _row(job_id)


@app.post("/api/find")
def find(p: dict = Body(default={})):
    e = E_()
    if e.status["running"]:
        return {"ok": False, "message": "A search is already running."}
    kw = (p.get("keywords") or "").strip()
    roles = [x.strip() for x in kw.split(",") if x.strip()] if kw else None
    locs = [x for x in (p.get("locations") or []) if x] or None
    threading.Thread(target=e.find, kwargs={"roles": roles, "locations": locs, "max_days": p.get("max_days"), "query": kw},
                     daemon=True).start()
    return {"ok": True}


@app.get("/api/search/last")
def last_search():
    from .limits import Budget
    e = E_()
    ls = e.store.get_kv("last_search", {}) or {}
    rows = [r for r in (e.store.get(i) for i in ls.get("ids", [])) if r]
    rows.sort(key=lambda r: (r["status"] == "filtered", -(r["ai_score"] or 0)))
    return {**ls, "jobs": rows, "running": e.status["running"], "step": e.status.get("step", ""),
            "quota": [Budget(e.store, s).summary() for s in ("adzuna", "jooble")]}


@app.post("/api/jobs")
def add_job(p: dict = Body(...)):
    if not (p.get("text") or "").strip():
        raise HTTPException(400, "Paste the job description.")
    if not p.get("company") or not p.get("title"):
        raise HTTPException(400, "Company and job title are needed.")
    jid = E_().add_manual(p.get("url", ""), p["text"], p["company"], p["title"], p.get("location", ""),
                          p.get("email", ""), p.get("site", ""))
    return E_().store.get(jid)


@app.post("/api/jobs/{job_id}/details")
def details(job_id: str, p: dict = Body(...)):
    r = _row(job_id)
    j = r["job"]
    jid = E_().add_manual(j.get("url", ""), p.get("text") or j.get("description", ""), p.get("company") or j.get("company", ""),
                          p.get("title") or j.get("title", ""), p.get("location") or j.get("location", ""))
    if jid != job_id and E_().store.get(job_id):
        E_().store.delete(job_id)
    return E_().store.get(jid)


@app.post("/api/jobs/{job_id}/prepare")
def prepare(job_id: str):
    _row(job_id)
    try:
        return {"docs": E_().prepare(job_id)}
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/jobs/{job_id}/skip")
def skip(job_id: str, p: dict = Body(default={})):
    _row(job_id)
    E_().skip(job_id, p.get("reason", ""))
    return {"ok": True}


@app.post("/api/jobs/{job_id}/restore")
def restore(job_id: str):
    E_().restore(job_id)
    return {"ok": True}


@app.post("/api/jobs/{job_id}/apply")
def apply(job_id: str):
    if BATCH["running"]:
        raise HTTPException(409, "Apply to all is running. Stop it first, or let it reach this job.")
    return _start_apply(job_id)


def _start_apply(job_id: str):
    r = _row(job_id)
    e = E_()
    j = r["job"]
    if not j.get("url", "").startswith("http"):
        raise HTTPException(400, "This job has no application link. Add it under Edit details.")
    folder = E.OUT / r["docs"].get("folder", "")
    resume = str(folder / r["docs"]["resume_pdf"]) if r["docs"].get("resume_pdf") else None
    cover = str(folder / r["docs"]["cover_pdf"]) if r["docs"].get("cover_pdf") else None
    prof = e.profile()
    prof["_source"] = {"linkedin": "LinkedIn", "indeed": "Indeed", "simplyhired": "SimplyHired"}.get(j.get("source", ""), "Company website")
    drafter = None
    if E.secret("ANTHROPIC_API_KEY"):
        os.environ["ANTHROPIC_API_KEY"] = E.secret("ANTHROPIC_API_KEY")
        from .tailor import LLM, master_text
        llm, facts = LLM(), master_text(e.master())

        def drafter(q):
            try:
                t = llm.complete("Answer a job application question in 60-120 words, first person, plain and specific. "
                                 "Use ONLY the candidate facts. If they don't cover it, reply exactly: SKIP",
                                 f"JOB: {j.get('title')} at {j.get('company')}\nPOSTING:\n{j.get('description', '')[:3000]}\n\n"
                                 f"CANDIDATE FACTS:\n{facts}\n\nQUESTION: {q}", 400).strip()
                return "" if t == "SKIP" else t
            except Exception:
                return ""
    s = e.settings()
    worker.open(job_id, j["url"], prof, resume, cover, drafter, auto_submit=bool(s.get("auto_submit", True)),
                auto_agree=bool(s.get("auto_agree", False)), allow_drafts=not bool(s.get("review_ai_answers", False)))
    return {"ok": True}


# ---------- apply to all (one after another) ----------
BATCH = {"running": False, "queue": [], "current": None, "done": [], "needs_you": [], "started": "", "stop": False}
ASSIST_HOSTS = ("linkedin.com", "indeed.", "simplyhired.", "glassdoor.")


def _batch_candidates(min_score: float = 0) -> list[str]:
    rows = [r for r in E_().store.all("review") if r["ai_score"] >= min_score and r["job"].get("url", "").startswith("http")
            and not any(h in r["job"]["url"] for h in ASSIST_HOSTS)]
    rows.sort(key=lambda r: (r["tier"] or 8, -r["ai_score"]))
    return [r["id"] for r in rows]


def _batch_run(ids: list[str]):
    import time
    BATCH.update(running=True, queue=list(ids), done=[], needs_you=[], current=None, stop=False,
                 started=E.datetime.now().isoformat(timespec="seconds"))
    try:
        for jid in ids:
            if BATCH["stop"]:
                break
            BATCH["current"] = jid
            BATCH["queue"] = [x for x in BATCH["queue"] if x != jid]
            try:
                _start_apply(jid)
            except Exception as e:
                BATCH["needs_you"].append({"id": jid, "reason": str(getattr(e, "detail", e))[:200]})
                continue
            waited = 0
            while waited < 25 * 60 and not BATCH["stop"]:
                time.sleep(1)
                waited += 1
                ph = worker.state.get("phase")
                if ph == "submitted":
                    BATCH["done"].append(jid)
                    break
                if ph in ("error", "closed") or (ph == "waiting" and worker.state.get("blockers")):
                    reason = worker.state.get("error") or " ".join(worker.state.get("blockers") or []) or "The browser tab was closed."
                    BATCH["needs_you"].append({"id": jid, "reason": reason[:300]})
                    E_().store.update(jid, notes=f"Apply to all stopped here: {reason[:200]}")
                    break
                # phase "captcha": you're doing the verification; keep waiting
            time.sleep(2)
    finally:
        BATCH.update(running=False, current=None)
        n = len(BATCH["done"])
        E.notify("HireSignal", f"Applied to {n} job{'s' if n != 1 else ''}" +
                 (f"; {len(BATCH['needs_you'])} need you" if BATCH["needs_you"] else ""))


@app.post("/api/batch/start")
def batch_start(p: dict = Body(default={})):
    if BATCH["running"]:
        raise HTTPException(409, "Already applying.")
    ids = p.get("ids") or _batch_candidates()
    if not ids:
        raise HTTPException(400, "No jobs ready to apply to.")
    threading.Thread(target=_batch_run, args=(ids,), daemon=True).start()
    return {"count": len(ids)}


@app.post("/api/batch/stop")
def batch_stop():
    BATCH["stop"] = True
    return {"ok": True}


@app.get("/api/batch")
def batch_state():
    rows = {}
    for jid in [BATCH["current"], *BATCH["done"], *[x["id"] for x in BATCH["needs_you"]], *BATCH["queue"]]:
        r = E_().store.get(jid) if jid else None
        if r:
            rows[jid] = {"title": r["job"].get("title"), "company": r["job"].get("company")}
    return {**{k: v for k, v in BATCH.items() if k != "stop"}, "jobs": rows, "worker": worker.state if BATCH["running"] else {}}


def _autopilot():
    """After each search: apply on your behalf to the strongest new matches (if you turned Autopilot on)."""
    s = E_().settings()
    if not s.get("autopilot") or BATCH["running"] or worker.state.get("phase") not in ("idle", "submitted", "closed", None):
        return
    today = E.date.today().isoformat()
    used = sum(1 for r in E_().store.all("applied") if (r.get("applied_on") or "") == today)
    room = int(s.get("autopilot_daily_max", 10)) - used
    ids = _batch_candidates(float(s.get("autopilot_min_score", 75)))[:max(0, room)]
    if ids:
        threading.Thread(target=_batch_run, args=(ids,), daemon=True).start()


@app.post("/api/apply/submit")
def apply_submit():
    E_()
    worker.submit()
    return {"ok": True}


@app.get("/api/jobs/{job_id}/sent")
def sent(job_id: str):
    return E_().store.get_kv(f"sent:{job_id}", [])


@app.get("/api/apply/state")
def apply_state():
    E_()
    return worker.state


@app.post("/api/apply/fill")
def apply_fill():
    E_()
    worker.fill()
    return {"ok": True}


@app.post("/api/apply/close")
def apply_close():
    E_()
    worker.close()
    return {"ok": True}


@app.post("/api/jobs/{job_id}/submitted")
def submitted(job_id: str):
    _row(job_id)
    E_().submitted(job_id)
    if worker.state.get("job_id") == job_id and worker._sent:
        E_().store.set_kv(f"sent:{job_id}", worker._sent)
    worker.close()
    return {"ok": True}


@app.post("/api/jobs/{job_id}/followed_up")
def followed_up(job_id: str):
    _row(job_id)
    E_().followed_up(job_id)
    return {"ok": True}


@app.get("/api/jobs/{job_id}/follow_up_email")
def follow_up_email(job_id: str):
    _row(job_id)
    return E_().follow_up_email(job_id)


@app.post("/api/jobs/{job_id}/outcome")
def outcome(job_id: str, p: dict = Body(...)):
    _row(job_id)
    E_().set_outcome(job_id, p.get("outcome", ""))
    return {"ok": True}


@app.post("/api/jobs/{job_id}/notes")
def notes(job_id: str, p: dict = Body(...)):
    _row(job_id)
    E_().store.update(job_id, notes=p.get("notes", ""))
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def delete(job_id: str):
    E_().store.delete(job_id)
    return {"ok": True}


@app.get("/api/files/{folder}/{name}")
def file(folder: str, name: str):
    p = (E.OUT / folder / name).resolve()
    if E.OUT.resolve() not in p.parents or not p.exists():
        raise HTTPException(404)
    return FileResponse(p, filename=name if p.suffix != ".pdf" else None)


@app.get("/api/files")
def files():
    out = []
    if E.OUT.exists():
        for d in sorted(E.OUT.iterdir(), key=lambda x: -x.stat().st_mtime):
            if d.is_dir():
                out.append({"folder": d.name, "files": sorted(f.name for f in d.iterdir() if not f.name.endswith(".json")),
                            "modified": d.stat().st_mtime})
    return out


@app.post("/api/files/{folder}/reveal")
def reveal(folder: str):
    p = (E.OUT / folder).resolve()
    if platform.system() == "Darwin" and p.exists():
        subprocess.run(["open", str(p)])
    return {"ok": True}


@app.get("/api/profile")
def get_profile():
    return E_().profile()


@app.post("/api/profile")
def save_profile(p: dict = Body(...)):
    E_().save_profile(p)
    return {"ok": True}


@app.get("/api/settings")
def get_settings():
    s = E_().settings()
    s.pop("run_every_hours", None)
    s["_secrets"] = {"llm": bool(E.secret("ANTHROPIC_API_KEY")), "email": bool(E.secret("HIRESIGNAL_IMAP_PASSWORD")),
                     "adzuna": bool(E.secret("ADZUNA_APP_ID") and E.secret("ADZUNA_APP_KEY")), "jooble": bool(E.secret("JOOBLE_API_KEY"))}
    return s


@app.post("/api/settings")
def save_settings(p: dict = Body(...)):
    p.pop("_secrets", None)
    p.pop("_schedule", None)
    before = E_().settings()
    E_().save_settings(p)
    from .assistant import RULE_KEYS
    effect = {}
    if any(before.get(k) != p.get(k) for k in RULE_KEYS):
        if before.get("boost_keywords") != p.get("boost_keywords"):
            E_().rescore()
        effect = E_().apply_rules()
    return {"ok": True, "effect": effect}


@app.post("/api/hide_senior")
def hide_senior(p: dict = Body(default={})):
    return {"hidden": E_().hide_too_senior()}


@app.post("/api/boards/detect")
def detect(p: dict = Body(...)):
    r = E.detect_board(p.get("url", ""))
    if not r:
        raise HTTPException(400, "Couldn't find a Greenhouse, Lever or Ashby job board on that page.")
    return {"kind": r[0], "board": r[1]}


@app.post("/api/secrets")
def secrets(p: dict = Body(...)):
    if p.get("name") not in E.SECRET_NAMES:
        raise HTTPException(400)
    res = E.set_secret(p["name"], (p.get("value") or "").strip())
    from .limits import Budget
    if p["name"].startswith("ADZUNA"):
        Budget(E_().store, "adzuna").resume()            # a new key gets a fresh start
    if p["name"] == "JOOBLE_API_KEY":
        Budget(E_().store, "jooble").resume()
        E_().store.set_kv("jooble_host", None)           # find which Jooble site the new key belongs to
    return {"result": res}


@app.get("/api/model")
def model():
    e = E_()
    fm = E.MODELS / "fraud_metrics.json"
    dec = e.store.decisions()[-15:][::-1]
    return {"pref": e.store.get_kv("pref_stats", {}), "decisions": dec, "history": len(e.store.history()),
            "bullet_prior": sorted((e.store.get_kv("bullet_prior") or {}).items(), key=lambda kv: -kv[1])[:6],
            "fraud": json.loads(fm.read_text()) if fm.exists() else {}}


@app.post("/api/model/retrain")
def retrain():
    e = E_()
    st = e.retrain()
    e.rescore()
    return st


@app.post("/api/history/import")
async def import_history(file: UploadFile = File(...)):
    from .history import import_resumes
    e = E_()
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
        tmp.write(await file.read())
    try:
        r = import_resumes(tmp.name, e.store, e.master())
    except Exception as ex:
        raise HTTPException(400, f"Couldn't read that file: {ex}")
    finally:
        os.unlink(tmp.name)
    e.retrain()
    e.rescore()
    return r


@app.post("/api/check")
def check(p: dict = Body(...)):
    from .fraud import assess
    r = assess({"title": p.get("title", ""), "description": p.get("text", "")}, E_().fraud_model(), p.get("email", ""), p.get("site", ""))
    return r.__dict__


# ---------- connections check ----------
@app.get("/api/ping")
def ping():
    return {"app": "hiresignal", "version": VERSION}


@app.get("/api/health")
def health_cached():
    from .health import run
    return E_().store.get_kv("health") or run(E_())        # first visit: run the full check once


@app.post("/api/health")
def health_live():
    from .health import run
    return run(E_())


# ---------- Ask HireSignal ----------
_assistant = None


def A_():
    global _assistant
    if _assistant is None:
        from .assistant import Assistant
        _assistant = Assistant(E_(), start_search=lambda k="", p="": threading.Thread(
            target=E_().find, kwargs={"roles": [k] if k else None, "locations": [p] if p else None, "query": k}, daemon=True).start(),
            start_recruiters=_start_discovery)
    return _assistant


@app.get("/api/assistant")
def chat_history():
    return A_().history()


@app.post("/api/assistant")
def chat(p: dict = Body(...)):
    return A_().ask(p.get("text", ""))


@app.delete("/api/assistant")
def chat_clear():
    A_().clear()
    return {"ok": True}


@app.post("/api/rules/apply")
def rules_apply():
    return E_().apply_rules()


# ---------- recruiters & outreach ----------
def _start_discovery():
    from .recruiters import run_discovery
    if E_().store.get_kv("recruiters_status") != "running":
        _bg(run_discovery, E_())


@app.get("/api/recruiters")
def recruiters():
    from .recruiters import combined
    return combined(E_())


@app.post("/api/recruiters/discover")
def recruiters_discover():
    _start_discovery()
    return {"ok": True}


def _rec(rec_id: str) -> dict:
    from .recruiters import combined
    c = combined(E_())
    r = next((x for x in c["agencies"] + c["employers"] if x["id"] == rec_id), None)
    if not r:
        raise HTTPException(404, "Not found")
    return r


@app.get("/api/recruiters/{rec_id}/pitch")
def recruiter_pitch(rec_id: str):
    from .recruiters import pitch
    return pitch(E_(), _rec(rec_id))


@app.post("/api/recruiters/{rec_id}/outreach")
def recruiter_outreach(rec_id: str, p: dict = Body(...)):
    from .recruiters import set_outreach
    _rec(rec_id)
    if p.get("status") not in ("contacted", "followed_up", "replied", "not_a_fit", "new"):
        raise HTTPException(400, "Unknown status")
    return set_outreach(E_(), rec_id, p["status"], p.get("note", ""))


def _port_owner(port: int) -> str:
    """'' if the port is free, 'hiresignal' if HireSignal already runs there, else 'other'."""
    import socket
    import urllib.request
    with socket.socket() as sk:
        sk.settimeout(0.5)
        if sk.connect_ex(("127.0.0.1", port)) != 0:
            return ""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=2) as r:
            return "hiresignal" if json.loads(r.read()).get("app") == "hiresignal" else "other"
    except Exception:
        return "other"


def main():
    import uvicorn
    E_().after_check = _autopilot
    E_().start_scheduler()
    port = int(os.environ.get("HIRESIGNAL_PORT", "8765"))
    owner = _port_owner(port)
    if owner == "hiresignal":
        print(f"HireSignal is already running at http://127.0.0.1:{port}. Opening it. (Close the other Terminal window to stop it.)")
        webbrowser.open(f"http://127.0.0.1:{port}")
        return
    if owner == "other":
        # Another program owns this port and answers with its own errors (often "403 Forbidden"): use the next free one.
        for p in range(port + 1, port + 20):
            if not _port_owner(p):
                print(f"Port {port} is used by another program, so HireSignal is using http://127.0.0.1:{p}")
                port = p
                break
    print(f"HireSignal is running at http://127.0.0.1:{port}  (close this window to stop)")
    if not os.environ.get("HIRESIGNAL_NO_BROWSER"):
        threading.Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
