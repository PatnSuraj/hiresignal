"""The automatic pipeline behind the dashboard.

find jobs → clean & de-duplicate → fake-job check → skill fit → AI pick (learned from your decisions)
→ automatically tailor resume + cover letter for the best picks → "Needs your review"
→ you approve: the form-filler opens the application in a browser → you submit → tracked, follow-ups scheduled.
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import threading
import time
import traceback
import urllib.request
from dataclasses import fields
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from pathlib import Path

import yaml

from .jobs import (EXCLUDED, SOURCE_FUNCS, Job, extract_years, level_check, rules_check, clean, company_key, dedupe, from_imap, html_to_text, norm, rank, tier)
from .prefs import PreferenceModel, ai_pick, background_sample
from .limits import Budget
from .store import Store, add_days

ROOT = Path(os.environ.get("HIRESIGNAL_HOME", Path(__file__).resolve().parent.parent))
PRIVATE = ROOT / "private"
OUT = ROOT / "out"
MODELS = ROOT / "models"
SETTINGS = PRIVATE / "settings.yaml"          # personal (your Gmail address), so kept out of git
SERVICE = "hiresignal"

TARGET_ROLES = ["AI Engineer", "Machine Learning", "ML Engineer", "Data Engineer", "Data Analyst", "Data Scientist",
                "Software Developer", "Software Engineer", "Full Stack", "Backend", "Python"]
SEARCH_ROLES = ["Software Developer", "Software Engineer", "Full Stack Developer", "Web Developer", "Python Developer",
                "AI Engineer", "Machine Learning Engineer", "Data Engineer", "Data Analyst", "Cloud Developer"]
SEARCH_LOCATIONS = ["Halifax, NS", "Nova Scotia", "Remote Canada"]
DEFAULTS = {"target_roles": TARGET_ROLES, "search_roles": SEARCH_ROLES, "search_locations": SEARCH_LOCATIONS,
            "max_days_old": 7, "auto_prepare_threshold": 55, "auto_prepare_per_run": 8, "email_days": 3,
            "follow_up_days": 7, "max_follow_ups": 2, "enrich_per_run": 60, "hide_below": 30,
            "auto_submit": True, "auto_agree": False, "review_ai_answers": False,
            "autopilot": False, "weekly_goal": 10, "autopilot_min_score": 75, "autopilot_daily_max": 10, "max_years_required": 5,
            # your own filters (Settings > My filters, or just ask HireSignal)
            "hide_senior_titles": False, "exclude_keywords": [], "exclude_title_words": [], "blocked_companies": [],
            "boost_keywords": [], "allowed_tiers": []}
SNIPPET_SOURCES = ("adzuna", "jooble")
SECRET_NAMES = ("ANTHROPIC_API_KEY", "HIRESIGNAL_IMAP_PASSWORD", "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "JOOBLE_API_KEY")


# ---------------- secrets (macOS Keychain via keyring) ----------------
def secret(name: str) -> str:
    if os.environ.get(name):
        return os.environ[name]
    try:
        import keyring
        return keyring.get_password(SERVICE, name) or ""
    except Exception:
        return ""


def set_secret(name: str, value: str) -> str:
    try:
        import keyring
        if value:
            keyring.set_password(SERVICE, name, value)
        else:
            try:
                keyring.delete_password(SERVICE, name)
            except Exception:
                pass
        os.environ.pop(name, None)
        return "saved"
    except Exception as e:
        if value:
            os.environ[name] = value   # this session only
        return f"kept for this session only ({e.__class__.__name__})"


# ---------------- boards ----------------
BOARD_PATTERNS = [
    ("greenhouse", re.compile(r"(?:boards|job-boards)(?:\.eu)?\.greenhouse\.io/(?:embed/job_board\?for=)?([A-Za-z0-9_-]+)")),
    ("greenhouse", re.compile(r"boards-api\.greenhouse\.io/v1/boards/([A-Za-z0-9_-]+)")),
    ("lever", re.compile(r"jobs\.lever\.co/([A-Za-z0-9_.-]+)")),
    ("ashby", re.compile(r"jobs\.ashbyhq\.com/([A-Za-z0-9_.%-]+)")),
]


def detect_board(url: str) -> tuple[str, str] | None:
    """Careers-page URL → (system, board name). Looks inside the page if the URL itself doesn't say."""
    for kind, rx in BOARD_PATTERNS:
        m = rx.search(url)
        if m:
            return kind, m.group(1)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 HireSignal"})
        page = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "replace")
    except Exception:
        return None
    for kind, rx in BOARD_PATTERNS:
        m = rx.search(page)
        if m and m.group(1).lower() not in ("embed", "v1"):
            return kind, m.group(1)
    return None


PRIVATE_FILES = ("profile.yaml", "master_resume.yaml", "settings.yaml", "history_seed.json", "applied_seed.json", "hiresignal.db")


def _old_private_folders(root: Path) -> list[Path]:
    """Private folders from earlier copies of HireSignal on this Mac, newest first."""
    home = Path.home()
    cands = []
    for base in (home, home / "Downloads", home / "Desktop", home / "Documents"):
        for pat in ("HireSignal*/private", "hiresignal*/private", "HireSignal*/HireSignal*/private"):
            try:
                cands += list(base.glob(pat))
            except OSError:
                pass
    me = (root / "private").resolve()
    seen, out = set(), []
    for c in cands:
        r = c.resolve()
        if r != me and r not in seen and (c / "profile.yaml").exists():
            seen.add(r)
            out.append(c)
    return sorted(out, key=lambda c: -max((f.stat().st_mtime for f in c.iterdir()), default=0))


def bootstrap_private(root: Path, private: Path) -> list[str]:
    """Fill in missing personal files (never overwrites): first from an earlier HireSignal folder on this Mac,
    then from the copy that ships in private_start/, then from the examples."""
    import shutil
    got = []
    if all((private / f).exists() for f in PRIVATE_FILES[:3]):
        return got
    for src in _old_private_folders(root) + [root / "private_start"]:
        if not src.exists():
            continue
        for f in PRIVATE_FILES:
            if not (private / f).exists() and (src / f).exists():
                shutil.copy2(src / f, private / f)
                got.append(f"{f} from {src}")
        if (src / "past_resumes").is_dir() and not (private / "past_resumes").exists():
            shutil.copytree(src / "past_resumes", private / "past_resumes")
    for f, ex in (("profile.yaml", "profile.example.yaml"), ("master_resume.yaml", "master_resume.example.yaml")):
        if not (private / f).exists() and (root / "examples" / ex).exists():
            shutil.copy2(root / "examples" / ex, private / f)
            got.append(f"{f} from examples (fill it in)")
    return got


class Engine:
    def __init__(self, root: Path | None = None):
        global ROOT, PRIVATE, OUT, MODELS, SETTINGS
        if root:
            ROOT, PRIVATE, OUT, MODELS, SETTINGS = root, root / "private", root / "out", root / "models", root / "private" / "settings.yaml"
        PRIVATE.mkdir(exist_ok=True)
        self.recovered = bootstrap_private(ROOT, PRIVATE)
        self.store = Store(PRIVATE / "hiresignal.db")
        self.busy = threading.Lock()
        self.status = {"running": False, "step": "", "last_error": ""}
        self._pref: PreferenceModel | None = None
        self._fraud = None
        self._master = None
        self._bg: list[dict] | None = None
        self.after_check = None
        from .history import load_seed
        if not self.store.get_kv("seeded"):
            load_seed(PRIVATE / "history_seed.json", self.store)
            self._load_applied_seed(PRIVATE / "applied_seed.json")
            self.store.set_kv("seeded", True)
        try:
            self.migrate()
        except Exception:
            pass

    def _load_applied_seed(self, path: Path):
        """Applications made before this version, so the tracker starts complete."""
        if not path.exists():
            return
        from .jobs import detect_place
        for a in json.loads(path.read_text()):
            j = Job("manual", a["company"], a["title"], a.get("location", ""), a.get("url", ""))
            j.province, j.country = detect_place(j)
            j.tier = tier(j)
            self.store.upsert_job(j.to_dict(), status="applied", tier=j.tier, applied_on=a["applied_on"], outcome="waiting",
                                  follow_up_on=a.get("follow_up_on"), notes="Sent: " + ", ".join(a.get("docs", [])))

    # ---------- config ----------
    def settings(self) -> dict:
        s = yaml.safe_load(SETTINGS.read_text()) if SETTINGS.exists() else {}
        s = s or {}
        s.setdefault("boards", {"greenhouse": [], "lever": [], "ashby": []})
        s.setdefault("imap", {"host": "imap.gmail.com", "user": "", "days": 3})
        for k, v in DEFAULTS.items():
            s.setdefault(k, v)
        return s

    def save_settings(self, s: dict):
        SETTINGS.parent.mkdir(exist_ok=True)
        SETTINGS.write_text("# Edited from the HireSignal dashboard (Settings).\n" + yaml.safe_dump(s, sort_keys=False, allow_unicode=True))

    def master(self) -> dict:
        from .tailor import load_master
        p = PRIVATE / "master_resume.yaml"
        if not p.exists():
            bootstrap_private(ROOT, PRIVATE)
        if not p.exists():
            raise FileNotFoundError("Your master resume is missing. Put master_resume.yaml in the private folder "
                                    f"({PRIVATE}) or re-run setup.sh.")
        self._master = load_master(p)
        return self._master

    def profile(self) -> dict:
        p = PRIVATE / "profile.yaml"
        return yaml.safe_load(p.read_text()) if p.exists() else {}

    def save_profile(self, prof: dict):
        (PRIVATE / "profile.yaml").write_text("# Your saved answers for application forms (edited in the dashboard).\n"
                                              + yaml.safe_dump(prof, sort_keys=False, allow_unicode=True))

    def fraud_model(self):
        if self._fraud is None:
            from .fraud import FraudModel
            p = MODELS / "fraud_model.joblib"
            try:
                self._fraud = FraudModel.load(p) if p.exists() else False
                if self._fraud:
                    self._fraud.predict_proba(__import__("pandas").DataFrame([{"title": "test", "description": "test"}]))
            except Exception:
                # Saved with a different scikit-learn version: retrain once from the bundled dataset (about 2 minutes)
                csv = MODELS / "fake_job_postings.csv.gz"
                if csv.exists():
                    from .fraud import train
                    self.status["step"] = "Setting up the fake-job detector (one time)"
                    self._fraud = train(csv, MODELS)
                else:
                    self._fraud = False
        return self._fraud or None

    def pref(self) -> PreferenceModel:
        if self._pref is None:
            self._pref = PreferenceModel.load(MODELS / "preference_model.joblib")
            if not self._pref.ready:
                self.retrain()
        return self._pref

    # ---------- learning ----------
    def training_sets(self):
        latest = {}
        for d in self.store.decisions():
            latest[d["job_id"]] = d          # last decision per job wins
        pos = [{"title": h["title"], "text": h["text"] if h["text"] != h["title"] else "", "years": None}
               for h in self.store.history()]
        neg = []
        for jid, d in latest.items():
            row = self.store.get(jid)
            j = row["job"] if row else {"title": "", "description": d["text"]}
            item = {"title": j.get("title", ""), "text": f"{j.get('description', '')} {j.get('requirements', '')}" or d["text"],
                    "years": j.get("years_required")}
            (pos if d["label"] == 1 else neg).append(item)
        if self._bg is None:
            self._bg = background_sample(ROOT / "data" / "raw" / "fake_job_postings.csv")
        return pos, neg, self._bg

    def retrain(self) -> dict:
        pos, neg, bg = self.training_sets()
        m = PreferenceModel()
        st = m.train(pos, neg, bg)
        st["trained_at"] = datetime.now().isoformat(timespec="seconds")
        if m.ready:
            MODELS.mkdir(exist_ok=True)
            m.save(MODELS / "preference_model.joblib")
            self._pref = m
        self.store.set_kv("pref_stats", st)
        self.store.set_kv("decisions_at_train", len(self.store.decisions()))
        return st

    def maybe_retrain(self):
        if len(self.store.decisions()) - (self.store.get_kv("decisions_at_train") or 0) >= 3:
            self.retrain()
            self.rescore()

    # ---------- scoring ----------
    def _score(self, j: Job) -> dict:
        from .fraud import assess
        out = {}
        if j.description:
            r = assess(j.to_dict(), self.fraud_model(), j.contact_email, j.company_site)
            j.fraud_level, j.fraud_score, j.fraud_reasons = r.level, r.score, r.reasons
        p, pro, con = self.pref().score(j.title, f"{j.description} {j.requirements}", j.years_required)
        if sum(1 for d in self.store.decisions() if d["label"] == 0) < 5:
            con = []      # too few skips yet to say what you avoid
        yrs = (self._master or self.master()).get("years_experience", 4)
        score, reasons = ai_pick(p, j.match, j.tier, j.fraud_level, j.years_required, yrs, pro, con, j.title,
                                 self.settings().get("target_roles"))
        boosts = [k for k in (self.settings().get("boost_keywords") or [])
                  if k and re.search(r"(?<![a-z0-9])" + re.escape(k.lower()) + r"(?![a-z0-9])",
                                     f"{j.title} {j.description}".lower())]
        if boosts and j.fraud_level != "High":
            score = min(100.0, score + min(12, 6 * len(boosts)))
            reasons = list(reasons) + [f"Mentions what you asked to see more of: {', '.join(boosts[:3])}"]
        out.update(ai_score=score, ai_reasons=reasons, fit=j.match, tier=j.tier, fraud_level=j.fraud_level)
        return out

    def _fit(self, jobs: list[Job]):
        from .tailor import master_text, master_vocab
        m = self.master()
        rank(jobs, master_text(m), sorted(master_vocab(m)), m.get("years_experience", 4))

    def rescore(self):
        rows = [r for r in self.store.all() if r["status"] in ("found", "review", "needs_info", "filtered")]
        jobs = [self._job(r) for r in rows]
        if not jobs:
            return
        self._fit([j for j in jobs])
        for j, r in zip(jobs, rows):
            sc = self._score(j)
            st = r["status"]
            if sc["tier"] == EXCLUDED and st != "filtered":
                st = "filtered"                     # outside your areas: not shown anywhere
            self.store.upsert_job(j.to_dict(), status=st, **sc)

    def migrate(self):
        """One-time updates when a new version changes how jobs are scored."""
        if self.store.get_kv("tier_version") != 2:
            self.rescore()
            for r in self.store.all("applied"):
                self.store.update(r["id"], tier=tier(self._job(r)))
            s = self.settings()
            locs = s.get("search_locations") or []
            if [l.lower() for l in locs] == ["halifax, ns", "remote canada"]:
                s["search_locations"] = SEARCH_LOCATIONS          # also search the rest of Nova Scotia
                self.save_settings(s)
            self.store.set_kv("tier_version", 2)
        if self.store.get_kv("level_version") != 1:
            self.hide_too_senior()
            self.store.set_kv("level_version", 1)

    def hide_too_senior(self) -> int:
        return self.apply_rules()["hidden"]

    def apply_rules(self) -> dict:
        """Re-check every saved job against your filters. Hides what no longer fits and brings back jobs an
        earlier filter hid that fit again (applied and skipped jobs are never touched)."""
        s = self.settings()
        hide_below = float(s.get("hide_below", 30))
        hidden, restored, why_count = 0, 0, {}
        for r in self.store.all():
            st = r["status"]
            if st not in ("found", "review", "needs_info", "filtered"):
                continue
            j = self._job(r)
            j.years_required = extract_years(f"{j.description}\n{j.requirements}")
            ok, why = rules_check(j, s)
            if st != "filtered" and not ok:
                self.store.update(r["id"], status="filtered", notes=f"Hidden: {why}")
                hidden += 1
                key = re.sub(r" \(.*", "", why)
                why_count[key] = why_count.get(key, 0) + 1
            elif st == "filtered" and ok and (r.get("notes") or "").startswith("Hidden:") \
                    and r["tier"] != EXCLUDED and (r["ai_score"] or 0) >= hide_below and r["fraud_level"] != "High":
                self.store.update(r["id"], status="review" if r["docs"] else "found", notes="")
                restored += 1
        return {"hidden": hidden, "restored": restored, "reasons": why_count}

    @staticmethod
    def _job(row: dict) -> Job:
        names = {f.name for f in fields(Job)}
        return Job(**{k: v for k, v in row["job"].items() if k in names})

    # ---------- finding ----------
    def _is_dupe(self, j: Job, existing: list[dict]) -> bool:
        for r in existing:
            e = r["job"]
            if company_key(e.get("company", "")) == company_key(j.company) and \
                    SequenceMatcher(None, norm(e.get("title", "")), norm(j.title)).ratio() > 0.9:
                return True
        return False

    def _gather(self, s: dict, errors: list[str]) -> list[Job]:
        from .search import adzuna, jooble
        found: list[Job] = []
        for kind, fn in SOURCE_FUNCS.items():
            for b in s["boards"].get(kind, []) or []:
                board, company = (b, b) if isinstance(b, str) else (b["board"], b.get("company") or b["board"])
                try:
                    found += fn(board, company)
                except Exception as e:
                    errors.append(f"{kind}/{board}: {e.__class__.__name__}: {e}")
        roles, locs = s.get("search_roles") or [], s.get("search_locations") or []
        aid, akey = secret("ADZUNA_APP_ID"), secret("ADZUNA_APP_KEY")
        if aid and akey and roles:
            self.status["step"] = "Searching Adzuna"
            b = Budget(self.store, "adzuna")
            got, err = adzuna(aid, akey, roles, locs, int(s.get("max_days_old", 7)), budget=b,
                              offset=int(self.store.get_kv("adzuna_offset") or 0))
            self.store.set_kv("adzuna_offset", getattr(b, "next_offset", 0))
            found += got
            errors += err[:3]
        jk = secret("JOOBLE_API_KEY")
        if jk and roles:
            self.status["step"] = "Searching Jooble"
            b = Budget(self.store, "jooble")
            got, err = jooble(jk, roles, locs, host=self.store.get_kv("jooble_host"), budget=b,
                              offset=int(self.store.get_kv("jooble_offset") or 0))
            self.store.set_kv("jooble_offset", getattr(b, "next_offset", 0))
            if getattr(b, "host", None):
                self.store.set_kv("jooble_host", b.host)
            found += got
            errors += err[:3]
        pw, im = secret("HIRESIGNAL_IMAP_PASSWORD"), s.get("imap") or {}
        if im.get("user") and pw:
            self.status["step"] = "Reading job-alert emails"
            try:
                found += from_imap(im.get("host", "imap.gmail.com"), im["user"], pw, int(s.get("email_days", 3)))
            except Exception as e:
                errors.append(f"email: {e.__class__.__name__}: {e}")
        return found

    def sync_past_resumes(self) -> dict | None:
        """Resumes dropped into private/past_resumes/ are learned from automatically on the next search."""
        folder = PRIVATE / "past_resumes"
        if not folder.exists():
            return None
        files = sorted(p.name for p in folder.rglob("*") if p.suffix.lower() in (".pdf", ".docx"))
        if not files or self.store.get_kv("past_resumes_seen") == files:
            return None
        from .history import import_resumes
        r = import_resumes(folder, self.store, self.master())
        self.store.set_kv("past_resumes_seen", files)
        self.retrain()
        return r

    def find(self, roles: list[str] | None = None, locations: list[str] | None = None, max_days: int | None = None,
             query: str = "") -> dict:
        """One search, started by you. roles/locations override Settings for a one-off search."""
        from .search import can_fetch, enrich
        if not self.busy.acquire(blocking=False):
            return {"error": "A search is already running."}
        lock = _ProcessLock(PRIVATE / ".search.lock")
        if not lock.acquire():
            self.busy.release()
            return {"error": "A search is already running in the background."}
        run = self.store.start_run()
        errors, found, new, prepared = [], [], 0, 0
        try:
            self.status.update(running=True, step="Learning from your past resumes", last_error="")
            try:
                self.sync_past_resumes()
            except Exception as e:
                errors.append(f"past resumes: {e.__class__.__name__}: {e}")
            self.status["step"] = "Searching job boards"
            s = self.settings()
            if roles:
                s["search_roles"] = roles
                s["boards"] = {}                  # a one-off search looks only at the job sites
            if locations:
                s["search_locations"] = locations
            if max_days:
                s["max_days_old"] = int(max_days)
            self.status["step"] = "Searching job sites"
            found = self._gather(s, errors)
            self.status["step"] = "Reading full job descriptions"
            existing = self.store.all()
            known = {r["id"] for r in existing}
            fresh = [j for j in dedupe([clean(j) for j in found]) if j.id not in known and not self._is_dupe(j, existing)]
            # API results outside your areas (e.g. a "remote" search returning an on-site Toronto job) are dropped
            fresh = [j for j in fresh if tier(j) != EXCLUDED]
            fresh = [j for j in fresh if rules_check(j, s)[0]]          # your level and your own filters
            roles = [r.lower() for r in (s.get("target_roles") or []) + (s.get("search_roles") or [])]
            short = [j for j in fresh if j.source in SNIPPET_SOURCES and len(j.description) < 800 and can_fetch(j.url)]
            short.sort(key=lambda j: (not any(r in j.title.lower() for r in roles), tier(j)))
            for j in short[: int(s.get("enrich_per_run", 60))]:
                if enrich(j):
                    clean(j)
            self.status["step"] = "Checking and ranking jobs"
            self._fit(fresh)
            th, hide = float(s["auto_prepare_threshold"]), float(s.get("hide_below", 30))
            for j in fresh:
                sc = self._score(j)
                desc = j.description.strip()
                snippet = j.source in SNIPPET_SOURCES and len(desc) < 400   # APIs give a summary, not the posting
                if not desc or (snippet and sc["ai_score"] >= th):
                    st = "needs_info"            # good match, but only a short summary: paste the full posting
                elif sc["ai_score"] < hide or sc["fraud_level"] == "High":
                    st = "filtered"
                else:
                    st = "found"
                self.store.upsert_job(j.to_dict(), status=st, **sc)
            new = len(fresh)
            self.store.set_kv("last_search", {"at": datetime.now().isoformat(timespec="seconds"), "query": query,
                                              "roles": s.get("search_roles"), "locations": s.get("search_locations"),
                                              "ids": [j.id for j in fresh]})
            prepared = self.auto_prepare()
        except Exception as e:
            errors.append(f"{e.__class__.__name__}: {e}")
            self.status["last_error"] = traceback.format_exc(limit=3)
        finally:
            notes = [e for e in errors if " paused" in e[:20]]          # an API resting is not an error
            errors = [e for e in errors if e not in notes]
            self.store.set_kv("last_run_notes", notes)
            self.store.finish_run(run, len(found), new, prepared, errors)
            self.status.update(running=False, step="")
            lock.release()
            self.busy.release()
        if prepared:
            notify("HireSignal", f"{prepared} new job{'s' if prepared != 1 else ''} ready for your review")
        if self.after_check:
            try:
                self.after_check()          # Autopilot: apply to the strongest new matches, if you turned it on
            except Exception:
                self.status["last_error"] = traceback.format_exc(limit=3)
        return {"found": len(found), "new": new, "prepared": prepared, "errors": errors}

    def auto_prepare(self) -> int:
        s = self.settings()
        cands = [r for r in self.store.all("found")
                 if r["ai_score"] >= float(s["auto_prepare_threshold"]) and r["fraud_level"] != "High" and r["tier"] != EXCLUDED
                 and (r["job"].get("source") not in SNIPPET_SOURCES or len((r["job"].get("description") or "").strip()) >= 400)]
        cands.sort(key=lambda r: -r["ai_score"])
        n = 0
        for r in cands[: int(s["auto_prepare_per_run"])]:
            self.status["step"] = f"Tailoring resume for {r['job'].get('company')}"
            try:
                self.prepare(r["id"], auto=True)
                n += 1
            except Exception as e:
                self.store.update(r["id"], notes=f"Couldn't prepare documents: {e}")
        return n

    # ---------- actions ----------
    def prepare(self, job_id: str, auto: bool = False) -> dict:
        from .tailor import LLM, build_documents, slug
        os.environ.setdefault("ANTHROPIC_API_KEY", secret("ANTHROPIC_API_KEY"))
        if not os.environ.get("ANTHROPIC_API_KEY"):
            os.environ.pop("ANTHROPIC_API_KEY", None)
        row = self.store.get(job_id)
        j = self._job(row)
        if not j.description.strip():
            raise ValueError("Paste the job description first.")
        if not j.company.strip() or not j.title.strip():
            raise ValueError("Add the company and job title first.")
        folder = OUT / f"{slug(j.company)}_{slug(j.title)[:30]}"
        m = dict(self.master())
        m.setdefault("availability", self.profile().get("earliest_start", ""))
        r = build_documents(m, j, folder, LLM(), self.store.get_kv("bullet_prior") or {})
        docs = {k: Path(v).name for k, v in r.items() if k in ("resume_pdf", "resume_docx", "cover_pdf", "cover_docx", "report")}
        docs["folder"] = folder.name
        self.store.update(job_id, docs=docs, ats=r["ats_coverage"], missing=r["missing"], status="review")
        if not auto:
            self.store.add_decision(job_id, 1, "asked to prepare", j.title)
        return docs

    def add_manual(self, url: str, text: str, company: str, title: str, location: str, email: str = "", site: str = "") -> str:
        existing = next((r for r in self.store.all() if r["job"].get("url") == url and url), None)
        if existing:
            j = self._job(existing)
            j.description = text or j.description
            j.company, j.title, j.location = company or j.company, title or j.title, location or j.location
            j.lead_only = False
            old_id = existing["id"]
        else:
            j = Job("manual", company, title, location, url, text, contact_email=email, company_site=site)
            old_id = None
        j = clean(j)
        self._fit([j])
        if old_id and old_id != j.id:
            self.store.delete(old_id)
        sc = self._score(j)
        self.store.upsert_job(j.to_dict(), status="found", **sc)
        if not existing:
            self.store.add_decision(j.id, 1, "added it myself", j.title)
        st = self.settings()
        if j.description.strip() and sc["ai_score"] >= float(st["auto_prepare_threshold"]) and sc["fraud_level"] != "High":
            try:
                self.prepare(j.id, auto=True)
            except Exception as e:
                self.store.update(j.id, notes=f"Couldn't prepare documents: {e}")
        return j.id

    def skip(self, job_id: str, reason: str):
        row = self.store.get(job_id)
        self.store.update(job_id, status="skipped", skip_reason=reason)
        self.store.add_decision(job_id, 0, reason, row["job"].get("title", "") if row else "")
        self.maybe_retrain()

    def restore(self, job_id: str):
        row = self.store.get(job_id)
        self.store.update(job_id, status="review" if row and row["docs"] else "found", skip_reason="")

    def submitted(self, job_id: str):
        t = date.today().isoformat()
        self.store.update(job_id, status="applied", applied_on=t, outcome="waiting",
                          follow_up_on=add_days(t, int(self.settings()["follow_up_days"])))
        row = self.store.get(job_id)
        self.store.add_decision(job_id, 1, "applied", row["job"].get("title", ""))
        self.maybe_retrain()

    def followed_up(self, job_id: str):
        row = self.store.get(job_id)
        s = self.settings()
        log = row["follow_ups"] + [date.today().isoformat()]
        nxt = add_days(date.today().isoformat(), int(s["follow_up_days"])) if len(log) < int(s["max_follow_ups"]) else None
        self.store.update(job_id, follow_ups=log, follow_up_on=nxt)

    def set_outcome(self, job_id: str, outcome: str):
        f = {"outcome": outcome}
        if outcome in ("interview", "offer"):          # the strongest signal of a good fit
            row = self.store.get(job_id)
            self.store.add_decision(job_id, 1, f"got an {outcome}" if outcome == "offer" else "got an interview",
                                    row["job"].get("title", "") if row else "")
        if outcome in ("interview", "offer", "rejected", "no_response"):
            f["follow_up_on"] = None
        self.store.update(job_id, **f)

    def follow_up_email(self, job_id: str) -> dict:
        row = self.store.get(job_id)
        j, prof = row["job"], self.profile()
        n = len(row["follow_ups"])
        subj = f"Following up: {j.get('title')} application"
        when = row.get("applied_on") or "recently"
        body = (f"Hello,\n\nI applied for the {j.get('title')} role at {j.get('company')} on {when} and wanted to follow up. "
                f"I'm still very interested in the position and would be glad to share anything else that helps your review.\n\n"
                f"Thank you for your time.\n\nBest regards,\n{prof.get('full_name', '')}\n{prof.get('phone', '')}\n{prof.get('email', '')}")
        if n >= 1:
            body = body.replace("wanted to follow up", "wanted to check in once more")
        return {"to": j.get("contact_email", ""), "subject": subj, "body": body}

    # ---------- dashboard data ----------
    def overview(self) -> dict:
        rows = self.store.all()
        t = date.today().isoformat()
        by = lambda s: [r for r in rows if r["status"] == s]
        due = [r for r in rows if r["status"] == "applied" and r["follow_up_on"] and r["follow_up_on"] <= t]
        wk = (date.today() - timedelta(days=6)).isoformat()
        return {"counts": {"review": len(by("review")), "needs_info": len(by("needs_info")), "found": len(by("found")),
                           "applied": len(by("applied")), "skipped": len(by("skipped")), "follow_ups_due": len(due),
                           "applied_this_week": sum(1 for r in by("applied") if (r["applied_on"] or "") >= wk),
                           "interviews": sum(1 for r in rows if r["outcome"] == "interview"),
                           "offers": sum(1 for r in rows if r["outcome"] == "offer")},
                "runs": self.store.runs(5), "status": self.status, "pref": self.store.get_kv("pref_stats", {}),
                "llm": bool(secret("ANTHROPIC_API_KEY")), "email": bool(secret("HIRESIGNAL_IMAP_PASSWORD")),
                "adzuna": bool(secret("ADZUNA_APP_ID") and secret("ADZUNA_APP_KEY")), "jooble": bool(secret("JOOBLE_API_KEY")),
                "notes": self.store.get_kv("last_run_notes", []) or [],
                "name": (self.profile().get("preferred_name") or self.profile().get("first_name") or "").split(" ")[0], "recovered": self.recovered,
                "decisions": len(self.store.decisions()), "history": len(self.store.history())}

    # ---------- reminders (searches only run when you start them) ----------
    def start_scheduler(self):
        """No automatic searching: this only reminds you about follow-ups once a day while the dashboard is open,
        and removes the old background-search job if an earlier version installed it."""
        try:
            from . import schedule
            if schedule.status() == "on":
                schedule.uninstall()
        except Exception:
            pass

        def loop():
            try:
                self.pref()          # train the decision model on first start
            except Exception:
                self.status["last_error"] = traceback.format_exc(limit=3)
            told = ""
            while True:
                t = date.today().isoformat()
                if told != t:
                    n = sum(1 for r in self.store.all("applied") if r["follow_up_on"] and r["follow_up_on"] <= t)
                    if n:
                        notify("HireSignal", f"{n} follow-up{'s' if n != 1 else ''} due today")
                    told = t
                time.sleep(1800)
        threading.Thread(target=loop, daemon=True).start()


class _ProcessLock:
    """Stops the background schedule and the open dashboard from searching at the same moment."""

    def __init__(self, path: Path):
        self.path, self.fh = path, None

    def acquire(self) -> bool:
        try:
            import fcntl
            self.fh = open(self.path, "w")
            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except ImportError:
            return True
        except OSError:
            return False

    def release(self):
        if self.fh:
            try:
                import fcntl
                fcntl.flock(self.fh, fcntl.LOCK_UN)
            except Exception:
                pass
            self.fh.close()
            self.fh = None


def notify(title: str, msg: str):
    if platform.system() == "Darwin":
        try:
            subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "{title}"'], timeout=5)
        except Exception:
            pass
