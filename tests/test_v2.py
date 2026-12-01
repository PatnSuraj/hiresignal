"""HireSignal 2.0: pipeline, decision model and dashboard API."""
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FX = Path(__file__).parent / "fixtures"


@pytest.fixture()
def home(tmp_path, monkeypatch):
    for d in ("config", "models", "examples"):
        if (ROOT / d).exists():
            shutil.copytree(ROOT / d, tmp_path / d)
    (tmp_path / "models" / "preference_model.joblib").unlink(missing_ok=True)
    (tmp_path / "private").mkdir()
    shutil.copy(ROOT / "examples" / "master_resume.example.yaml", tmp_path / "private" / "master_resume.yaml")
    shutil.copy(ROOT / "examples" / "profile.example.yaml", tmp_path / "private" / "profile.yaml")
    (tmp_path / "private" / "history_seed.json").write_text(json.dumps(
        [{"title": t, "company": "X"} for t in ["Software Developer", "Software Engineer", "Full Stack Developer", "Junior Data Analyst"]]))
    monkeypatch.setenv("HIRESIGNAL_HOME", str(tmp_path))
    return tmp_path


def engine(home):
    import hiresignal.engine as E
    from hiresignal.jobs import from_ashby, from_greenhouse, from_lever
    E.SOURCE_FUNCS = {"greenhouse": lambda b, c: from_greenhouse(b, c, json.loads((FX / "greenhouse.json").read_text())),
                      "lever": lambda b, c: from_lever(b, c, json.loads((FX / "lever.json").read_text())),
                      "ashby": lambda b, c: from_ashby(b, c, json.loads((FX / "ashby.json").read_text()))}
    eng = E.Engine(home)
    s = eng.settings()
    s["boards"] = {"greenhouse": ["exampleco"], "lever": ["sampleco"], "ashby": ["otherco"]}
    eng.save_settings(s)
    return eng


def test_decision_model_ranks_your_kind_of_job_higher(home):
    eng = engine(home)
    p = eng.pref()
    assert p.ready
    dev = p.score("Software Developer", "", None)[0]
    assert dev > p.score("Registered Nurse", "", None)[0] and dev > p.score("Sales Associate", "", None)[0]


def test_pipeline_finds_scores_prepares_and_tracks(home):
    eng = engine(home)
    r = eng.find()
    assert r["new"] >= 5 and not r["errors"]
    review = eng.store.all("review")
    assert review, "best matches should be prepared automatically"
    top = review[0]
    assert top["docs"].get("resume_pdf") and (home / "out" / top["docs"]["folder"] / top["docs"]["resume_pdf"]).exists()
    assert not [x for x in eng.store.all() if "Senior Data Engineer" in x["job"]["title"]], "hybrid in Toronto is outside your areas"
    eng.submitted(top["id"])
    row = eng.store.get(top["id"])
    assert row["status"] == "applied" and row["follow_up_on"]
    eng.followed_up(top["id"])
    assert len(eng.store.get(top["id"])["follow_ups"]) == 1
    assert "Following up" in eng.follow_up_email(top["id"])["subject"]
    assert eng.find()["new"] == 0, "a second search must not add duplicates"


def test_skips_retrain_the_model(home):
    eng = engine(home)
    eng.find()
    before = eng.store.get_kv("pref_stats")["skips"]
    for r in eng.store.all()[:3]:
        eng.skip(r["id"], "Not interested in this role")
    assert eng.store.get_kv("pref_stats")["skips"] == before + 3


def test_dashboard_api(home):
    from fastapi.testclient import TestClient
    import hiresignal.web as web
    engine(home)
    web.eng = None
    c = TestClient(web.app)
    assert "HireSignal" in c.get("/").text
    r = c.post("/api/jobs", json={"company": "Acme", "title": "Junior AI Engineer", "location": "Halifax, NS",
                                  "url": "https://example.com/apply", "text": "Junior AI Engineer in Halifax. Python, AWS, LLM, RAG, Docker. 1-3 years."})
    assert r.status_code == 200 and r.json()["status"] == "review"
    jid = r.json()["id"]
    assert c.get("/api/overview").json()["counts"]["review"] == 1
    assert c.post(f"/api/jobs/{jid}/submitted").status_code == 200
    assert c.get("/api/jobs?status=applied").json()[0]["id"] == jid
    assert c.post("/api/jobs", json={"company": "", "title": "", "text": "x"}).status_code == 400
    assert c.get("/api/files/../private/profile.yaml").status_code == 404


def test_adzuna_and_jooble_feed_the_pipeline(home, monkeypatch):
    import hiresignal.engine as E
    import hiresignal.search as S
    from hiresignal.search import parse_adzuna, parse_jooble
    eng = engine(home)
    monkeypatch.setattr(E, "secret", lambda n: {"ADZUNA_APP_ID": "i", "ADZUNA_APP_KEY": "k", "JOOBLE_API_KEY": "j"}.get(n, ""))
    monkeypatch.setattr(S, "adzuna", lambda *a, **k: (parse_adzuna(json.loads((FX / "adzuna.json").read_text())), []))
    monkeypatch.setattr(S, "jooble", lambda *a, **k: (parse_jooble(json.loads((FX / "jooble.json").read_text())), []))
    html = (FX / "posting_jsonld.html").read_text()
    monkeypatch.setattr(S, "_http", lambda url, *a, **k: ("https://harbouranalytics.example/jobs/1", html) if "4501" in url else (_ for _ in ()).throw(OSError("offline")))
    r = eng.find()
    assert not r["errors"], r["errors"]
    rows = {x["job"]["title"]: x for x in eng.store.all()}
    assert "Senior Software Engineer" not in rows, "Toronto on-site job from a remote search is dropped"
    sd = rows["Software Developer"]
    assert sd["job"]["source"] == "adzuna" and sd["job"]["company_site"] == "https://harbouranalytics.example"
    assert len(sd["job"]["description"]) > 300, "full description read from the job page"
    assert rows["Junior Data Analyst"]["job"]["source"] == "jooble"


def test_custom_search_records_its_results(home):
    eng = engine(home)
    r = eng.find(roles=["Data Analyst"], locations=["Halifax, NS"], query="Data Analyst")
    ls = eng.store.get_kv("last_search")
    assert ls["query"] == "Data Analyst" and ls["roles"] == ["Data Analyst"] and len(ls["ids"]) == r["new"]


def test_missing_private_files_are_recovered(home):
    import hiresignal.engine as E
    (home / "private" / "master_resume.yaml").unlink()
    (home / "private_start").mkdir()
    (home / "private_start" / "master_resume.yaml").write_text((home / "examples" / "master_resume.example.yaml").read_text())
    eng = E.Engine(home)
    assert (home / "private" / "master_resume.yaml").exists() and eng.master().get("name")


def _run_worker(html_path, tmp_path, auto_agree, extra=""):
    import os, time, yaml
    os.environ["HIRESIGNAL_HEADLESS"] = "1"
    from hiresignal.worker import ApplyWorker
    page = tmp_path / "form.html"
    page.write_text(html_path.read_text().replace("QUESTION_PLACEHOLDER", extra))
    resume = tmp_path / "Resume.pdf"; resume.write_bytes(b"%PDF-1.4")
    prof = yaml.safe_load((ROOT / "examples" / "profile.example.yaml").read_text())
    done = []
    w = ApplyWorker(on_submitted=lambda jid, sent: done.append((jid, sent)))
    w.open("job1", page.resolve().as_uri(), prof, str(resume), None, drafter=lambda q: "I build Python services and enjoy data work.",
           auto_submit=True, auto_agree=auto_agree)
    for _ in range(60):
        time.sleep(0.5)
        if w.state["phase"] in ("submitted", "error", "closed") or (w.state["phase"] == "waiting" and w.state["blockers"]):
            break
    w.close()
    return w.state, done


def test_one_click_apply_fills_every_page_and_submits(tmp_path):
    st, done = _run_worker(FX / "multistep_form.html", tmp_path, auto_agree=True)
    assert st["phase"] == "submitted", st
    assert done and done[0][0] == "job1"
    sent = {f["label"]: f["value"] for f in done[0][1]}
    assert "Resume.pdf" in sent.values()
    assert sent.get("Why are you interested in this role?"), "open question answered (saved answer or AI draft)"


def test_one_click_apply_stops_for_terms_or_unknown_required_question(tmp_path):
    st, done = _run_worker(FX / "multistep_form.html", tmp_path, auto_agree=False)
    assert st["phase"] == "waiting" and not done and "privacy" in st["blockers"][0].lower()
    extra = '<label for="q">Which of our offices have you visited? *</label><select id="q" required><option></option><option>Moncton</option><option>Sydney</option></select>'
    st, done = _run_worker(FX / "multistep_form.html", tmp_path, auto_agree=True, extra=extra)
    assert st["phase"] == "waiting" and not done and "offices" in st["blockers"][0].lower()


def test_waits_for_person_to_do_captcha_then_submits(tmp_path):
    src = FX / "captcha_form.html"
    patched = tmp_path / "captcha_src.html"
    patched.write_text(src.read_text().replace("HUMAN_DELAY", "6000"))
    st, done = _run_worker(patched, tmp_path, auto_agree=False)
    assert st["phase"] == "submitted", st
    assert any("verification" in s.lower() for s in st["steps"]), st["steps"]
    assert done, "logged after the person finished the verification"


def test_captcha_state_ignores_invisible_recaptcha(tmp_path):
    from playwright.sync_api import sync_playwright
    from hiresignal.apply import captcha_state
    page_html = tmp_path / "inv.html"
    page_html.write_text('<iframe src="https://www.google.com/recaptcha/api2/anchor?k=t&size=invisible" width="256" height="60"></iframe>')
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page(); pg.goto(page_html.resolve().as_uri())
        assert captcha_state(pg) == "none"
        b.close()



def test_market_insights_summarise_collected_postings():
    from datetime import date
    from hiresignal.insights import compute, parse_salary
    assert parse_salary("$28 - $32 an hour") == (54600.0, 62400.0) and parse_salary("Competitive") is None
    rows = []
    for i in range(12):
        title = ["Software Developer", "Data Analyst", "AI Engineer"][i % 3]
        rows.append({"id": str(i), "status": "applied" if i < 2 else "found", "tier": 2, "outcome": "interview" if i == 0 else "",
                     "docs": {}, "found_at": date.today().isoformat() + "T09:00:00",
                     "job": {"title": title, "company": f"Co{i % 4}", "salary": f"${70 + i},000 - ${80 + i},000",
                             "skills": ["python", "sql"] + (["kubernetes"] if i % 2 else [])}})
    d = compute(rows, {"python", "sql"})
    assert d["families"][0]["count"] == 4 and d["families"][0]["salary_median"]
    assert [x["skill"] for x in d["learn"]] == ["Kubernetes"]
    assert d["funnel"]["applied"] == 2 and d["funnel"]["interview"] == 1
    assert d["notes"]
