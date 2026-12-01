"""HireSignal 2.4: API limits ('403 Forbidden' fix), your own filters, Ask HireSignal, recruiters."""
import json
import urllib.error

import pytest

from test_v2 import engine, home  # noqa: F401  (fixture)


def err(code):
    return urllib.error.HTTPError("https://x", code, {403: "Forbidden", 429: "Too Many Requests"}.get(code, "Error"), {}, None)


# ---------------------------------------------------------------- limits
def test_plan_always_searches_halifax_and_rotates_the_rest():
    from hiresignal.search import plan
    roles, locs = ["A", "B", "C"], ["Halifax, NS", "Nova Scotia", "Remote Canada"]
    p1, nxt = plan(roles, locs, 5)
    assert [l for _, l in p1[:3]] == ["Halifax, NS"] * 3 and len(p1) == 5
    p2, _ = plan(roles, locs, 5, nxt)
    assert p1[3:] != p2[3:], "the non-Halifax searches take turns"


def test_jooble_uses_only_the_site_the_key_belongs_to(home):  # noqa: F811
    from hiresignal.limits import Budget
    from hiresignal.search import jooble
    eng = engine(home)
    seen = []

    def http(url, data=None, headers=None):
        seen.append(url.split("/api/")[0])
        if url.startswith("https://ca.jooble.org"):
            return url, json.dumps({"jobs": [{"title": "Developer", "company": "Acme", "location": "Halifax, NS", "link": "https://a.example/1"}]})
        raise err(403)

    b = Budget(eng.store, "jooble")
    jobs, errors = jooble("KEY", ["Developer", "Data Analyst"], ["Halifax, NS"], budget=b, sleep=lambda s: None, http=http)
    assert len(jobs) == 2 and not errors
    assert all(h == "https://ca.jooble.org" for h in seen), "a Canadian key is never sent to jooble.org"
    assert b.host == "https://ca.jooble.org"


def test_jooble_daily_limit_pauses_instead_of_retrying(home):  # noqa: F811
    from hiresignal.limits import Budget
    from hiresignal.search import jooble
    eng = engine(home)
    calls = []

    def http(url, data=None, headers=None):
        calls.append(url)
        raise err(429)

    b = Budget(eng.store, "jooble")
    jobs, errors = jooble("KEY", ["A", "B", "C"], ["Halifax, NS"], budget=b, sleep=lambda s: None, http=http)
    assert len(calls) == 1 and "429" in errors[0]
    assert b.paused() and not b.allow()[0]
    jobs, errors = jooble("KEY", ["A"], ["Halifax, NS"], budget=Budget(eng.store, "jooble"), sleep=lambda s: None, http=http)
    assert len(calls) == 1 and "paused" in errors[0]


def test_adzuna_stops_and_pauses_on_forbidden_and_stays_under_budget(home):  # noqa: F811
    from hiresignal.limits import Budget
    from hiresignal.search import adzuna
    eng = engine(home)
    calls = []

    def bad(url):
        calls.append(url)
        raise err(403)

    adzuna("id", "key", ["A", "B", "C"], ["Halifax, NS"], budget=Budget(eng.store, "adzuna"), sleep=lambda s: None, http=bad)
    assert len(calls) == 1 and Budget(eng.store, "adzuna").paused()
    Budget(eng.store, "adzuna").resume()
    ok = lambda url: (calls.append(url), (url, json.dumps({"results": []})))[1]
    b = Budget(eng.store, "adzuna")
    adzuna("id", "key", [f"R{i}" for i in range(20)], ["Halifax, NS", "Nova Scotia"], budget=b, sleep=lambda s: None, http=ok)
    assert b.used_this_run == b.lim["per_run"] < 40


def test_errors_are_explained_in_plain_words():
    from hiresignal.limits import explain
    assert "country site" in explain("Jooble 'Developer' in Halifax, NS: HTTPError: HTTP Error 403: Forbidden")
    assert "100 searches a day" in explain("Jooble 'Developer' in Halifax, NS: HTTPError: HTTP Error 429: Too Many Requests")
    assert "App ID" in explain("Adzuna 'Developer' in Halifax, NS: HTTPError: HTTP Error 403: Forbidden")


# ---------------------------------------------------------------- filters + assistant
def _seed(eng):
    from hiresignal.jobs import Job, clean
    rows = [("Software Developer", "Acme", "Build APIs in Python. 3+ years of experience."),
            ("Senior Software Engineer", "Bigco", "Requires 10+ years of experience leading teams."),
            ("Data Analyst", "Clearco", "SQL and Python. Must hold a Secret security clearance. 2 years of experience."),
            ("QA Tester", "Testco", "Manual testing. 1 year of experience.")]
    ids = []
    for t, c, d in rows:
        j = clean(Job("manual", c, t, "Halifax, NS", f"https://{c.lower()}.example/job", d * 5))
        eng._fit([j])
        sc = eng._score(j)
        sc["ai_score"] = 60
        eng.store.upsert_job(j.to_dict(), status="found", **sc)
        ids.append(j.id)
    return ids


def test_assistant_commands_change_filters_and_undo(home):  # noqa: F811
    from hiresignal.assistant import Assistant
    eng = engine(home)
    _seed(eng)
    a = Assistant(eng, start_search=lambda: None)
    visible = lambda: sorted(r["job"]["title"] for r in eng.store.all() if r["status"] == "found")
    r = a.offline("show me less jobs on 10+ years of experience roles")
    assert "already hidden" in r["reply"].lower()
    eng.apply_rules()
    assert "Senior Software Engineer" not in visible()

    r = a.offline("hide jobs mentioning security clearance")
    assert "Data Analyst" not in visible() and "undo" in r["reply"].lower()
    a.offline("hide QA jobs")
    assert visible() == ["Software Developer"]
    a.offline("undo")
    assert "QA Tester" in visible()
    a.offline("never show jobs from Acme")
    assert "Software Developer" not in visible()
    a.offline("only show jobs needing up to 2 years")
    assert eng.settings()["max_years_required"] == 2
    r = a.offline("what are my filters")
    assert "Acme" in r["reply"] and "security clearance" in r["reply"]


def test_assistant_answers_forbidden_questions_with_a_check(home, monkeypatch):  # noqa: F811
    from hiresignal import health
    from hiresignal.assistant import Assistant
    eng = engine(home)
    monkeypatch.setattr(health, "check_adzuna", lambda e: health._item("Adzuna", "bad", "Adzuna refused the request (403)."))
    monkeypatch.setattr(health, "check_jooble", lambda e: health._item("Jooble", "off", "Not set up."))
    monkeypatch.setattr(health, "check_llm", lambda: health._item("AI (Anthropic)", "off", "Not set up."))
    monkeypatch.setattr(health, "check_email", lambda e: health._item("Job-alert emails", "off", "Not set up."))
    r = Assistant(eng).offline("why am I getting forbidden errors?")
    assert "Adzuna refused" in r["reply"] and r["navigate"] == "#health"


# ---------------------------------------------------------------- recruiters
def test_recruiters_from_postings_and_pitch(home):  # noqa: F811
    from hiresignal.jobs import Job, clean
    from hiresignal.recruiters import combined, parse_found, pitch
    eng = engine(home)
    j = clean(Job("adzuna", "Robert Half", "Python Developer", "Halifax, NS", "https://rh.example/1",
                  "Our client, a growing Halifax fintech, is hiring a Python Developer. Contact jane.doe@roberthalf.example "
                  "or call 902-555-0142. " * 3))
    eng._fit([j])
    eng.store.upsert_job(j.to_dict(), status="found", **eng._score(j))
    e = clean(Job("adzuna", "Harbour Analytics", "Data Engineer", "Dartmouth, NS", "https://ha.example/2", "Build pipelines. " * 40))
    eng._fit([e])
    eng.store.upsert_job(e.to_dict(), status="found", **eng._score(e))
    c = combined(eng)
    rh = next(x for x in c["agencies"] if x["name"] == "Robert Half")
    assert rh["emails"] == ["jane.doe@roberthalf.example"] and rh["phones"] == ["(902) 555-0142"]
    assert any(x["name"] == "Harbour Analytics" for x in c["employers"])
    assert any("Aplin" in x["name"] for x in c["agencies"]), "starter list fills in"
    p = pitch(eng, rh)
    assert p["by"] == "template" and "Robert Half" in p["body"] and "Python Developer" in p["body"]
    found = parse_found('[{"name":"A","source_url":"https://a.example","email":"jobs@a.example"},'
                        '{"name":"B","source_url":"https://www.linkedin.com/in/someone"},{"name":"C"}]')
    assert [f["name"] for f in found] == ["A"], "no personal profiles, and every result needs a source"


def test_api_endpoints(home):  # noqa: F811
    from fastapi.testclient import TestClient
    import hiresignal.web as W
    engine(home)
    W.eng = None
    W._assistant = None
    c = TestClient(W.app)
    assert c.get("/api/ping").json()["app"] == "hiresignal"
    r = c.post("/api/assistant", json={"text": "hide all senior roles"}).json()
    assert "Senior" in r["reply"] or "senior" in r["reply"].lower()
    assert c.get("/api/assistant").json()[-1]["role"] == "assistant"
    assert "agencies" in c.get("/api/recruiters").json()
    assert "checks" in c.get("/api/health").json()
    assert "<title>HireSignal</title>" in c.get("/").text


def test_search_page_api_and_no_timer(home):  # noqa: F811
    import time
    from fastapi.testclient import TestClient
    import hiresignal.web as W
    engine(home)
    W.eng = None
    c = TestClient(W.app)
    assert c.post("/api/find", json={"keywords": "data analyst", "locations": ["Halifax, NS"]}).json()["ok"]
    for _ in range(60):
        time.sleep(0.5)
        last = c.get("/api/search/last").json()
        if not last["running"] and last.get("at"):
            break
    assert last["query"] == "data analyst" and last["roles"] == ["data analyst"]
    assert {q["source"] for q in last["quota"]} == {"adzuna", "jooble"}
    s = c.get("/api/settings").json()
    assert "run_every_hours" not in s and "_schedule" not in s
