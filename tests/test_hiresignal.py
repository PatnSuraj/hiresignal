import json
from pathlib import Path

import pytest

from hiresignal.apply import Filler, answer_for, pick_option
from hiresignal.fraud import assess
from hiresignal.jobs import Job, clean, dedupe, from_ashby, from_greenhouse, from_lever, parse_alert_email, tier
from hiresignal.tailor import verify_line

FX = Path(__file__).parent / "fixtures"
PROFILE = {"first_name": "Ada", "last_name": "Lovelace", "full_name": "Ada Lovelace", "email": "ada@example.com",
           "phone": "902-555-0100", "linkedin": "https://linkedin.com/in/ada", "authorized_to_work_canada": "Yes",
           "requires_sponsorship": "No", "salary_expectation": "$80,000", "highest_education": "Bachelor's degree",
           "gender": "Female", "visible_minority": "", "_source": "Company website"}


def job(loc, wm="", title="Developer"):
    return clean(Job("t", "Co", title, loc, work_model=wm, description="Python developer"))


def test_location_order_and_exclusions():
    from hiresignal.jobs import EXCLUDED
    cases = [("Halifax, NS", "remote", 1), ("Dartmouth, NS", "hybrid", 2), ("Bedford, Nova Scotia", "onsite", 3),
             ("Elmsdale, NS", "onsite", 4), ("Truro, NS", "remote", 5), ("Sydney, NS", "onsite", 6),
             ("Toronto, ON", "remote", 7), ("Canada", "remote", 7), ("Toronto, ON", "onsite", EXCLUDED),
             ("Moncton, NB", "hybrid", EXCLUDED), ("Remote - USA", "remote", EXCLUDED)]
    for loc, wm, want in cases:
        assert tier(job(loc, wm)) == want, (loc, wm)


def test_sources_and_alert_parsing():
    gh = from_greenhouse("x", "X", json.loads((FX / "greenhouse.json").read_text()))
    lv = from_lever("y", "Y", json.loads((FX / "lever.json").read_text()))
    ab = from_ashby("z", "Z", json.loads((FX / "ashby.json").read_text()))
    assert len(gh) == 2 and "Python" in gh[0].description and "<p>" not in gh[0].description
    assert lv[0].work_model == "remote" and ab[0].work_model == "onsite"
    leads = parse_alert_email((FX / "linkedin_alert.html").read_text())
    assert [l.title for l in leads] == ["Junior Data Analyst", "AI Engineer"]
    assert leads[0].company == "Fleetway Engineering" and leads[0].url.endswith("/4012345678/") is False


def test_dedupe_keeps_longest():
    a = Job("a", "ExampleCo", "Software Developer", "Halifax, NS", description="short")
    b = Job("b", "Example Co", "Software Developer ", "Halifax", description="much longer description here")
    assert [j.source for j in dedupe([a, b])] == ["b"]


def test_rules_flag_scams_without_model():
    r = assess({"title": "Data entry", "description": "Interview on Telegram. Buy your equipment with the cheque we send."},
               None, "boss@gmail.com")
    assert r.level == "High" and len(r.reasons) >= 3
    ok = assess({"title": "Engineer", "description": "Build Python services."}, None, "a@verisk.com", "https://verisk.com")
    assert ok.level == "Low"


def test_fact_check_blocks_invented_numbers_and_tools():
    src = "Built and maintained the CI/CD and release pipeline, reducing production defects by 80%."
    assert verify_line("Owned the CI/CD release pipeline, cutting production defects by 80%.", src, set()).ok
    bad = verify_line("Built CI/CD on Kubernetes, reducing defects by 95%.", src, set())
    assert not bad.ok and any("95%" in p for p in bad.problems) and any("kubernetes" in p for p in bad.problems)


def test_answers_and_options():
    assert answer_for("Are you legally authorized to work in Canada?", PROFILE)[1] == "Yes"
    assert answer_for("Will you require visa sponsorship?", PROFILE)[1] == "No"
    assert pick_option(["Select...", "Yes", "No"], "No") == 2
    assert pick_option(["High school", "Bachelor's Degree", "Master's Degree"], "Bachelor's degree") == 1


def test_filler_never_submits_and_leaves_agreements(tmp_path):
    pw = pytest.importorskip("playwright.sync_api")
    resume = tmp_path / "Resume.pdf"; resume.write_bytes(b"%PDF-1.4")
    with pw.sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page()
        pg.goto((FX / "apply_form.html").resolve().as_uri())
        pg.evaluate("document.querySelector('form').addEventListener('submit', () => window.__submitted = true)")
        rep = Filler(PROFILE, str(resume)).fill(pg)
        assert pg.input_value("#fn") == "Ada" and pg.input_value("#em") == "ada@example.com"
        assert pg.is_checked("input[name=auth][value='1']") and pg.is_checked("input[name=spons][value='0']")
        assert not pg.is_checked("#terms")
        assert pg.evaluate("window.__submitted === undefined")
        b.close()


def test_jobs_above_suraj_level_are_hidden():
    from hiresignal.jobs import level_check
    def j(title, desc):
        return clean(Job("t", "Co", title, "Halifax, NS", description=desc))
    assert level_check(j("Software Developer", "3+ years of experience. Founded 30 years ago."))[0]
    assert level_check(j("Senior Full Stack Developer", "5 years of experience"))[0]
    assert not level_check(j("Senior Software Engineer", "7+ years of professional experience"))[0]
    for title in ("Lead Data Engineer", "Solutions Architect", "Staff ML Engineer", "Engineering Manager", "Principal Engineer"):
        assert not level_check(j(title, ""))[0], title
