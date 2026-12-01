"""'Check connections': tests every outside service HireSignal uses, once, and says in plain words what's wrong."""
from __future__ import annotations

import json
import os
import platform
from datetime import datetime
from pathlib import Path

from .limits import Budget, explain, explain_llm, http_code, local_time


def _item(name, state, msg, fix=""):
    return {"name": name, "state": state, "message": msg, "fix": fix}


def check_adzuna(eng, http=None) -> dict:
    from . import engine as E
    from .search import adzuna_url, _http
    aid, akey = E.secret("ADZUNA_APP_ID"), E.secret("ADZUNA_APP_KEY")
    if not (aid and akey):
        return _item("Adzuna", "off", "Not set up.", "Add your Adzuna App ID and App Key in Settings > Job search sites.")
    b = Budget(eng.store, "adzuna")
    ok, why = b.allow()
    if not ok and not b.paused():
        return _item("Adzuna", "warn", f"Key saved. Taking a break: {why}. It starts again by itself.")
    try:
        b.record()
        _, body = (http or _http)(adzuna_url(aid, akey, "developer", "Halifax, NS", max_days=7, per_page=1))
        n = json.loads(body).get("count", 0)
        b.resume()
        return _item("Adzuna", "ok", f"Working. {n:,} developer postings near Halifax this week.")
    except Exception as e:
        code = http_code(e)
        msg = explain(f"Adzuna test: {e}")
        if code in (401, 403, 429):
            b.pause(f"Adzuna refused the key ({code})")
        return _item("Adzuna", "bad", msg)


def check_jooble(eng, http=None) -> dict:
    from . import engine as E
    from .search import JOOBLE_HOSTS, jooble_body, jooble_post
    key = E.secret("JOOBLE_API_KEY")
    if not key:
        return _item("Jooble", "off", "Not set up.", "Add your Jooble key in Settings > Job search sites.")
    b = Budget(eng.store, "jooble")
    if b.counts()["day"] >= b.lim["per_day"]:
        return _item("Jooble", "warn", "Key saved. Today's free searches are used up; Jooble starts again at 8 pm Halifax time.")
    body = jooble_body("developer", "Halifax, NS")
    body["ResultOnPage"] = 1
    errs = []
    for h in JOOBLE_HOSTS:
        try:
            b.record()
            txt = jooble_post(key, body, h, http)
            n = json.loads(txt).get("totalCount", 0)
            eng.store.set_kv("jooble_host", h)
            b.resume()
            return _item("Jooble", "ok", f"Working on {h.replace('https://', '')}. {n:,} developer postings near Halifax.")
        except Exception as e:
            code = http_code(e)
            errs.append((h, code, e))
            if code != 403:
                break
    h, code, e = errs[-1]
    if code == 429:
        b.pause("Jooble daily limit reached (429)")
        return _item("Jooble", "warn", explain("Jooble: 429"))
    if code == 403:
        return _item("Jooble", "bad", "Jooble said Forbidden (403) on both ca.jooble.org and jooble.org, so the key "
                     "itself isn't valid.", "Copy the key again from Jooble's email (ca.jooble.org/api/about) and paste it in Settings.")
    return _item("Jooble", "bad", explain(f"Jooble test: {e.__class__.__name__}: {e}"))


def check_llm() -> dict:
    from . import engine as E
    key = E.secret("ANTHROPIC_API_KEY")
    if not key:
        return _item("AI (Anthropic)", "off", "Not set up. Resumes still get tailored by picking your best real bullets; "
                     "the chat assistant answers simple commands only.", "Add an Anthropic API key in Settings > AI rewording.")
    model = os.environ.get("HIRESIGNAL_MODEL", "claude-sonnet-5-5")
    try:
        import anthropic
        c = anthropic.Anthropic(api_key=key)
        c.messages.create(model=model, max_tokens=5, messages=[{"role": "user", "content": "Say ok"}])
        return _item("AI (Anthropic)", "ok", f"Working ({model}).")
    except Exception as e:
        return _item("AI (Anthropic)", "bad", explain_llm(f"{e}"))


def check_email(eng) -> dict:
    from . import engine as E
    im = eng.settings().get("imap") or {}
    pw = E.secret("HIRESIGNAL_IMAP_PASSWORD")
    if not (im.get("user") and pw):
        return _item("Job-alert emails", "off", "Not set up.", "Add your Gmail address and app password in Settings.")
    try:
        import imaplib
        m = imaplib.IMAP4_SSL(im.get("host", "imap.gmail.com"), timeout=20)
        m.login(im["user"], pw)
        m.logout()
        return _item("Job-alert emails", "ok", f"Signed in to {im['user']}.")
    except Exception as e:
        return _item("Job-alert emails", "bad", explain(f"email: {e}"))


def check_local(eng) -> list[dict]:
    out = []
    fm = eng.fraud_model()
    out.append(_item("Fake-job detector", "ok" if fm else "warn", "Loaded." if fm else
                     "Not loaded yet; it sets itself up on the next search (about 2 minutes, once)."))
    try:
        from playwright.sync_api import sync_playwright  # noqa: F401
        cache = Path.home() / ("Library/Caches/ms-playwright" if platform.system() == "Darwin" else ".cache/ms-playwright")
        have = cache.exists() and any(p.name.startswith("chromium") for p in cache.iterdir())
        out.append(_item("Form-filler browser", "ok" if have else "bad", "Installed." if have else "Chromium isn't installed.",
                         "" if have else "In Terminal, in the HireSignal folder: source .venv/bin/activate && playwright install chromium"))
    except Exception:
        out.append(_item("Form-filler browser", "bad", "Playwright isn't installed.", "Run: bash setup.sh"))
    return out


def run(eng, live: bool = True) -> dict:
    checks = []
    if live:
        for fn in (check_adzuna, check_jooble):
            try:
                checks.append(fn(eng))
            except Exception as e:
                checks.append(_item(fn.__name__.replace("check_", "").title(), "bad", str(e)[:200]))
        checks.append(check_llm())
        checks.append(check_email(eng))
    checks += check_local(eng)
    budgets = []
    for src in ("adzuna", "jooble"):
        b = Budget(eng.store, src).summary()
        if b["paused_until"]:
            b["paused_until_local"] = local_time(b["paused_until"])
        budgets.append(b)
    last = eng.store.runs(1)
    problems = [{"raw": e, "plain": explain(e)} for e in (last[0]["errors"] if last else [])]
    res = {"at": datetime.now().isoformat(timespec="seconds"), "checks": checks, "budgets": budgets, "last_problems": problems}
    eng.store.set_kv("health", res)
    return res
