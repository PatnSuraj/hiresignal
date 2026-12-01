"""Runs the browser for applications on its own thread, so the dashboard stays responsive.

One click on "Approve and apply" does the whole application when it can:
  open the posting → fill every page (answers, resume, cover letter, AI-written answers to open questions)
  → press Next/Continue → press Submit → wait for the employer's "thank you" page → log it.

It stops and asks you only when a person is needed: a sign-in or new account with an email code, a CAPTCHA,
a required question it can't answer, terms you haven't let it accept, or a form that rejects an answer.
You fix that one thing in the browser window and click "Submit for me" again.

The browser is a real, visible Chrome window on your Mac. Sign-ins you make there are kept in
~/.hiresignal/browser, so you only sign in to each careers site once.
"""
from __future__ import annotations

import os
import queue
import re
import threading
from pathlib import Path

from .apply import Filler, captcha_state, next_button

CONFIRM = re.compile(r"(thank(s| you) for (your )?(applying|application|submitting|interest)|application (has been |was )?(received|submitted|sent|complete)"
                     r"|we('ve| have) received your application|successfully (applied|submitted)|you('ve| have) (successfully )?applied)", re.I)
CONFIRM_URL = re.compile(r"(thank|confirmation|confirm|submitted|success|complete)", re.I)
ERROR_TEXT = re.compile(r"(is required|required field|please (enter|select|complete|fill|upload)|invalid|can't be blank|cannot be blank|must be)", re.I)
MAX_STEPS = 10
CAPTCHA_WAIT = 15 * 60     # seconds to wait for you to finish a verification


class ApplyWorker:
    """on_submitted(job_id, fields) is called when the employer's page confirms the application went through."""

    def __init__(self, on_submitted=None):
        self.on_submitted = on_submitted
        self.q: queue.Queue = queue.Queue()
        self.state = {"job_id": None, "phase": "idle", "mode": "", "summary": "", "fields": [], "blockers": [], "answers": "",
                      "error": "", "steps": [], "auto": False}
        self._sent: list[dict] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # ---------- commands from the dashboard ----------
    def open(self, job_id: str, url: str, profile: dict, resume: str | None, cover: str | None, drafter=None,
             auto_submit: bool = True, auto_agree: bool = False, allow_drafts: bool = True):
        self.state.update(job_id=job_id, phase="opening", mode="", summary="", fields=[], blockers=[], error="", steps=[], auto=auto_submit)
        self._sent = []
        self.q.put(("open", url, profile, resume, cover, drafter, auto_submit, auto_agree, allow_drafts))

    def fill(self):
        self.state.update(phase="filling")
        self.q.put(("fill",))

    def submit(self):
        self.state.update(phase="submitting", blockers=[])
        self.q.put(("submit",))

    def close(self):
        self.q.put(("close",))

    # ---------- browser thread ----------
    def _run(self):
        pw = ctx = page = filler = None
        opts = {"auto": True, "drafts": True}
        while True:
            try:
                cmd, *args = self.q.get(timeout=2)
            except queue.Empty:
                self._watch(page)
                continue
            try:
                if cmd == "open":
                    url, profile, resume, cover, drafter, auto, agree, drafts = args
                    opts = {"auto": auto, "drafts": drafts}
                    if pw is None:
                        from playwright.sync_api import sync_playwright
                        pw = sync_playwright().start()
                    if ctx is None:
                        ctx = pw.chromium.launch_persistent_context(str(Path.home() / ".hiresignal" / "browser"),
                                                                    headless=bool(os.environ.get("HIRESIGNAL_HEADLESS")), viewport=None)
                    page = ctx.new_page()
                    filler = Filler(profile, resume, cover, drafter=drafter, auto_agree=agree)
                    page.goto(url, wait_until="domcontentloaded", timeout=45000)
                    page.bring_to_front()
                    self._step("Opened the application page")
                    if filler.mode_for(page.url) == "assist":
                        self.state.update(phase="waiting", mode="assist", answers=filler.assist_text(),
                                          summary="This site doesn't allow automation. Copy your answers from the dashboard into the form, submit it, then click I submitted it.")
                        continue
                    self._open_apply_form(page)
                    rep = self._fill(page, filler)
                    if opts["auto"]:
                        self._advance(page, filler, rep, opts["drafts"])
                elif cmd == "fill" and page and filler:
                    self._fill(page, filler)
                elif cmd == "submit" and page and filler:
                    rep = self._fill(page, filler)
                    self._advance(page, filler, rep, True, forced=True)
                elif cmd == "close":
                    if page:
                        page.close()
                    page = None
                    self.state.update(job_id=None, phase="idle", mode="", summary="", fields=[], blockers=[], steps=[])
            except Exception as e:
                self.state.update(phase="error", error=f"{e.__class__.__name__}: {e}"[:400])
                if ctx is not None and "closed" in str(e).lower():
                    ctx = page = None

    def _step(self, text: str):
        self.state["steps"] = (self.state.get("steps") or []) + [text]

    def _open_apply_form(self, page):
        """Many postings show the description first; click their 'Apply' button to reach the form."""
        try:
            n_inputs = page.locator("input:visible, textarea:visible").count()
            if n_inputs >= 3:
                return
            for sel in ["a:has-text('Apply for this job')", "button:has-text('Apply for this job')", "a:has-text('Apply now')",
                        "button:has-text('Apply now')", "a:has-text('Apply')", "button:has-text('Apply')"]:
                b = page.locator(sel).first
                if b.count() and b.is_visible():
                    b.click()
                    page.wait_for_load_state("domcontentloaded")
                    page.wait_for_timeout(1500)
                    self._step("Opened the application form")
                    return
        except Exception:
            pass

    def _fill(self, page, filler: Filler):
        page.wait_for_load_state("domcontentloaded")
        rep = filler.fill(page)
        fields = [{"label": f.label[:90], "value": f.value[:300], "status": f.status, "note": f.note} for f in rep.fields]
        self._sent += [f for f in fields if f["status"] in ("filled", "drafted")]
        self.state.update(phase="waiting", mode=rep.mode, summary=rep.summary().splitlines()[0], fields=fields,
                          blockers=[b for b in rep.blockers if "never submits" not in b])
        return rep

    def _confirmed(self, page) -> bool:
        try:
            body = page.inner_text("body", timeout=2000)[:20000]
        except Exception:
            return False
        return bool(CONFIRM.search(body) or (CONFIRM_URL.search(page.url) and len(body) < 4000 and re.search(r"thank|receiv|submit", body, re.I)))

    def _done(self, page):
        jid = self.state.get("job_id")
        self.state.update(phase="submitted", summary="The employer's page confirmed your application was sent.")
        self._step("Application sent")
        if self.on_submitted and jid:
            self.on_submitted(jid, self._sent)

    def _wait_for_human(self, page) -> bool:
        """Everything else is filled; wait while you complete the verification, then carry on."""
        self.state.update(phase="captcha", blockers=["Everything is filled in. Complete the human verification in the browser window; "
                                                     "HireSignal submits the application as soon as you're done."])
        self._step("Waiting for you to complete the human verification")
        try:
            page.bring_to_front()
            from .engine import notify
            notify("HireSignal", "Complete the verification in the browser to finish your application")
        except Exception:
            pass
        waited = 0.0
        while waited < CAPTCHA_WAIT:
            if page.is_closed():
                self.state.update(phase="closed")
                return False
            if self._confirmed(page):          # some sites submit by themselves once the verification passes
                self._done(page)
                return False
            if captcha_state(page) != "pending":
                self._step("Verification done")
                return True
            page.wait_for_timeout(1500)
            waited += 1.5
        self.state.update(phase="waiting", blockers=["Still waiting for the verification. Finish it, then click Submit for me."])
        return False

    def _advance(self, page, filler: Filler, rep, allow_drafts: bool, forced: bool = False):
        """Press Next/Submit until the employer confirms, or stop at the first thing a person must do."""
        for _ in range(MAX_STEPS):
            ok, why = rep.can_continue(allow_drafts or forced)
            if why == "captcha":
                if not self._wait_for_human(page):
                    return
                rep.captcha = False
                ok, why = rep.can_continue(allow_drafts or forced)
            if not ok:
                self.state.update(phase="waiting", blockers=[why])
                return
            btn, kind = next_button(page)
            if btn is None:
                self.state.update(phase="waiting", blockers=["Couldn't find the Submit button on this page. Click it yourself; HireSignal will notice the confirmation."])
                return
            before_url = page.url
            before = page.inner_text("body", timeout=2000)[:3000]
            self.state.update(phase="submitting")
            btn.click()
            self._step("Submitted the application" if kind == "final" else "Went to the next page")
            try:
                page.wait_for_load_state("networkidle", timeout=15000)
            except Exception:
                pass
            page.wait_for_timeout(1500)
            if self._confirmed(page):
                self._done(page)
                return
            if captcha_state(page) == "pending":       # the verification popped up after Submit
                if not self._wait_for_human(page):
                    return
                page.wait_for_timeout(2500)
                if self._confirmed(page):
                    self._done(page)
                    return
                rep = self._fill(page, filler)
                continue
            after = page.inner_text("body", timeout=2000)[:3000]
            if page.url == before_url and after == before:
                errs = [l.strip() for l in after.splitlines() if ERROR_TEXT.search(l)][:4]
                self.state.update(phase="waiting", blockers=["The form didn't move on." + (" It says: " + " / ".join(errs) if errs else
                                                                                            " Check the page for a missing answer, then click Submit for me.")])
                return
            errs = [l.strip() for l in after.splitlines() if ERROR_TEXT.search(l) and len(l) < 160][:4]
            if kind == "final" and errs:
                self.state.update(phase="waiting", blockers=["The form flagged a problem: " + " / ".join(errs)])
                return
            rep = self._fill(page, filler)        # a new step of a multi-page form
        self.state.update(phase="waiting", blockers=["This form has more steps than expected. Finish it in the browser; HireSignal will notice the confirmation."])

    def _watch(self, page):
        """If you finish a form yourself, notice the employer's "thanks for applying" page."""
        if page is None or self.state.get("phase") != "waiting" or self.state.get("mode") == "assist":
            return          # on sites that ban automation, HireSignal doesn't read the page: you click "I submitted it"
        try:
            if page.is_closed():
                self.state.update(phase="closed")
                return
            if self._confirmed(page):
                self._done(page)
        except Exception:
            pass
