"""Application form-filler. Runs on YOUR computer, in a visible browser window.

What it does on a company careers page (Greenhouse, Lever, Ashby, Workday, most ATS forms):
  * fills text fields, dropdowns, yes/no radios and checkboxes from profile.yaml
  * uploads the tailored resume and cover letter
  * drafts answers to free-text questions (only with an LLM key, only from your resume facts)
    and shows them to you before they go in
  * on a sign-up page: fills email + a strong generated password and saves the password in
    your operating system's keychain
  * STOPS for anything a person must do: email verification codes, CAPTCHAs, terms you agree
    to, and the final Submit button. It never clicks Submit.

On LinkedIn, Indeed and SimplyHired it switches to assist mode: it opens the page and prints
your answers for copy-paste, but does not touch the page. Those sites ban automation tools,
and an account ban in the middle of a job search costs far more than the minutes saved.
"""
from __future__ import annotations

import json
import re
import secrets
import string
from dataclasses import dataclass, field
from datetime import date, timedelta
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import urlparse

ASSIST_ONLY = ("linkedin.com", "indeed.com", "indeed.ca", "simplyhired.com", "simplyhired.ca", "glassdoor.")
CAPTCHA_HINTS = ("recaptcha", "hcaptcha", "challenges.cloudflare.com", "turnstile", "arkoselabs", "funcaptcha")

# (pattern on the field's label/name, profile key or lambda(profile) -> value). First match wins.
RULES: list[tuple[str, object]] = [
    (r"\b(first|given)[ _-]?name|fname\b", "first_name"),
    (r"\b(last|family|sur)[ _-]?name|lname\b", "last_name"),
    (r"\bpreferred[ _-]?name\b", "preferred_name"),
    (r"^(full[ _-]?)?name$|\bfull[ _-]?name\b|legal name", "full_name"),
    (r"e-?mail", "email"),
    (r"phone|mobile|cell", "phone"),
    (r"linkedin", "linkedin"),
    (r"github", "github"),
    (r"portfolio|personal (web)?site|^website$|website url|other website", "portfolio"),
    (r"address( line)? ?1|street|^address$", "address_line1"),
    (r"\bcity\b|town", "city"),
    (r"postal|zip", "postal_code"),
    (r"province|state|region", "province"),
    (r"country", "country"),
    (r"(current|present) (location|city)|where are you (located|based)|^location$", "current_location"),
    (r"(legally )?(authori[sz]ed|eligible|entitled) to work|work permit|right to work", "authorized_to_work_canada"),
    (r"sponsor", "requires_sponsorship"),
    (r"citizenship|immigration status|residency status|status in canada", "citizenship_status"),
    (r"background|criminal|credit check|police check", "background_check"),
    (r"security clearance|clearance level", "security_clearance"),
    (r"relocat", "willing_to_relocate"),
    (r"travel", "willing_to_travel"),
    (r"commut|reliable transportation|transport", "commute"),
    (r"driver'?s? licen[cs]e|driving licen", "drivers_licence"),
    (r"start date|available to start|availability|earliest", "earliest_start"),
    (r"notice period|notice", "notice_period"),
    (r"salary|compensation|pay expectation|desired pay|expected pay", "salary_expectation"),
    (r"years? (of )?(professional |relevant |work )?experience|how many years", "years_experience"),
    (r"current (job )?title|current position", "current_title"),
    (r"current (employer|company)|most recent employer", "current_employer"),
    (r"highest (level of )?education|education level|degree level", "highest_education"),
    (r"degree|field of study|major", "degree"),
    (r"school|university|college|institution", "school"),
    (r"graduat", "graduation_year"),
    (r"language", "languages"),
    (r"gender", "gender"),
    (r"indigenous|aboriginal|first nations|métis|metis|inuit", "indigenous"),
    (r"disabilit", "disability"),
    (r"visible minority|racial|racialized", "visible_minority"),
    (r"ethnic|race", "ethnicity"),
    (r"how did you hear|where did you (hear|find|see)|referral source|source", lambda p: p.get("_source", "Company website")),
]

YES = {"yes", "y", "true"}
NO = {"no", "n", "false"}


@dataclass
class FieldReport:
    label: str
    kind: str
    value: str = ""
    status: str = ""          # filled / skipped / needs_you / drafted
    note: str = ""
    required: bool = False


@dataclass
class PageReport:
    url: str
    mode: str                 # fill / assist / signup
    fields: list[FieldReport] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    captcha: bool = False
    buttons: list[str] = field(default_factory=list)

    @property
    def missing(self) -> list[FieldReport]:
        """Fields the form needs that HireSignal couldn't answer."""
        return [f for f in self.fields if f.status == "needs_you" and (f.required or f.kind == "file" and "resume" in f.label.lower())]

    @property
    def drafted(self) -> list[FieldReport]:
        return [f for f in self.fields if f.status == "drafted"]

    def can_continue(self, allow_drafts: bool = True) -> tuple[bool, str]:
        if self.mode in ("login", "signup"):
            return False, "This page needs a sign-in or new account (and usually an email code). Finish that step, then click Submit for me."
        if self.captcha:
            return False, "captcha"
        if self.missing:
            return False, "Fill in: " + "; ".join(f.label[:60] for f in self.missing[:5])
        if self.drafted and not allow_drafts:
            return False, "Check the AI-written answers in the form, then click Submit for me."
        return True, ""

    def summary(self) -> str:
        filled = [f for f in self.fields if f.status in ("filled", "drafted")]
        need = [f for f in self.fields if f.status == "needs_you"]
        lines = [f"{len(filled)} fields filled, {len(need)} need you."]
        lines += [f"  ✓ {f.label[:60]} = {f.value[:60]}" + (" (drafted, check it)" if f.status == "drafted" else "") for f in filled]
        lines += [f"  ✗ {f.label[:60]}  {f.note}" for f in need]
        lines += [f"  ! {b}" for b in self.blockers]
        return "\n".join(lines)


def answer_for(label: str, profile: dict) -> tuple[str, str] | None:
    """Return (profile_key, value) for a field label, or None."""
    lab = " ".join(label.lower().split())
    if not lab:
        return None
    for pat, key in RULES:
        if re.search(pat, lab):
            val = key(profile) if callable(key) else profile.get(key, "")
            return (key if isinstance(key, str) else "source", str(val) if val is not None else "")
    # Fallback: compare with the answer bank's own questions ("extra_answers" in profile.yaml)
    best, score = None, 0.0
    for q, a in (profile.get("extra_answers") or {}).items():
        s = SequenceMatcher(None, lab, q.lower()).ratio()
        if s > score:
            best, score = (q, str(a)), s
    return best if score >= 0.72 else None


def pick_option(options: list[str], wanted: str) -> int | None:
    """Choose the dropdown/radio option that means the same as `wanted`."""
    w = wanted.strip().lower()
    if not w:
        return None
    clean = [o.strip().lower() for o in options]
    if w in YES or w.startswith("yes"):
        for i, o in enumerate(clean):
            if o in YES or o.startswith("yes"):
                return i
    if w in NO or w.startswith("no") and not w.startswith("nova"):
        for i, o in enumerate(clean):
            if o in NO or o.startswith("no,") or o == "no" or o.startswith("no ") and "not" not in o[:3]:
                return i
    for i, o in enumerate(clean):
        if o == w:
            return i
    scores = [SequenceMatcher(None, w, o).ratio() + (0.3 if w in o or o in w else 0) for o in clean]
    i = max(range(len(scores)), key=lambda k: scores[k]) if scores else None
    return i if i is not None and scores[i] >= 0.6 else None


def strong_password(n: int = 20) -> str:
    alphabet = string.ascii_letters + string.digits + "!@#$%^&*-_"
    while True:
        p = "".join(secrets.choice(alphabet) for _ in range(n))
        if any(c.islower() for c in p) and any(c.isupper() for c in p) and any(c.isdigit() for c in p) and any(c in "!@#$%^&*-_" for c in p):
            return p


def save_password(site: str, username: str, password: str) -> str:
    try:
        import keyring
        keyring.set_password(f"hiresignal:{site}", username, password)
        return "saved to your system keychain"
    except Exception as e:  # no keychain backend (e.g. a headless server)
        return f"NOT saved to a keychain ({e.__class__.__name__}). Copy it into your password manager now: {password}"


# JavaScript run inside the page: list every visible form control with its best human label.
COLLECT_JS = r"""
() => {
  const vis = el => { const r = el.getBoundingClientRect(); const s = getComputedStyle(el);
    return (r.width > 0 || r.height > 0 || el.type === 'file') && s.visibility !== 'hidden' && s.display !== 'none'; };
  const labelOf = el => {
    if (el.labels && el.labels.length) return [...el.labels].map(l => l.innerText).join(' ');
    if (el.getAttribute('aria-label')) return el.getAttribute('aria-label');
    const by = el.getAttribute('aria-labelledby');
    if (by) return by.split(' ').map(id => (document.getElementById(id) || {}).innerText || '').join(' ');
    const fs = el.closest('fieldset'); if (fs && fs.querySelector('legend') && (el.type === 'radio' || el.type === 'checkbox')) return fs.querySelector('legend').innerText;
    const wrap = el.closest('div,li,p,td'); if (wrap) { const t = wrap.innerText.split('\n')[0]; if (t && t.length < 200) return t; }
    return el.placeholder || el.name || el.id || '';
  };
  const out = []; let i = 0;
  document.querySelectorAll('input, select, textarea').forEach(el => {
    if (['hidden', 'submit', 'button', 'image', 'reset'].includes(el.type) || el.disabled || !vis(el)) return;
    el.setAttribute('data-hs', String(i));
    const o = { hs: String(i++), tag: el.tagName.toLowerCase(), type: (el.type || '').toLowerCase(), name: el.name || '',
      label: (labelOf(el) || '').replace(/\s+/g, ' ').replace(/\*/g, '').trim(), required: el.required || el.getAttribute('aria-required') === 'true',
      value: el.type === 'checkbox' || el.type === 'radio' ? (el.checked ? 'checked' : '')
           : el.tagName === 'SELECT' ? (el.selectedIndex > 0 ? el.options[el.selectedIndex].text.trim() : '') : (el.value || '') };
    if (el.type === 'radio' || el.type === 'checkbox') {
      const own = el.labels && el.labels.length ? el.labels[0].innerText.trim() : (el.value || '');
      o.option = own; o.group = el.name || o.label;
      const fs = el.closest('fieldset'); o.question = fs && fs.querySelector('legend') ? fs.querySelector('legend').innerText.replace(/\*/g, '').trim() : o.label;
    }
    if (el.tagName === 'SELECT') o.options = [...el.options].map(x => x.text.trim());
    out.push(o);
  });
  const btns = [...document.querySelectorAll('button, input[type=submit]')].filter(vis).map(b => (b.innerText || b.value || '').trim());
  const frames = [...document.querySelectorAll('iframe')].map(f => f.src || '');
  return { fields: out, buttons: btns, frames };
}
"""


class Filler:
    def __init__(self, profile: dict, resume_path: str | None = None, cover_path: str | None = None,
                 drafter=None, confirm=None, auto_agree: bool = False):
        """drafter(question) -> str drafts free-text answers (optional, LLM-backed).
        confirm(prompt) -> str asks the person (defaults to input())."""
        self.p = profile
        self.resume = resume_path
        self.cover = cover_path
        self.drafter = drafter
        self.confirm = confirm or input
        self.auto_agree = auto_agree

    def mode_for(self, url: str) -> str:
        host = urlparse(url).netloc.lower()
        return "assist" if any(h in host for h in ASSIST_ONLY) else "fill"

    def assist_text(self) -> str:
        keys = ["full_name", "email", "phone", "city", "linkedin", "github", "portfolio", "authorized_to_work_canada",
                "requires_sponsorship", "earliest_start", "notice_period", "salary_expectation", "years_experience"]
        return "\n".join(f"{k.replace('_', ' ').title():<28} {self.p.get(k, '')}" for k in keys)

    def fill(self, page) -> PageReport:
        info = page.evaluate(COLLECT_JS)
        rep = PageReport(page.url, "fill")
        if captcha_state(page) == "pending":
            rep.blockers.append("Human verification (CAPTCHA) on this page: complete it in the browser and HireSignal carries on by itself.")
            rep.captcha = True
        rep.buttons = info["buttons"]
        pw = [f for f in info["fields"] if f["type"] == "password"]
        if pw:
            rep.mode = "signup" if len(pw) >= 2 else "login"
        done_groups: set[str] = set()
        for f in info["fields"]:
            loc = page.locator(f'[data-hs="{f["hs"]}"]')
            label = f["label"] or f["name"]
            if f["type"] == "password":
                continue
            if f["type"] == "file":
                lab = label.lower()
                path = self.cover if ("cover" in lab or "letter" in lab) else self.resume if ("resume" in lab or "cv" in lab or "attach" in lab) else None
                if path and Path(path).exists():
                    loc.set_input_files(path)
                    rep.fields.append(FieldReport(label, "file", Path(path).name, "filled"))
                else:
                    rep.fields.append(FieldReport(label, "file", "", "needs_you", "no matching document", f["required"]))
                continue
            if f["type"] in ("radio", "checkbox"):
                g = f["group"]
                if g in done_groups:
                    continue
                done_groups.add(g)
                group = [x for x in info["fields"] if x.get("group") == g]
                q = group[0].get("question") or label
                if f["type"] == "checkbox" and len(group) == 1 and re.search(r"agree|terms|privacy|consent|certify|acknowledge", q + " " + (f.get("option") or ""), re.I):
                    if self.auto_agree and not re.search(r"marketing|newsletter|promotion|offers|text messages|sms", q + " " + (f.get("option") or ""), re.I):
                        if not page.locator(f'[data-hs="{f["hs"]}"]').is_checked():
                            page.locator(f'[data-hs="{f["hs"]}"]').check()
                        rep.fields.append(FieldReport(q, "checkbox", "agreed", "filled", "you allowed HireSignal to accept these", f["required"]))
                    else:
                        rep.fields.append(FieldReport(q, "checkbox", "", "needs_you", "agreement: tick it yourself if you agree", True))
                    continue
                ans = answer_for(q, self.p)
                if not ans or not ans[1]:
                    rep.fields.append(FieldReport(q, f["type"], "", "needs_you" if f["required"] else "skipped", "no saved answer", f["required"]))
                    continue
                idx = pick_option([x.get("option") or "" for x in group], ans[1])
                if idx is None:
                    rep.fields.append(FieldReport(q, f["type"], "", "needs_you", f"saved answer '{ans[1][:40]}' doesn't match the choices", f["required"]))
                    continue
                page.locator(f'[data-hs="{group[idx]["hs"]}"]').check()
                rep.fields.append(FieldReport(q, f["type"], group[idx].get("option", ""), "filled"))
                continue
            if f["value"]:
                rep.fields.append(FieldReport(label, f["tag"], f["value"], "skipped", "already filled"))
                continue
            ans = answer_for(label, self.p)
            if f["tag"] == "select":
                if ans and ans[1]:
                    idx = pick_option(f["options"], ans[1])
                    if idx is not None:
                        loc.select_option(index=idx)
                        rep.fields.append(FieldReport(label, "select", f["options"][idx], "filled"))
                        continue
                why = "no matching choice" if ans and ans[1] else ("blank in profile.yaml" if ans else "no saved answer")
                rep.fields.append(FieldReport(label, "select", "", "needs_you" if (f["required"] or ans) else "skipped", why, f["required"]))
                continue
            if ans and ans[1]:
                val = ans[1]
                if f["type"] == "number":
                    val = re.sub(r"[^\d.]", "", str(self.p.get("salary_number") if "salary" in ans[0] else val)) or ""
                if f["type"] == "date" and ans[0] == "earliest_start":
                    val = (date.today() + timedelta(days=21)).isoformat()
                loc.fill(val)
                rep.fields.append(FieldReport(label, f["tag"], val, "filled"))
            elif f["tag"] == "textarea" and self.drafter and len(label) > 12:
                draft = self.drafter(label)
                if draft:
                    loc.fill(draft)
                    rep.fields.append(FieldReport(label, "textarea", draft, "drafted"))
                else:
                    rep.fields.append(FieldReport(label, "textarea", "", "needs_you", "open question", f["required"]))
            else:
                rep.fields.append(FieldReport(label, f["tag"], "", "needs_you" if (f["required"] or ans) else "skipped",
                                              "blank in profile.yaml" if ans else "no saved answer", f["required"]))

        if rep.mode == "signup":
            host = urlparse(page.url).netloc
            pwd = strong_password()
            for f in pw:
                page.locator(f'[data-hs="{f["hs"]}"]').fill(pwd)
            where = save_password(host, self.p.get("email", ""), pwd)
            rep.blockers.append(f"New account on {host}: password generated and {where}. "
                                "Check your email for a verification link or code and finish that step yourself.")
        elif rep.mode == "login":
            rep.blockers.append("This is a sign-in page. Sign in yourself (HireSignal never types existing passwords).")
        return rep


# Only a CAPTCHA a person can see counts: invisible reCAPTCHA (used by Greenhouse and others) needs nothing from you.
CAPTCHA_JS = r"""
() => {
  const hint = /recaptcha|hcaptcha|turnstile|challenges\.cloudflare|arkoselabs|funcaptcha/i;
  const shown = el => { const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    return r.width >= 60 && r.height >= 40 && s.visibility !== 'hidden' && s.display !== 'none' && +s.opacity !== 0; };
  const frames = [...document.querySelectorAll('iframe')].filter(f => hint.test(f.src || '') && !/size=invisible/.test(f.src || '') && shown(f));
  const token = [...document.querySelectorAll('[name="g-recaptcha-response"], [name="h-captcha-response"], [name="cf-turnstile-response"]')]
    .some(t => (t.value || '').length > 20);
  const challenge = frames.some(f => /bframe|challenge|hcaptcha.*frame=challenge/.test(f.src || ''));
  if (challenge) return 'pending';
  if (frames.length && !token) return 'pending';
  return frames.length ? 'solved' : 'none';
}
"""


def captcha_state(page) -> str:
    """'pending' when a person needs to do a verification, 'solved' once it's done, 'none' otherwise."""
    try:
        return page.evaluate(CAPTCHA_JS)
    except Exception:
        return "none"


FINAL = re.compile(r"^(submit|apply|send|finish|complete)( my| your)?( application| now)?$|submit application|apply now|send application", re.I)
STEP = re.compile(r"^(next|continue|save (and|&) continue|review|proceed)", re.I)
SKIP_BTN = re.compile(r"linkedin|indeed|google|apple|facebook|sign in|log in|cancel|back|previous|withdraw|delete|remove|upload|add another|autofill", re.I)


def next_button(page):
    """The button that moves the application forward: (locator, 'final' | 'step') or (None, '')."""
    best = None
    for b in page.locator("button:visible, input[type=submit]:visible, a[role=button]:visible").all():
        try:
            t = " ".join((b.inner_text(timeout=500) or b.get_attribute("value") or "").split())
        except Exception:
            continue
        if not t or len(t) > 40 or SKIP_BTN.search(t) or not b.is_enabled():
            continue
        if FINAL.search(t):
            return b, "final"
        if STEP.search(t) and best is None:
            best = b
    return (best, "step") if best is not None else (None, "")


def log_application(log_path: str | Path, job: dict, docs: list[str], source: str = "") -> dict:
    """Append one application to the local log (JSON lines) in the tracker's format."""
    today = date.today().isoformat()
    loc = job.get("location", "")
    city = loc.split(",")[0].strip() if loc else ""
    rec = {"company": job.get("company", ""), "role": job.get("title", ""), "city": city,
           "province": job.get("province", ""), "workModel": {"onsite": "On-site", "hybrid": "Hybrid", "remote": "Remote"}.get(job.get("work_model", ""), "Unknown"),
           "status": "Applied", "appliedDate": today, "followUpDate": (date.today() + timedelta(days=7)).isoformat(),
           "source": source or job.get("source", ""), "postingUrl": job.get("url", ""), "companySite": job.get("company_site", ""),
           "contactName": "", "contactRole": "", "contactEmail": job.get("contact_email", ""), "documents": [Path(d).name for d in docs],
           "notes": f"Applied with HireSignal. Location tier {job.get('tier', '')}, match {job.get('match', '')}. Fake risk {job.get('fraud_level', 'n/a')}.",
           "flags": {}}
    with open(log_path, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    return rec
