"""Keeps HireSignal inside each job-search API's free limits, and turns raw errors into plain English.

Why this exists: searching 10 roles x 3 places every 5 hours is about 150 calls a day per API.
- Jooble's free key allows 100 requests a day (resets at midnight UTC = 8 pm in Halifax). Going over returns
  429, and a Canadian key used on jooble.org instead of ca.jooble.org returns 403 Forbidden.
- Adzuna sets per-minute, per-day and per-week limits on each key (shown in your Adzuna account). Going over,
  or a wrong App ID/Key, is refused.
So each API gets a budget, calls are spaced out, and a refused key is paused instead of retried all day.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

LIMITS = {
    # calls per minute, per day, per week; per_run = most calls one search may use
    "adzuna": {"per_min": 18, "per_day": 200, "per_week": 900, "per_run": 24, "gap": 3.4},
    "jooble": {"per_min": 30, "per_day": 90, "per_week": 600, "per_run": 15, "gap": 1.2, "utc_day": True},
}


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Budget:
    """Counts calls per API in the local database, so the background search and the dashboard share one budget."""

    def __init__(self, store, source: str, now=_now):
        self.store, self.source, self.now = store, source, now
        self.lim = LIMITS[source]
        self.used_this_run = 0

    def _state(self) -> dict:
        return self.store.get_kv(f"api:{self.source}", {}) or {}

    def _save(self, st: dict):
        self.store.set_kv(f"api:{self.source}", st)

    def _calls(self, st: dict) -> list[datetime]:
        week_ago = self.now() - timedelta(days=7)
        out = []
        for c in st.get("calls", []):
            try:
                t = datetime.fromisoformat(c)
            except ValueError:
                continue
            if t > week_ago:
                out.append(t)
        return out

    def _day_start(self) -> datetime:
        n = self.now()
        return n.replace(hour=0, minute=0, second=0, microsecond=0)        # UTC midnight

    def counts(self) -> dict:
        st = self._state()
        calls = self._calls(st)
        n = self.now()
        return {"minute": sum(1 for t in calls if t > n - timedelta(minutes=1)),
                "day": sum(1 for t in calls if t >= self._day_start()) if self.lim.get("utc_day")
                else sum(1 for t in calls if t > n - timedelta(days=1)),
                "week": len(calls)}

    def paused(self) -> str:
        """Why this API is paused right now, or '' if it isn't."""
        st = self._state()
        until = st.get("paused_until")
        if until and datetime.fromisoformat(until) > self.now():
            return st.get("pause_reason", "paused")
        return ""

    def allow(self) -> tuple[bool, str]:
        why = self.paused()
        if why:
            return False, why
        if self.used_this_run >= self.lim["per_run"]:
            return False, "per-search share used"
        c = self.counts()
        if c["day"] >= self.lim["per_day"]:
            return False, f"daily budget used ({self.lim['per_day']} calls)"
        if c["week"] >= self.lim["per_week"]:
            return False, f"weekly budget used ({self.lim['per_week']} calls)"
        return True, ""

    def must_wait(self) -> bool:
        return self.counts()["minute"] >= self.lim["per_min"]

    def record(self):
        st = self._state()
        calls = [t.isoformat() for t in self._calls(st)] + [self.now().isoformat()]
        st["calls"] = calls
        self._save(st)
        self.used_this_run += 1

    def pause(self, reason: str, hours: float | None = None):
        st = self._state()
        if hours is None:            # until the API's own counter resets
            if self.lim.get("utc_day"):
                until = self._day_start() + timedelta(days=1, minutes=5)
            else:
                until = self.now() + timedelta(hours=24)
        else:
            until = self.now() + timedelta(hours=hours)
        st.update(paused_until=until.isoformat(), pause_reason=reason)
        self._save(st)

    def resume(self):
        st = self._state()
        st.pop("paused_until", None)
        st.pop("pause_reason", None)
        self._save(st)

    def summary(self) -> dict:
        c = self.counts()
        st = self._state()
        until = st.get("paused_until") if self.paused() else ""
        return {"source": self.source, **c, "per_day": self.lim["per_day"], "per_week": self.lim["per_week"],
                "paused_until": until, "pause_reason": self.paused()}


def http_code(e: Exception) -> int | None:
    code = getattr(e, "code", None)
    if isinstance(code, int):
        return code
    m = re.search(r"\b(40[0-9]|42[0-9]|5\d\d)\b", str(e))
    return int(m.group(1)) if m else None


def local_time(iso: str) -> str:
    """UTC ISO time -> '8:05 pm' in the Mac's own time zone."""
    try:
        t = datetime.fromisoformat(iso).astimezone()
        return t.strftime("%-I:%M %p on %b %-d").replace("AM", "am").replace("PM", "pm")
    except Exception:
        return iso


def explain(err: str) -> str:
    """Raw error line from a search -> what it means and what to do."""
    e = err or ""
    low = e.lower()
    code = None
    m = re.search(r"\b(401|403|404|429|5\d\d)\b", e)
    if m:
        code = int(m.group(1))
    if low.startswith("jooble"):
        if code == 403:
            return ("Jooble said Forbidden (403): the key doesn't match the Jooble site it was sent to. Jooble keys work "
                    "only on the country site they were made for (ca.jooble.org for Canada). HireSignal now remembers the "
                    "site your key works on and stops sending it anywhere else. If this keeps showing, the key itself is "
                    "wrong: copy it again from the Jooble email and paste it in Settings.")
        if code == 429:
            return ("Jooble's free limit is 100 searches a day, and it was used up. HireSignal now keeps to 90 a day and "
                    "pauses Jooble until the limit resets (8 pm Halifax time).")
        if "paused" in low or "budget" in low:
            return "Jooble is paused to stay inside its free daily limit. It starts again by itself."
    if low.startswith("adzuna"):
        if code in (401, 403):
            return ("Adzuna refused the request (" + str(code) + "). Either the App ID or App Key is wrong, or this key "
                    "went over Adzuna's usage limit. HireSignal now spaces out its calls, stays under a daily and weekly "
                    "budget, and pauses Adzuna for 24 hours after a refusal. If it continues, check both values at "
                    "developer.adzuna.com (Dashboard) and paste them again in Settings.")
        if code == 429:
            return "Adzuna asked HireSignal to slow down. Calls are now spaced out and Adzuna is paused for 24 hours."
        if "paused" in low or "budget" in low:
            return "Adzuna is paused to stay inside its usage limit. It starts again by itself."
    if low.startswith("email"):
        if "authenticationfailed" in low or "invalid credentials" in low or "login" in low:
            return ("Gmail refused the sign-in. Use a Gmail app password (Google Account > Security > App passwords), "
                    "not your normal password, and paste it in Settings.")
        return "Couldn't read your job-alert emails: " + e[e.find(":") + 1:].strip()[:140]
    if re.match(r"(greenhouse|lever|ashby)/", low):
        if code == 404:
            return f"The company board '{e.split(':')[0]}' doesn't exist anymore. Remove it in Settings."
    if "urlerror" in low or "name or service not known" in low or "nodename nor servname" in low or "timed out" in low:
        return "No internet connection (or the site didn't answer). The next search will try again."
    if "anthropic" in low or "permission_error" in low or "credit balance" in low:
        return explain_llm(e)
    return e


def explain_llm(e: str) -> str:
    low = e.lower()
    if "credit balance" in low:
        return "Your Anthropic account is out of credit. Add credit at console.anthropic.com (Billing)."
    if "401" in low or "authentication" in low or "invalid x-api-key" in low:
        return "The Anthropic API key is wrong or was deleted. Make a new one at console.anthropic.com and paste it in Settings."
    if "403" in low or "permission" in low or "forbidden" in low:
        return ("Anthropic said Forbidden (403): this key isn't allowed to use that model or feature. In Settings > AI "
                "rewording, set the model to one your account has, or ask the account's admin to allow it.")
    if "404" in low or "not_found" in low or "model" in low and "not found" in low:
        return "The AI model name isn't available on your account. Change it in Settings > AI rewording."
    if "429" in low or "rate" in low:
        return "Anthropic's rate limit was reached. Wait a minute and try again."
    if "overloaded" in low or "529" in low:
        return "Anthropic's servers are busy. Try again in a minute."
    return e[:200]
