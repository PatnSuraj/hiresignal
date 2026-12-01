"""Fake job posting detection.

Two layers work together:

1. A trained classifier (TF-IDF text features + posting-structure features,
   logistic regression) learned from the EMSCAD dataset of 17,880 real and
   fake postings.
2. Rule-based red flags that catch scam patterns a text model trained on
   2012-2014 data may not know (crypto pay, Telegram interviews, free-mail
   recruiters, requests for SIN or banking details).

Only features that can be seen on a live posting are used. The dataset's
`has_company_logo` and `has_questions` columns are left out on purpose:
HireSignal can't observe them on job boards, and a model that leans on
them would look better in testing than it really is.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             f1_score, precision_recall_curve, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
STRUCT_FEATURES = ["has_company_profile", "has_salary", "remote", "has_requirements",
                   "has_benefits", "log_desc_len", "free_mail_or_phone", "money_words"]

FREE_MAIL = re.compile(r"@(?:gmail|yahoo|hotmail|outlook|live|aol|proton(?:mail)?|icloud|gmx|mail)\.(?:com|ca|me|net)\b", re.I)
MONEY = re.compile(r"(?:\$\s?\d{3,}\s*(?:per|a|/)\s*(?:week|day))|(?:earn (?:up to )?\$)|(?:weekly pay)|(?:work from home)", re.I)


def clean_text(s) -> str:
    """Lowercase, strip URLs/emails/phones placeholders and HTML-ish noise."""
    if not isinstance(s, str):
        return ""
    s = re.sub(r"#(URL|EMAIL|PHONE)_[0-9a-f]+#", r" \1 ", s)   # EMSCAD anonymisation tokens
    s = re.sub(r"https?://\S+", " URL ", s)
    s = re.sub(r"\S+@\S+", " EMAIL ", s)
    s = re.sub(r"&\w+;", " ", s)
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)   # EMSCAD glues sentences: "teamWe are"
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def build_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw postings (EMSCAD columns or HireSignal Job dicts) into model inputs."""
    out = pd.DataFrame(index=df.index)
    for c in TEXT_FIELDS:
        out[c] = df[c].map(clean_text) if c in df else ""
    out["text"] = (out["title"] + " " + out["company_profile"] + " " + out["description"]
                   + " " + out["requirements"] + " " + out["benefits"])
    raw_all = df.reindex(columns=TEXT_FIELDS).fillna("").astype(str).agg(" ".join, axis=1)
    out["has_company_profile"] = (out["company_profile"].str.len() > 20).astype(float)
    out["has_salary"] = df.get("salary_range", pd.Series("", index=df.index)).fillna("").astype(str).str.len().gt(0).astype(float)
    out["remote"] = pd.to_numeric(df.get("telecommuting", pd.Series(0, index=df.index)), errors="coerce").fillna(0).astype(float)
    out["has_requirements"] = (out["requirements"].str.len() > 20).astype(float)
    out["has_benefits"] = (out["benefits"].str.len() > 20).astype(float)
    out["log_desc_len"] = np.log1p(out["description"].str.len()) / 10.0
    out["free_mail_or_phone"] = raw_all.str.contains(FREE_MAIL).astype(float)
    out["money_words"] = raw_all.str.contains(MONEY).astype(float)
    return out


@dataclass
class FraudModel:
    word: TfidfVectorizer
    char: TfidfVectorizer
    clf: LogisticRegression
    threshold: float
    metrics: dict = field(default_factory=dict)

    def _X(self, frame: pd.DataFrame):
        return hstack([self.word.transform(frame["text"]), self.char.transform(frame["text"]),
                       csr_matrix(frame[STRUCT_FEATURES].values)]).tocsr()

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.clf.predict_proba(self._X(build_frame(df)))[:, 1]

    def top_terms(self, n: int = 20) -> dict:
        names = (list(self.word.get_feature_names_out()) + [f"char:{c}" for c in self.char.get_feature_names_out()]
                 + STRUCT_FEATURES)
        coefs = self.clf.coef_[0]
        order = np.argsort(coefs)
        return {"fake": [(names[i], round(float(coefs[i]), 3)) for i in order[::-1][:n]],
                "real": [(names[i], round(float(coefs[i]), 3)) for i in order[:n]]}

    def save(self, path: str | Path):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "FraudModel":
        return joblib.load(path)


def train(csv_path: str | Path, out_dir: str | Path, seed: int = 42) -> FraudModel:
    """Train on EMSCAD, pick the decision threshold on validation data, report on a held-out test set."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(csv_path)
    raw = raw.drop_duplicates(subset=["title", "description", "requirements"])  # copy-pasted postings leak across splits
    y = raw["fraudulent"].values
    frame = build_frame(raw)

    # Split by company so the test set holds companies the model never saw.
    # A random split lets the model memorise company names (e.g. one scam
    # outfit posting 50 near-identical ads) and overstates accuracy.
    prof = raw["company_profile"].fillna("").astype(str)
    groups = np.array([int(hashlib.md5(t.encode()).hexdigest()[:12], 16) if len(t) > 20 else 10**15 + i
                       for i, t in enumerate(prof)])
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_val_idx, test_idx = next(outer.split(frame, y, groups))
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    tr_i, val_i = next(inner.split(frame.iloc[tr_val_idx], y[tr_val_idx], groups[tr_val_idx]))
    tr, val, test = frame.iloc[tr_val_idx[tr_i]], frame.iloc[tr_val_idx[val_i]], frame.iloc[test_idx]
    y_tr, y_val, y_test = y[tr_val_idx[tr_i]], y[tr_val_idx[val_i]], y[test_idx]

    word = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=60000, sublinear_tf=True, stop_words="english")
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=5, max_features=60000, sublinear_tf=True)
    word.fit(tr["text"])
    char.fit(tr["text"])
    model = FraudModel(word, char, LogisticRegression(C=4.0, class_weight="balanced", max_iter=3000), 0.5)
    model.clf.fit(model._X(tr), y_tr)

    # Threshold: highest F2 on validation. F2 weighs recall twice as much as
    # precision: for a job seeker, missing a scam costs more than a false alarm.
    pv = model.clf.predict_proba(model._X(val))[:, 1]
    prec, rec, thr = precision_recall_curve(y_val, pv)
    f1s = 5 * prec[:-1] * rec[:-1] / np.clip(4 * prec[:-1] + rec[:-1], 1e-9, None)
    model.threshold = float(thr[int(np.argmax(f1s))])

    pt = model.clf.predict_proba(model._X(test))[:, 1]
    pred = (pt >= model.threshold).astype(int)
    rep = classification_report(y_test, pred, target_names=["real", "fake"], output_dict=True)
    model.metrics = {
        "split": "grouped by company (unseen companies in test)", "rows_after_dedupe": int(len(raw)), "fake_share": round(float(y.mean()), 4),
        "test_rows": int(len(y_test)), "threshold": round(model.threshold, 3),
        "roc_auc": round(float(roc_auc_score(y_test, pt)), 4),
        "pr_auc": round(float(average_precision_score(y_test, pt)), 4),
        "fake_precision": round(rep["fake"]["precision"], 4), "fake_recall": round(rep["fake"]["recall"], 4),
        "fake_f1": round(float(f1_score(y_test, pred)), 4),
        "baseline_pr_auc_random": round(float(y_test.mean()), 4),
    }
    model.save(out_dir / "fraud_model.joblib")
    (out_dir / "fraud_metrics.json").write_text(json.dumps({**model.metrics, "top_terms": model.top_terms(15)}, indent=2))
    return model


# ---------------- rule layer ----------------
RULES = [
    (re.compile(r"(training fee|registration fee|pay (a|the|an) (fee|deposit)|purchase (your|the) (own )?equipment|buy (your|the) equipment|"
                r"send (us )?money|deposit (the|a) (check|cheque)|gift card|western union|wire transfer)", re.I), 35,
     "Asks you to pay, buy equipment or move money. Real employers never do this."),
    (re.compile(r"\b(bitcoin|crypto(currency)?|usdt)\b", re.I), 25, "Mentions cryptocurrency payments."),
    (re.compile(r"(telegram|whatsapp|signal app|text(ing)? interview|interview (via|over|on) (chat|text|google chat|hangouts))", re.I), 25,
     "Moves the interview to a chat app or text messages."),
    (re.compile(r"(social insurance|\bSIN\b|bank account (number|details)|banking (details|information)|void cheque|"
                r"copy of your (passport|id|driver)|date of birth)", re.I), 25, "Asks for SIN, banking or ID details before an offer."),
    (re.compile(r"(reshipp|package (handling|forwarding)|parcel forwarding|mystery shopper|payment processing agent)", re.I), 30,
     "Describes reshipping, mystery shopping or payment processing, which are common scam jobs."),
    (re.compile(r"(no interview|hired immediately|immediate hire|start today|urgent(ly)? hiring|limited spots)", re.I), 10,
     "Pushes urgency or skips the interview."),
]


@dataclass
class FraudResult:
    probability: float          # model probability, 0-1
    rule_points: int
    score: int                  # combined 0-100
    level: str                  # Low / Medium / High
    reasons: list[str]


def assess(job: dict, model: FraudModel | None = None, recruiter_email: str = "", company_site: str = "") -> FraudResult:
    """Combine the trained model with rule flags. `job` uses HireSignal Job fields or EMSCAD column names."""
    text = " ".join(str(job.get(k, "") or "") for k in ("title", "company_profile", "description", "requirements", "benefits"))
    reasons, points = [], 0
    for rx, w, msg in RULES:
        if rx.search(text):
            points += w
            reasons.append(msg)
    em = (recruiter_email or "").strip().lower()
    if em and FREE_MAIL.search(em):
        points += 15
        reasons.append("The recruiter uses a free email address instead of a company domain.")
    site = (company_site or job.get("company_site") or "").strip().lower()
    if em and site and "@" in em and not FREE_MAIL.search(em):
        root = lambda d: ".".join(d.split(".")[-2:])
        ed = em.split("@")[1]
        sd = re.sub(r"^https?://(www\.)?", "", site).split("/")[0]
        if root(ed) != root(sd):
            points += 15
            reasons.append(f"The email domain ({ed}) doesn't match the company website ({sd}).")

    p = 0.0
    if model is not None:
        row = {k: job.get(k, "") for k in TEXT_FIELDS}
        row["salary_range"] = job.get("salary", "") or job.get("salary_range", "")
        row["telecommuting"] = 1 if str(job.get("work_model", "")).lower() == "remote" else job.get("telecommuting", 0)
        p = float(model.predict_proba(pd.DataFrame([row]))[0])
        if p >= model.threshold:
            reasons.insert(0, f"The trained model rates this posting as likely fake ({p:.0%}).")
    score = min(100, round(p * 60) + points)
    level = "High" if score >= 45 or (model and p >= model.threshold and points >= 10) else "Medium" if score >= 20 else "Low"
    if not reasons:
        reasons = ["No common scam signals found."]
    return FraudResult(round(p, 3), points, score, level, reasons)
