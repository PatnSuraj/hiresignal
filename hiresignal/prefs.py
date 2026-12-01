"""The decision model: learns which jobs you would apply to, from your own choices.

Training data
  * positives  – jobs he applied to before (seed history), past tailored resumes he imports,
                 and every job he approves in the dashboard
  * negatives  – every job he skips in the dashboard (the skip reason is kept for the reasons panel)
  * unlabeled  – 3,000 ordinary postings from EMSCAD, weighted lightly as "probably not for me".
                 This is positive-unlabeled (PU) learning: with only a few dozen positives and no
                 negatives at the start, the background set gives the model something to contrast with.
                 As real skips accumulate, the background weight shrinks automatically.

Model: TF-IDF on job titles while data is thin (cold start), then title (3x) + description + a few structured features, logistic regression.
A linear model keeps every decision explainable: the dashboard shows the words and factors that
pushed a job up or down.

Final "AI pick" score (0-100) = 55% learned preference + 30% skill fit + 15% location priority,
minus penalties for fake-job risk and big experience gaps.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

LOC_POINTS = {1: 100, 2: 95, 3: 90, 4: 75, 5: 70, 6: 60, 7: 50, 0: 35, 9: 0}
SENIOR = re.compile(r"\b(senior|sr\.?|lead|principal|staff|architect|manager|director|head of)\b", re.I)
JUNIOR = re.compile(r"\b(junior|jr\.?|associate|entry|intern|co-?op|new grad|graduate)\b", re.I)


def doc_text(title: str, text: str, mode: str = "full") -> str:
    t = (title or "").lower()
    return f"{t} {t} {t}" if mode == "title" else f"{t} {t} {t} {(text or '')[:3000].lower()}"


def struct(title: str, text: str, years: int | None) -> list[float]:
    return [1.0 if SENIOR.search(title or "") else 0.0, 1.0 if JUNIOR.search(title or "") else 0.0,
            min(1.0, (years or 0) / 10), 1.0 if re.search(r"\b(ai|ml|machine learning|llm|data)\b", (title or "").lower()) else 0.0]


STRUCT_NAMES = ["title says senior/lead", "title says junior/associate", "years of experience asked", "AI/ML/data title"]


class PreferenceModel:
    def __init__(self):
        self.vec: TfidfVectorizer | None = None
        self.clf: LogisticRegression | None = None
        self.stats: dict = {}
        self.mode = "title"

    @property
    def ready(self) -> bool:
        return self.clf is not None

    def _X(self, titles, texts, years):
        T = self.vec.transform([doc_text(a, b, self.mode) for a, b in zip(titles, texts)])
        S = csr_matrix(np.array([struct(a, b, y) for a, b, y in zip(titles, texts, years)]))
        return hstack([T, S]).tocsr()

    def train(self, positives: list[dict], negatives: list[dict], background: list[dict]) -> dict:
        """Each item: {title, text, years}. Returns stats."""
        rows = [(p, 1, 1.0) for p in positives] + [(n, 0, 1.0) for n in negatives]
        # PU weighting: background counts less as real skips accumulate
        bw = max(0.05, 0.4 * (1 - min(1.0, len(negatives) / 60)))
        rows += [(b, 0, bw) for b in background]
        if len(positives) < 3 or not (negatives or background):
            self.stats = {"trained": False, "why": "Needs at least 3 jobs you chose and some to contrast them with."}
            return self.stats
        titles = [r[0].get("title", "") for r in rows]
        texts = [r[0].get("text", "") for r in rows]
        years = [r[0].get("years") for r in rows]
        y = np.array([r[1] for r in rows])
        # Cold start: your past applications are mostly just job titles, so learn from titles alone.
        # Once 10+ of your decisions carry a full description, switch to title + description.
        with_text = sum(1 for r in rows[: len(positives) + len(negatives)] if len(r[0].get("text", "")) > 300)
        self.mode = "full" if with_text >= 10 else "title"
        w = np.array([r[2] for r in rows])
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True, stop_words="english")
        self.vec.fit([doc_text(a, b, self.mode) for a, b in zip(titles, texts)])
        X = self._X(titles, texts, years)
        self.clf = LogisticRegression(C=2.0, class_weight="balanced", max_iter=3000)
        self.clf.fit(X, y, sample_weight=w)
        # Raw probabilities aren't comparable while positives are few, so the score is placed on a scale
        # between "a typical posting" (0) and "a typical job you chose" (1), using log-odds.
        lg = lambda q: np.log(np.clip(q, 1e-6, 1 - 1e-6) / (1 - np.clip(q, 1e-6, 1 - 1e-6)))
        bgp = self.clf.predict_proba(self._X([b.get("title", "") for b in background[:600]],
                                             [b.get("text", "") for b in background[:600]], [None] * min(600, len(background))))[:, 1] if background else np.array([0.1])
        psp = self.clf.predict_proba(self._X([p.get("title", "") for p in positives], [p.get("text", "") for p in positives],
                                             [p.get("years") for p in positives]))[:, 1]
        self.scale = (float(np.median(lg(bgp))), float(np.median(lg(psp))))
        st = {"mode": "job titles (cold start)" if self.mode == "title" else "titles + full descriptions", "trained": True, "positives": len(positives), "skips": len(negatives), "background": len(background),
              "background_weight": round(bw, 2)}
        # Honest check on YOUR labels only (approved vs skipped), once there are enough of both
        if len(negatives) >= 8 and len(positives) >= 8:
            lab = [(p, 1) for p in positives] + [(n, 0) for n in negatives]
            Xl = self._X([a.get("title", "") for a, _ in lab], [a.get("text", "") for a, _ in lab], [a.get("years") for a, _ in lab])
            yl = np.array([b for _, b in lab])
            k = min(5, int(min(yl.sum(), len(yl) - yl.sum())))
            pr = cross_val_predict(LogisticRegression(C=2.0, class_weight="balanced", max_iter=3000), Xl, yl,
                                   cv=StratifiedKFold(k, shuffle=True, random_state=0), method="predict_proba")[:, 1]
            st["agreement_auc"] = round(float(roc_auc_score(yl, pr)), 3)
        self.stats = st
        return st

    def score(self, title: str, text: str, years: int | None) -> tuple[float, list[str], list[str]]:
        """Probability (0-1) you'd want this job + top words/factors for and against."""
        if not self.ready:
            return 0.5, [], []
        X = self._X([title], [text], [years])
        p = float(self.clf.predict_proba(X)[0, 1])
        lo, hi = getattr(self, "scale", (None, None))
        if lo is not None and hi > lo:
            z = np.log(max(p, 1e-6) / max(1 - p, 1e-6))
            p = float(np.clip((z - lo) / (hi - lo), 0, 1))
        contrib = X.multiply(self.clf.coef_[0]).toarray()[0]
        names = list(self.vec.get_feature_names_out()) + STRUCT_NAMES
        order = np.argsort(contrib)
        def tidy(idx):
            out = []
            for i in idx:
                words = set(names[i].split())
                if not any(words <= set(o.split()) or set(o.split()) <= words for o in out):
                    out.append(names[i])
            return out
        pro = tidy([i for i in order[::-1][:12] if contrib[i] > 0.02])[:4]
        con = tidy([i for i in order[:10] if contrib[i] < -0.02])[:3]
        return p, pro, con

    def save(self, path: Path):
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "PreferenceModel":
        try:
            return joblib.load(path)
        except Exception:
            return PreferenceModel()


def background_sample(csv_path: Path, n: int = 3000, seed: int = 7) -> list[dict]:
    """Ordinary real postings to contrast with your choices. Ships as models/background_postings.json.gz."""
    packed = Path(__file__).resolve().parent.parent / "models" / "background_postings.json.gz"
    for cand in (csv_path.parent.parent.parent / "models" / "background_postings.json.gz", packed):
        if cand.exists():
            import gzip
            with gzip.open(cand, "rt") as f:
                return json.load(f)[:n]
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path, usecols=["title", "description", "requirements", "fraudulent"])
    df = df[df.fraudulent == 0].sample(n=min(n, len(df)), random_state=seed)
    return [{"title": t, "text": f"{d} {r}", "years": None} for t, d, r in
            zip(df.title.fillna(""), df.description.fillna(""), df.requirements.fillna(""))]


def ai_pick(pref: float, fit: float, tier: int, fraud_level: str, years_required: int | None, my_years: float = 4,
            pro: list[str] | None = None, con: list[str] | None = None, title: str = "",
            target_roles: list[str] | None = None) -> tuple[float, list[str]]:
    score = 55 * pref + 0.30 * fit + 0.15 * LOC_POINTS.get(tier, 40)
    reasons = []
    hit = next((r for r in (target_roles or []) if r and r.lower() in (title or "").lower()), None)
    if hit:
        score += 12
        reasons.append(f"A role you're aiming for ({hit})")
    names = {1: "Remote with a Halifax employer (your 1st choice)", 2: "Halifax hybrid (your 2nd choice)", 3: "Halifax on-site (your 3rd choice)",
             4: "Near Halifax (4th choice)", 5: "Remote in Nova Scotia (5th choice)", 6: "On-site in Nova Scotia (6th choice)",
             7: "Remote from another province (7th choice)", 0: "Location unknown", 9: "Outside your locations"}
    reasons.append(names.get(tier, ""))
    reasons.append(f"Skill match {fit:.0f}/100")
    if pro:
        reasons.append("Like jobs you chose before: " + ", ".join(pro[:4]))
    if con:
        reasons.append("Unlike your choices: " + ", ".join(con[:3]))
    if fraud_level == "High":
        score -= 60
        reasons.append("High fake-job risk")
    elif fraud_level == "Medium":
        score -= 15
        reasons.append("Some fake-job warning signs")
    if years_required and years_required > my_years + 2:
        score -= min(20, 4 * (years_required - my_years - 2))
        reasons.append(f"Asks for {years_required}+ years (you have about {my_years:g})")
    if tier == 9:
        score -= 60
    return round(max(0.0, min(100.0, score)), 1), [r for r in reasons if r]
