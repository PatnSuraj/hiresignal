"""Learning from your past applications.

`import_resumes(zip_or_folder)` reads the tailored resumes you sent in the past (PDF or Word) and:
  * adds each one as a "jobs I chose to apply to" example for the decision model
  * learns which of your master-resume bullets you picked most often, so tailoring favours them

Everything stays on your Mac.
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from difflib import SequenceMatcher
from pathlib import Path

ROLE_WORDS = r"(developer|engineer|analyst|architect|designer|scientist|specialist|administrator|consultant|manager|lead|intern)"


def _pdf_text(data: bytes) -> str:
    import pdfplumber
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return "\n".join(p.extract_text() or "" for p in pdf.pages)


def _docx_text(data: bytes) -> str:
    from docx import Document
    return "\n".join(p.text for p in Document(io.BytesIO(data)).paragraphs)


def _files(src: Path):
    if src.is_dir():
        for p in src.rglob("*"):
            if p.suffix.lower() in (".pdf", ".docx") and not p.name.startswith("~$"):
                yield p.name, p.read_bytes()
    else:
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                base = Path(n).name
                if base.lower().endswith((".pdf", ".docx")) and not base.startswith(("~$", "._")) and "__MACOSX" not in n:
                    yield base, z.read(n)


def guess_job(filename: str, text: str) -> tuple[str, str]:
    """(title, company) from names like 'Alex_Rivera_Verisk_Resume.pdf' or 'Resume - Software Engineer - Verisk.pdf'."""
    stem = re.sub(r"\.(pdf|docx)$", "", filename, flags=re.I)
    stem = re.sub(r"(?i)(anantha|suraj|patnaikuni|resume|cv|cover[_ -]?letter|final|updated|new|v\d+|\d{4}[-_]\d{2}[-_]\d{2})", " ", stem)
    parts = [p.strip() for p in re.split(r"[_\-–|]+|\s{2,}", stem) if p.strip()]
    title = next((p for p in parts if re.search(ROLE_WORDS, p, re.I)), "")
    company = " ".join(p for p in parts if p != title).strip()
    if not title:   # fall back to the resume's headline line
        for line in text.splitlines()[:6]:
            if re.search(ROLE_WORDS, line, re.I) and len(line) < 90:
                title = line.split("|")[0].strip()
                break
    return title or "Software Developer", company


def import_resumes(src: str | Path, store, master: dict) -> dict:
    src = Path(src).expanduser()
    bullets = [b for r in master.get("experience", []) for b in r["bullets"]]
    counts = {b: 0 for b in bullets}
    added = skipped = n = 0
    for name, data in _files(src):
        if re.search(r"cover", name, re.I):
            continue
        try:
            text = _pdf_text(data) if name.lower().endswith(".pdf") else _docx_text(data)
        except Exception:
            skipped += 1
            continue
        if len(text) < 200:
            skipped += 1
            continue
        n += 1
        title, company = guess_job(name, text)
        if store.add_history(title, company, "", text[:6000], "applied", f"resume:{name}"):
            added += 1
        lines = [re.sub(r"^[•\-•\s]+", "", l).strip() for l in text.splitlines() if len(l.strip()) > 30]
        for b in bullets:
            if any(SequenceMatcher(None, b.lower()[:120], l.lower()[:120]).ratio() > 0.72 for l in lines):
                counts[b] += 1
    prior = {b: round(c / n, 3) for b, c in counts.items()} if n else {}
    store.set_kv("bullet_prior", prior)
    return {"resumes_read": n, "added": added, "skipped": skipped,
            "most_used_bullets": sorted(prior.items(), key=lambda kv: -kv[1])[:5]}


def load_seed(path: Path, store) -> int:
    if not path.exists():
        return 0
    added = 0
    for h in json.loads(path.read_text()):
        added += store.add_history(h["title"], h.get("company", ""), h.get("location", ""), h.get("text", h["title"]),
                                   h.get("outcome", "applied"), "seed")
    return added
