"""Demo mode (no API key): extractive summaries and chat answers.

Picks the most informative sentences from the relevant sections and tags each
with its page.  Useful to try the app offline, but far weaker than the LLM.
"""
from __future__ import annotations

import re

from . import retrieval

SECTION_HEADINGS = {
    "problem": r"abstract|introduction|background|motivation",
    "methodology": r"method|approach|model|framework|architecture|proposed|design",
    "experiments": r"experiment|dataset|setup|evaluation|implementation|data",
    "results": r"result|discussion|analysis|conclusion|contribution",
    "limitations": r"limitation|future|conclusion|discussion",
}
SECTION_CUES = {
    "problem": r"we propose|aim|objective|problem|challenge|address|goal|this paper|motivat|gap",
    "methodology": r"we (use|propose|introduce|apply|build)|architecture|layer|algorithm|train|framework|approach|pipeline",
    "experiments": r"dataset|experiment|benchmark|split|samples|evaluat|baseline|metric|setup|compare",
    "results": r"outperform|achiev|improv|accuracy|result|show|demonstrat|contribut|\d+(\.\d+)?\s?%",
    "limitations": r"limitation|future|however|fail|cannot|constraint|plan to|remain|weakness",
}
N_SENT = {"short": 2, "medium": 4, "long": 7}
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\[(])")


def _sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(re.sub(r"\s+", " ", text)) if 40 <= len(s.strip()) <= 400]


def _pick(candidates, cue, n):
    """candidates: [(page, sentence)] -> best n by cue hits, kept in reading order."""
    cue_re = re.compile(cue, re.I)
    scored = sorted(enumerate(candidates), key=lambda x: -len(cue_re.findall(x[1][1])))
    chosen = sorted(i for i, _ in scored[:n])
    return [candidates[i] for i in chosen]


def summarize(doc, mode, length, sections):
    from .summarize import SECTION_TITLES  # local import avoids a cycle

    n = N_SENT[length]
    out = []
    for key in sections:
        head_re = re.compile(SECTION_HEADINGS[key], re.I)
        cands = []
        for s in doc.get("sections", []):
            if head_re.search(s["heading"] or ("abstract" if key == "problem" else "")):
                cands += [(s["page"], x) for x in _sentences(s["text"])]
        if key == "problem" and doc.get("abstract"):
            cands = [(1, x) for x in _sentences(doc["abstract"])] + cands
        if not cands:
            out.append({"key": key, "title": SECTION_TITLES[key], "content": "Not found in the extracted text."})
            continue
        picked = _pick(cands, SECTION_CUES[key], n)
        out.append({"key": key, "title": SECTION_TITLES[key],
                    "content": "\n".join(f"- {s} [p. {p}]" for p, s in picked)})
    tldr = " ".join(_sentences(doc.get("abstract", ""))[:2])
    return {
        "title": doc.get("title", ""),
        "tldr": tldr,
        "sections": out,
        "key_terms": [],
        "demo": True,
        "model": "extractive demo (set GEMINI_API_KEY for AI summaries)",
    }


def answer(doc, question):
    pages = retrieval.rank_pages(doc, question, k=3)
    q = set(retrieval.tokenize(question))
    best = []
    for pg in pages:
        for s in _sentences(doc["pages"][pg - 1]["text"]):
            score = len(q & set(retrieval.tokenize(s)))
            if score:
                best.append((score, pg, s))
    best.sort(key=lambda x: -x[0])
    if not best:
        return ("Demo mode: I could not find a matching passage. Add an GEMINI_API_KEY to get real answers.", pages)
    lines = [f"- {s} [p. {pg}]" for _, pg, s in best[:3]]
    return ("**Demo mode (extractive) - most relevant passages:**\n" + "\n".join(lines), pages)
