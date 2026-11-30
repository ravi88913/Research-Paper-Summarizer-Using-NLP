"""Page retrieval for chat: BM25 plus boosts for 'Table 2' / 'Figure 3' / section names."""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set(
    "the a an of and or to in on for with by is are was were be been this that these those as at from "
    "it its we our which can do does did why how what who when where paper authors author use used".split()
)


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower()) if w not in STOP and len(w) > 1]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = (sum(self.len) / len(docs)) if docs else 1
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query):
        out = []
        for tf, ln in zip(self.tf, self.len):
            s = 0.0
            for t in query:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * ln / self.avg))
            out.append(s)
        return out


def _roman(s):
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
    total, prev = 0, 0
    for ch in reversed(s.lower()):
        v = vals.get(ch, 0)
        total += -v if v < prev else v
        prev = max(prev, v)
    return total


def mentioned_labels(question: str):
    out = []
    for m in re.finditer(r"\b(table|fig(?:ure)?s?)\.?\s*(\d+|[ivxlc]+)\b", question.lower()):
        kind = "table" if m.group(1).startswith("t") else "figure"
        n = m.group(2)
        out.append((kind, int(n) if n.isdigit() else _roman(n)))
    return out


SECTION_WORDS = {
    "abstract": "abstract", "introduction": "introduction", "conclusion": "conclusion",
    "related work": "related", "limitation": "limitation", "future work": "future",
    "methodology": "method", "dataset": "dataset", "experiment": "experiment",
}


def rank_pages(doc: dict, question: str, k: int = 6) -> list[int]:
    """Return 1-based page numbers, best first."""
    pages = doc["pages"]
    texts = [p["text"] + " " + " ".join(p.get("tables", [])) for p in pages]
    scores = BM25([tokenize(t) for t in texts]).scores(tokenize(question))
    boost = max(scores + [1.0]) * 2
    for kind, num in mentioned_labels(question):
        for c in doc.get("captions", []):
            if c["kind"] == kind and c["num"] == num:
                scores[c["page"] - 1] += boost
    q = question.lower()
    for phrase, key in SECTION_WORDS.items():
        if phrase in q:
            for h in doc.get("headings", []):
                if key in h["text"].lower():
                    scores[h["page"] - 1] += boost / 2
    order = sorted(range(len(pages)), key=lambda i: -scores[i])
    top = [i + 1 for i in order[:k] if scores[i] > 0]
    return top or [1]
