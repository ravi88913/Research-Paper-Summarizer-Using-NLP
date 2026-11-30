"""Chat with the paper: grounded answers with page citations."""
from __future__ import annotations

import os
import re

from . import fallback, llm, retrieval

LEVELS = {
    "overview": "Keep answers brief and high level.",
    "detailed": "Give complete answers with the specifics the paper reports.",
    "beginner": "Explain in plain language for a newcomer; define jargon you use.",
    "technical": "Answer for domain experts; keep technical detail and terminology.",
}

CHAT_SYSTEM = (
    "You answer questions about ONE research paper using only the excerpts supplied. "
    "Rules: (1) ground every claim in the excerpts and cite the page right after it as [p. N]; "
    "(2) if the excerpts do not contain the answer, say so plainly instead of guessing - you may add general "
    "background but label it clearly as 'not from the paper'; (3) for questions about a table or figure, use "
    "its caption, the surrounding text and any table data shown (you cannot see figure images, only text; say "
    "so if that limits the answer); (4) when asked 'why did the authors...', report the reasons the paper "
    "gives and say if it gives none; (5) stay under about 200 words unless asked for more. {level}"
)


def _paper_block(doc, pages):
    parts = []
    for n in pages:
        p = doc["pages"][n - 1]
        t = p["text"]
        if p.get("tables"):
            t += "\n\n[Tables detected on this page]\n" + "\n\n".join(p["tables"])
        parts.append(f"=== PAGE {n} ===\n{t}")
    cap = "\n".join(f"- {c['kind'].title()} {c['num']} (page {c['page']}): {c['text']}" for c in doc.get("captions", []))
    head = f"Title: {doc.get('title') or 'unknown'}\n"
    if cap:
        head += "Figure/table index:\n" + cap + "\n"
    return head + "\n<paper_excerpts>\n" + "\n\n".join(parts) + "\n</paper_excerpts>"


def _clean_history(history):
    out = []
    for m in (history or [])[-8:]:
        role, content = m.get("role"), str(m.get("content", ""))[:4000]
        if role in ("user", "assistant") and content:
            out.append({"role": role, "content": content})
    while out and out[0]["role"] != "user":
        out.pop(0)
    merged = []  # enforce strict alternation
    for m in out:
        if merged and merged[-1]["role"] == m["role"]:
            merged[-1]["content"] += "\n" + m["content"]
        else:
            merged.append(dict(m))
    if merged and merged[-1]["role"] == "user":
        merged.pop()
    return merged


def cited_pages(answer: str, n_pages: int) -> list[int]:
    pages = set()
    for m in re.finditer(r"\[(?:pp?\.?)\s*([\d,\s\u2013\-and]+)\]", answer, re.I):
        for part in re.split(r",|and", m.group(1)):
            part = part.strip()
            r = re.fullmatch(r"(\d+)\s*[\u2013\-]\s*(\d+)", part)
            if r:
                a, b = int(r.group(1)), int(r.group(2))
                pages.update(range(a, min(b, a + 15) + 1))
            elif part.isdigit():
                pages.add(int(part))
    return sorted(p for p in pages if 1 <= p <= n_pages)


def answer(doc: dict, question: str, history=None, mode="detailed") -> dict:
    n = doc["n_pages"]
    if not llm.available():
        text, pages = fallback.answer(doc, question)
        return {"answer": text, "sources": cited_pages(text, n), "context_pages": pages, "demo": True}

    total = sum(len(p["text"]) for p in doc["pages"])
    full_limit = int(os.getenv("FULL_CONTEXT_CHARS", "200000"))
    if total <= full_limit:  # short paper: give the model the whole thing
        pages = list(range(1, n + 1))
    else:  # long paper: retrieve the most relevant pages (+ page 1 for context)
        pages = sorted(set(retrieval.rank_pages(doc, question, k=7)) | {1})
    system = CHAT_SYSTEM.format(level=LEVELS.get(mode, "")) + "\n\n" + _paper_block(doc, pages)

    messages = _clean_history(history) + [{"role": "user", "content": question}]
    text = llm.complete(system, messages, max_tokens=1200).strip()
    return {"answer": text, "sources": cited_pages(text, n), "context_pages": pages, "demo": False}
