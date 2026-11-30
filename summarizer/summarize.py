"""Structured, adjustable summaries (Gemini) with an extractive demo fallback."""
from __future__ import annotations

import json
import os
import re

from . import fallback, llm

SECTIONS = [
    ("problem", "Research problem and objective"),
    ("methodology", "Proposed methodology"),
    ("experiments", "Dataset and experiments"),
    ("results", "Key results and contributions"),
    ("limitations", "Limitations and future work"),
]
SECTION_KEYS = [k for k, _ in SECTIONS]
SECTION_TITLES = dict(SECTIONS)

MODES = {
    "overview": (
        "Short overview for a busy reader. Lead with the single most important point. "
        "Plain wording, no equations, minimal jargon."
    ),
    "detailed": (
        "Thorough and faithful summary. Keep concrete specifics: dataset names and sizes, baselines, "
        "architectures, metrics and the actual numbers reported."
    ),
    "beginner": (
        "Explain to a smart newcomer with no background in the field. Avoid jargon, or define each term "
        "right where it first appears. Say why the work matters. Use an analogy only when it really helps."
    ),
    "technical": (
        "Write for domain experts. Keep the technical terminology and include model architecture details, "
        "objectives/loss functions, training setup and hyperparameters, metrics, baselines, ablations and "
        "any statistical testing the paper reports. Give key equations in plain text."
    ),
}
LENGTHS = {
    "short": ("about 40-70 words", 1600),
    "medium": ("about 110-170 words", 3000),
    "long": ("about 250-400 words", 5500),
}

_cache: dict[tuple, dict] = {}


def build_context(doc: dict, max_chars: int | None = None) -> str:
    """Paper text with explicit page markers, reference list removed."""
    max_chars = max_chars or int(os.getenv("SUMMARY_CONTEXT_CHARS", "350000"))
    parts, used = [], 0
    for p in doc["pages"]:
        text = p.get("body_text") or ""
        if p.get("tables"):
            text += "\n\n[Tables detected on this page]\n" + "\n\n".join(p["tables"])
        block = f"=== PAGE {p['page']} ===\n{text}\n"
        if used + len(block) > max_chars:
            parts.append(f"[Pages {p['page']}-{doc['n_pages']} omitted: paper too long]")
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts)


def _parse_json(text: str) -> dict:
    t = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    a, b = t.find("{"), t.rfind("}")
    if a < 0 or b <= a:
        raise ValueError("no JSON object found")
    return json.loads(t[a: b + 1], strict=False)


def _system_prompt() -> str:
    return (
        "You are an expert research assistant who writes accurate, well-organized summaries of scientific "
        "papers. Rules: use ONLY information in the paper text provided; never invent numbers, datasets or "
        "claims; if the paper says nothing about a section, write exactly 'Not discussed in the paper.'; "
        "cite the supporting page after each substantive claim in the form [p. N] (use the PAGE markers); "
        "write in Markdown (short paragraphs or '- ' bullets, **bold** for key terms). Output valid JSON only."
    )


def _user_prompt(doc, mode, length, sections, context):
    words, _ = LENGTHS[length]
    keys = ",\n    ".join(f'"{k}": "<{SECTION_TITLES[k]}, {words}>"' for k in sections)
    glossary = ',\n  "key_terms": [{"term": "...", "meaning": "plain-language definition"}]' if mode == "beginner" else ""
    return (
        f"Paper title (may be imperfect): {doc.get('title') or 'unknown'}\n"
        f"Authors (may be imperfect): {', '.join(doc.get('authors', [])) or 'unknown'}\n\n"
        f"<paper>\n{context}\n</paper>\n\n"
        f"Summary style: {mode.upper()}. {MODES[mode]}\n"
        f"Length per section: {words}.\n\n"
        "Return ONLY JSON of exactly this shape:\n"
        "{\n"
        '  "title": "<paper title>",\n'
        f'  "tldr": "<one or two sentences, style {mode}>",\n'
        f'  "sections": {{\n    {keys}\n  }}{glossary}\n'
        "}"
    )


def summarize(doc: dict, mode="detailed", length="medium", sections=None) -> dict:
    mode = mode if mode in MODES else "detailed"
    length = length if length in LENGTHS else "medium"
    sections = [s for s in (sections or SECTION_KEYS) if s in SECTION_KEYS] or SECTION_KEYS
    key = (doc["doc_id"], mode, length, tuple(sections), llm.available())
    if key in _cache:
        return _cache[key]

    if not llm.available():
        result = fallback.summarize(doc, mode, length, sections)
    else:
        context = build_context(doc)
        _, max_tokens = LENGTHS[length]
        prompt = _user_prompt(doc, mode, length, sections, context)
        messages = [{"role": "user", "content": prompt}]
        raw = llm.complete(_system_prompt(), messages, max_tokens=max_tokens, json_mode=True)
        try:
            data = _parse_json(raw)
        except ValueError:
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": "That was not valid JSON. Reply again with ONLY the JSON object."}]
            raw2 = llm.complete(_system_prompt(), messages, max_tokens=max_tokens, json_mode=True)
            try:
                data = _parse_json(raw2)
            except ValueError:
                data = {"title": doc.get("title", ""), "tldr": "", "sections": {"raw": raw2}}
        secs = data.get("sections", {}) or {}
        out = [{"key": k, "title": SECTION_TITLES[k], "content": str(secs.get(k, "")).strip() or "Not discussed in the paper."}
               for k in sections]
        if "raw" in secs:
            out = [{"key": "raw", "title": "Summary", "content": str(secs["raw"])}]
        result = {
            "title": data.get("title") or doc.get("title", ""),
            "tldr": data.get("tldr", ""),
            "sections": out,
            "key_terms": data.get("key_terms", []) if mode == "beginner" else [],
            "demo": False,
            "model": llm.last_model(),
        }
    result.update(mode=mode, length=length)
    _cache[key] = result
    return result


def refine_metadata(doc: dict) -> None:
    """Optional: let a small model clean up title/authors/abstract from page 1."""
    if not llm.available():
        return
    first = (doc["pages"][0].get("body_text") or "")[:6000]
    if len(first) < 100:
        return
    prompt = (
        "From the first page of a research paper, extract the metadata. Reply with ONLY JSON: "
        '{"title": "...", "authors": ["Full Name", ...], "abstract": "..."}. '
        "Use empty strings/lists for anything not present. Do not add anything not in the text.\n\n" + first
    )
    try:
        data = _parse_json(llm.complete("You extract bibliographic metadata.", [{"role": "user", "content": prompt}],
                                        max_tokens=1200, fast=True, json_mode=True))
    except Exception:
        return
    if isinstance(data.get("title"), str) and len(data["title"]) > 3:
        doc["title"] = data["title"].strip()
    if isinstance(data.get("authors"), list) and data["authors"]:
        doc["authors"] = [str(a).strip() for a in data["authors"] if str(a).strip()][:30]
    if isinstance(data.get("abstract"), str) and len(data["abstract"]) > 60:
        doc["abstract"] = data["abstract"].strip()
    doc["metadata_source"] = "llm"
