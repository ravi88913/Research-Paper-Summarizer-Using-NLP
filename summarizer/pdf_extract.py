"""PDF -> structured document.

Extracts text per page (two-column aware), title, authors, abstract, headings,
figure/table captions and ruled tables.  Pages with no usable text layer
(scans) are OCR'd automatically with Tesseract.
"""
from __future__ import annotations

import os
import re
import unicodedata
from collections import Counter
from statistics import median

import pdfplumber

try:
    import pytesseract

    if os.getenv("TESSERACT_CMD"):
        pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]
except ImportError:  # pragma: no cover
    pytesseract = None


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def ocr_available() -> bool:
    if pytesseract is None:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).replace("\u00ad", "")
    return re.sub(r"[ \t]+", " ", s).strip()


def _is_bold(fontname: str) -> bool:
    fn = (fontname or "").lower()
    return any(k in fn for k in ("bold", "black", "heavy", "semibold", "cmbx", "cmssbx", "-bd"))


def _mk_line(words, page_no):
    text = _norm(" ".join(w["text"] for w in words))
    total = sum(len(w["text"]) for w in words) or 1
    size = sum(w.get("size", 10.0) * len(w["text"]) for w in words) / total
    bold = sum(len(w["text"]) for w in words if _is_bold(w.get("fontname", ""))) / total > 0.5
    return {
        "text": text,
        "size": round(size, 2),
        "bold": bold,
        "top": min(w["top"] for w in words),
        "bottom": max(w["bottom"] for w in words),
        "x0": min(w["x0"] for w in words),
        "x1": max(w["x1"] for w in words),
        "page": page_no,
    }


# --------------------------------------------------------------------------- #
# native text layer (with two-column reading order)
# --------------------------------------------------------------------------- #
def _group_lines(words, tol=3.0):
    words = sorted(words, key=lambda w: (w["top"], w["x0"]))
    lines, cur, cur_top = [], [], None
    for w in words:
        if cur and abs(w["top"] - cur_top) > tol:
            lines.append(cur)
            cur = []
        if not cur:
            cur_top = w["top"]
        cur.append(w)
    if cur:
        lines.append(cur)
    return [sorted(l, key=lambda w: w["x0"]) for l in lines]


def _find_gutter(lines, width):
    """x position of the column gutter, or None for single-column pages.

    Looks for a narrow vertical strip near the page middle that almost no word
    crosses (only full-width lines such as the title may cross it) while both
    sides hold a substantial share of the text.
    """
    words = [w for ln in lines for w in ln]
    if len(words) < 80:
        return None
    lo, hi = int(0.38 * width), int(0.62 * width)
    counts = {}
    for x in range(lo, hi + 1):
        counts[x] = sum(1 for w in words if w["x0"] <= x <= w["x1"])
    best = min(counts.values())
    if best > 0.06 * len(words):
        return None
    tol = max(2, int(0.02 * len(words)))
    run = [x for x, c in counts.items() if c <= best + tol]
    # use the longest contiguous run of near-empty x positions
    runs, cur = [], [run[0]]
    for x in run[1:]:
        if x - cur[-1] <= 1:
            cur.append(x)
        else:
            runs.append(cur)
            cur = [x]
    runs.append(cur)
    longest = max(runs, key=len)
    if len(longest) < 6:  # gutter narrower than ~6pt: not a real column gap
        return None
    g = (longest[0] + longest[-1]) / 2
    left = sum(1 for w in words if (w["x0"] + w["x1"]) / 2 < g)
    right = len(words) - left
    if min(left, right) < 0.2 * len(words):
        return None
    return g


def _order_lines(lines, gutter, page_no):
    if gutter is None:
        return [_mk_line(l, page_no) for l in lines]
    out, left, right = [], [], []

    def flush():
        out.extend(left)
        out.extend(right)
        left.clear()
        right.clear()

    for ln in lines:
        L = [w for w in ln if (w["x0"] + w["x1"]) / 2 < gutter]
        R = [w for w in ln if (w["x0"] + w["x1"]) / 2 >= gutter]
        spans = any(w["x0"] < gutter - 2 and w["x1"] > gutter + 2 for w in ln)
        full = spans
        if not full and L and R:
            full = (min(w["x0"] for w in R) - max(w["x1"] for w in L)) < 9
        if full:  # full-width line (title, wide caption): ends the column run
            flush()
            out.append(_mk_line(ln, page_no))
        else:
            if L:
                left.append(_mk_line(L, page_no))
            if R:
                right.append(_mk_line(R, page_no))
    flush()
    return out


def _native_lines(page, page_no):
    words = page.extract_words(
        extra_attrs=["fontname", "size", "upright"],
        keep_blank_chars=False, x_tolerance=2, y_tolerance=2,
    )
    words = [w for w in words if w.get("upright", True)]
    if not words:
        return []
    lines = _group_lines(words)
    return _order_lines(lines, _find_gutter(lines, float(page.width)), page_no)


def _is_garbled(lines) -> bool:
    text = " ".join(l["text"] for l in lines)
    if text.count("(cid:") > 5:
        return True
    return len(text) > 50 and text.count("\ufffd") / len(text) > 0.05


# --------------------------------------------------------------------------- #
# OCR
# --------------------------------------------------------------------------- #
def _ocr_lines(page, page_no, dpi=300, lang="eng"):
    img = page.to_image(resolution=dpi).original
    d = pytesseract.image_to_data(
        img, lang=lang, config="--psm 3", output_type=pytesseract.Output.DICT
    )
    k = 72.0 / dpi
    groups = {}
    for i, t in enumerate(d["text"]):
        t = t.strip()
        try:
            conf = float(d["conf"][i])
        except (TypeError, ValueError):
            conf = -1
        if not t or conf < 20:
            continue
        groups.setdefault((d["block_num"][i], d["par_num"][i], d["line_num"][i]), []).append(i)
    lines = []
    for key in sorted(groups):
        idx = sorted(groups[key], key=lambda j: d["left"][j])
        size = median(d["height"][i] for i in idx) * k
        words = [{
            "text": d["text"][i].strip(), "size": size, "fontname": "",
            "top": d["top"][i] * k, "bottom": (d["top"][i] + d["height"][i]) * k,
            "x0": d["left"][i] * k, "x1": (d["left"][i] + d["width"][i]) * k,
        } for i in idx]
        lines.append(_mk_line(words, page_no))
    return lines


# --------------------------------------------------------------------------- #
# tables, running headers, headings, captions
# --------------------------------------------------------------------------- #
def _tables(page):
    out = []
    try:
        for tb in page.extract_tables() or []:
            rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in tb if r]
            if len(rows) < 2:
                continue
            width = max(len(r) for r in rows)
            total = sum(len(r) for r in rows)
            filled = sum(1 for r in rows for c in r if c)
            if width < 2 or filled / max(total, 1) < 0.5:
                continue
            md = ["| " + " | ".join(r + [""] * (width - len(r))) + " |" for r in rows]
            md.insert(1, "|" + "---|" * width)
            out.append("\n".join(md))
    except Exception:
        pass
    return out


def _strip_running(pages_lines, heights):
    """Drop page numbers and repeated running headers/footers."""
    n = len(pages_lines)
    sig = Counter()
    for lines, h in zip(pages_lines, heights):
        seen = set()
        for ln in lines:
            if ln["top"] < 0.07 * h or ln["bottom"] > 0.93 * h:
                seen.add(re.sub(r"\d+", "#", ln["text"].lower()).strip())
        sig.update(seen)
    thresh = max(2, int(0.4 * n)) if n >= 3 else 10**6
    cleaned = []
    for lines, h in zip(pages_lines, heights):
        keep = []
        for ln in lines:
            in_margin = ln["top"] < 0.07 * h or ln["bottom"] > 0.93 * h
            t = ln["text"].strip().lower()
            if in_margin:
                if re.fullmatch(r"[\divxlc\s\-\u2013.]{1,8}", t):
                    continue
                if sig[re.sub(r"\d+", "#", t).strip()] >= thresh:
                    continue
            keep.append(ln)
        cleaned.append(keep)
    return cleaned


HEAD_NAMES = re.compile(
    r"(abstract|introduction|background|related works?|preliminaries|"
    r"(research )?methodology|methods?|materials and methods|approach|"
    r"proposed (method|approach|framework|model|system)|model|framework|"
    r"experiments?|experimental (setup|results|evaluation)|evaluation|"
    r"results?( and discussion)?|discussion|analysis|limitations?|"
    r"future (work|directions)|conclusions?( and future work)?|"
    r"acknowledg(e)?ments?|references|bibliography|appendix.*|"
    r"dataset(s)?|implementation( details)?|ablation( study| studies)?)"
)
CORE_HEAD = re.compile(
    r"(abstract|introduction|related works?|conclusions?( and future work)?|"
    r"references|bibliography|acknowledg(e)?ments?)"
)
ARAB = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+([A-Z].{2,90})$")
ROMAN = re.compile(r"^([IVX]{1,5})\.\s+([A-Z].{2,90})$")
LETTER = re.compile(r"^([A-Z])\.\s+([A-Z].{2,90})$")


def _fix_smallcaps(t: str) -> str:
    # IEEE small-caps headings sometimes extract as "I. I NTRODUCTION"
    return re.sub(r"\b([A-Z]) ([A-Z]{2,})\b", r"\1\2", t)


def _body_size(lines):
    c = Counter()
    for l in lines:
        c[round(l["size"], 1)] += len(l["text"])
    return c.most_common(1)[0][0] if c else 10.0


def _heading_info(ln, body):
    t = ln["text"].strip()
    if len(t) < 3 or len(t) > 100 or len(t.split()) > 14:
        return None
    if re.match(r"^(table|fig\.?|figure)\b", t, re.I) or t.endswith((",", ";")):
        return None
    tn = _fix_smallcaps(t)
    big = ln["size"] >= body * 1.08
    cue = big or ln["bold"] or (tn.isupper() and len(tn) > 4)
    m_ar, m_ro, m_le = ARAB.match(tn), ROMAN.match(tn), LETTER.match(tn)
    name = re.sub(r"^(\d+(\.\d+)*|[IVX]+|[A-Z])[\.\)]?\s+", "", tn).strip(" .:").lower()
    known = HEAD_NAMES.fullmatch(name) is not None
    numbered = bool(m_ar or m_ro or m_le)
    if numbered and (cue or known) and not tn.endswith("."):
        if m_ar:
            level = m_ar.group(1).count(".") + 1
        else:
            level = 1 if m_ro else 2
        return level, tn
    if known and (cue or CORE_HEAD.fullmatch(name)):
        return 1, tn
    return None


CAPTION = re.compile(r"^(table|fig\.?|figure)\s+(\d+|[ivxlc]+)\s*(?:[\.:\-\u2013\u2014]|$)", re.I)
NOISE = re.compile(r"arxiv|preprint|proceedings|copyright|\u00a9|https?://|www\.", re.I)
AFFIL = re.compile(
    r"universit|institut|department|dept\.|laborator|\blab\b|school|college|centre|center|"
    r"faculty|\binc\b|corp|company|research|academy|hospital|@|\.edu|\.com|\.org|\bgoogle\b|"
    r"\bmicrosoft\b|\bmeta\b|deepmind|openai|\bchina\b|\busa\b|\bindia\b|\bgermany\b|\buk\b|\bcanada\b",
    re.I,
)
STOPW = re.compile(r"^(abstract|keywords?|index terms|introduction|(1|i)\.?\s+introduction)\b", re.I)


def _roman(s):
    vals = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
    total, prev = 0, 0
    for ch in reversed(s.lower()):
        v = vals.get(ch, 0)
        total += -v if v < prev else v
        prev = max(prev, v)
    return total


def _label_num(s):
    return int(s) if s.isdigit() else _roman(s)


def _find_title(lines, height):
    cand = [l for l in lines
            if l["top"] < 0.5 * height
            and len(re.sub(r"[^A-Za-z]", "", l["text"])) >= 4
            and not NOISE.search(l["text"])]
    if not cand:
        return "", []
    ms = max(l["size"] for l in cand)
    run = []
    for l in cand:
        if abs(l["size"] - ms) <= max(0.8, ms * 0.06):
            if run and (l["top"] - run[-1]["bottom"]) > 1.5 * ms:
                break
            run.append(l)
        elif run:
            break
    run = run[:4]
    return " ".join(l["text"] for l in run), run


def _find_authors(lines, title_run):
    if not title_run:
        return []
    last = title_run[-1]
    try:
        idx = next(i for i, l in enumerate(lines) if l is last)
    except StopIteration:
        return []
    names = []
    for l in lines[idx + 1: idx + 9]:
        t = l["text"]
        if STOPW.match(t) or len(t) > 150:
            break
        if AFFIL.search(t):
            if names:
                break
            continue
        if re.search(r"\d{3,}", t):
            continue
        names.append(t)
        if len(names) >= 3:
            break
    authors = []
    for t in names:
        for part in re.split(r",|\band\b|&|;|\u2217|\*|\u2020|\u2021|\d+", t):
            p = part.strip(" .")
            if 2 <= len(p.split()) <= 5 and re.match(r"^[A-Z\u00C0-\u017F][\w.\-' \u00C0-\u017F]+$", p):
                authors.append(p)
    return list(dict.fromkeys(authors))


def _find_abstract(text):
    m = re.search(r"(?im)^\s*abstract\b[\s.:\-\u2014\u2013]*", text)
    if not m:
        return ""
    rest = text[m.end():]
    e = re.search(
        r"(?im)^\s*(keywords?|key words|index terms|ccs concepts|(?:1|i)\.?\s+introduction|introduction)\b", rest
    )
    chunk = rest[: e.start()] if e else rest[:2500]
    return re.sub(r"\s+", " ", chunk).strip()[:3000]


# --------------------------------------------------------------------------- #
# text assembly
# --------------------------------------------------------------------------- #
def _lines_to_text(lines):
    paras, cur, prev = [], "", None
    for ln in lines:
        t = ln["text"]
        brk = (
            prev is None or ln.get("heading") or prev.get("heading")
            or ln["top"] < prev["top"] - 4
            or (ln["top"] - prev["bottom"]) > 0.65 * max(ln["size"], 6)
        )
        if brk:
            if cur:
                paras.append(cur)
            cur = t
        elif cur.endswith("-") and t[:1].islower():
            cur = cur[:-1] + t  # re-join words hyphenated at a line break
        else:
            cur = cur + " " + t
        prev = ln
    if cur:
        paras.append(cur)
    return "\n\n".join(paras)


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def extract_pdf(path, ocr="auto", min_chars=40, dpi=300, lang=None):
    """ocr: 'auto' (OCR pages with no text layer), 'off', or 'force' (OCR all pages)."""
    lang = lang or os.getenv("OCR_LANG", "eng")
    can_ocr = ocr != "off" and ocr_available()
    warnings, page_lines, methods, heights, tables = [], [], [], [], []

    with pdfplumber.open(path) as pdf:
        n_pages = len(pdf.pages)
        if n_pages == 0:
            raise ValueError("The PDF has no pages.")
        for i, page in enumerate(pdf.pages, start=1):
            heights.append(float(page.height))
            lines = _native_lines(page, i)
            chars = sum(len(l["text"]) for l in lines)
            method = "text"
            if chars < min_chars or _is_garbled(lines) or ocr == "force":
                if can_ocr:
                    try:
                        lines = _ocr_lines(page, i, dpi, lang)
                        method = "ocr"
                    except Exception as e:  # pragma: no cover
                        warnings.append(f"OCR failed on page {i}: {e}")
                if method != "ocr" and sum(len(l["text"]) for l in lines) < min_chars:
                    method = "empty"
            page_lines.append(lines)
            methods.append(method)
            tables.append(_tables(page) if method == "text" else [])

    empty = [i + 1 for i, m in enumerate(methods) if m == "empty"]
    if empty:
        why = ("OCR is disabled." if ocr == "off" else
               "Install Tesseract to enable OCR." if not ocr_available() else "OCR found no text.")
        warnings.append(f"No readable text on page(s) {', '.join(map(str, empty[:10]))}. {why}")

    page_lines = _strip_running(page_lines, heights)
    all_lines = [l for pl in page_lines for l in pl]
    body = _body_size(all_lines)

    # title / authors from page 1
    p1 = page_lines[0]
    title, title_run = _find_title(p1, heights[0])
    authors = _find_authors(p1, title_run)
    run_ids = {id(l) for l in title_run}

    # headings
    for l in all_lines:
        l["heading"] = 0
        if id(l) in run_ids:
            continue
        info = _heading_info(l, body)
        if info:
            l["heading"], l["text"] = info

    # cut the reference list (only if it starts in the later part of the paper)
    ref_page = None
    for l in all_lines:
        if l["heading"] and re.sub(r"^[\dIVX.\s]+", "", l["text"]).strip().lower() in ("references", "bibliography"):
            if l["page"] >= max(1, 0.4 * n_pages):
                ref_page = l["page"]
                l["in_refs_start"] = True
                break
    in_refs = False
    for l in all_lines:
        if l.get("in_refs_start"):
            in_refs = True
        l["in_refs"] = in_refs

    # per-page text
    pages = []
    for i, lines in enumerate(page_lines, start=1):
        text = _lines_to_text(lines)
        body_text = _lines_to_text([l for l in lines if not l["in_refs"]])
        pages.append({
            "page": i, "method": methods[i - 1], "text": text, "body_text": body_text,
            "tables": tables[i - 1], "chars": len(text),
        })

    # sections and heading outline
    sections, cur, headings = [], {"heading": "", "level": 0, "page": 1, "lines": []}, []
    for l in all_lines:
        if l["heading"]:
            sections.append(cur)
            cur = {"heading": l["text"], "level": l["heading"], "page": l["page"], "lines": []}
            headings.append({"text": l["text"], "level": l["heading"], "page": l["page"]})
        elif not l["in_refs"]:
            cur["lines"].append(l)
    sections.append(cur)
    sections = [
        {"heading": s["heading"], "level": s["level"], "page": s["page"], "text": _lines_to_text(s["lines"])}
        for s in sections if s["lines"] or s["heading"]
    ]

    # figure / table captions
    captions, seen = [], set()
    for idx, l in enumerate(all_lines):
        m = CAPTION.match(l["text"])
        if not m:
            continue
        kind = "table" if m.group(1).lower().startswith("t") else "figure"
        num = _label_num(m.group(2))
        if (kind, num) in seen or num <= 0 or num > 200:
            continue
        seen.add((kind, num))
        text = l["text"]
        for nxt in all_lines[idx + 1: idx + 3]:
            if (nxt["page"] == l["page"] and 0 <= nxt["top"] - l["bottom"] < 1.2 * l["size"]
                    and not CAPTION.match(nxt["text"])):
                text += " " + nxt["text"]
        captions.append({"kind": kind, "num": num, "page": l["page"], "text": text[:400]})

    abstract = _find_abstract("\n\n".join(p["body_text"] for p in pages[:2]))

    return {
        "n_pages": n_pages,
        "title": title,
        "authors": authors,
        "abstract": abstract,
        "headings": headings,
        "sections": sections,
        "captions": captions,
        "pages": pages,
        "scanned_pages": [i + 1 for i, m in enumerate(methods) if m == "ocr"],
        "ref_start_page": ref_page,
        "warnings": warnings,
        "metadata_source": "layout",
    }
