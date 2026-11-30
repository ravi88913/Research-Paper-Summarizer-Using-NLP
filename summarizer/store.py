"""Tiny on-disk document store (one folder per uploaded paper)."""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_ID = re.compile(r"^[0-9a-f]{32}$")
_cache: dict[str, dict] = {}


def valid_id(doc_id: str) -> bool:
    return bool(_ID.match(doc_id or ""))


def doc_dir(doc_id: str) -> Path:
    return DATA_DIR / doc_id


def pdf_path(doc_id: str) -> Path:
    return doc_dir(doc_id) / "paper.pdf"


def save_doc(doc: dict) -> None:
    d = doc_dir(doc["doc_id"])
    d.mkdir(parents=True, exist_ok=True)
    (d / "doc.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    _cache[doc["doc_id"]] = doc


def load_doc(doc_id: str) -> dict | None:
    if not valid_id(doc_id):
        return None
    if doc_id in _cache:
        return _cache[doc_id]
    f = doc_dir(doc_id) / "doc.json"
    if not f.exists():
        return None
    doc = json.loads(f.read_text(encoding="utf-8"))
    _cache[doc_id] = doc
    return doc


def delete_doc(doc_id: str) -> None:
    if valid_id(doc_id):
        _cache.pop(doc_id, None)
        shutil.rmtree(doc_dir(doc_id), ignore_errors=True)
