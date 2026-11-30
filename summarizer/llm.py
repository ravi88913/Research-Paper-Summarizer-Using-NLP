"""Minimal Google Gemini API client (plain HTTP via `requests`, no SDK needed).

* Every call has an overall deadline (GEMINI_TIMEOUT, default 150 s).
* If the chosen model is overloaded (503/429/5xx) or unavailable (404), the client
  automatically tries other Gemini Flash models that your key can use.
* Every attempt is logged to the console as "[gemini] ...".
"""
from __future__ import annotations

import os
import re
import time

import requests

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
LAST_USED: str | None = None
_models_cache: list[str] | None = None


class LLMError(RuntimeError):
    pass


def _log(msg: str) -> None:
    print(f"[gemini] {msg}", flush=True)


def _key() -> str | None:
    return os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")


def available() -> bool:
    return bool(_key())


def model(fast: bool = False) -> str:
    if fast:
        return os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
    return os.getenv("GEMINI_MODEL", "gemini-3.8-flash")


def last_model() -> str:
    return LAST_USED or model()


def _system_text(system) -> str:
    if isinstance(system, str):
        return system
    return "\n\n".join(b.get("text", "") for b in system)


def _list_models() -> list[str]:
    """Model ids (without 'models/') that this key can call with generateContent."""
    global _models_cache
    if _models_cache is not None:
        return _models_cache
    out: list[str] = []
    try:
        r = requests.get(API_ROOT, headers={"x-goog-api-key": _key() or ""}, params={"pageSize": 200}, timeout=10)
        if r.status_code == 200:
            for m in r.json().get("models", []):
                if "generateContent" in m.get("supportedGenerationMethods", []):
                    out.append(m["name"].split("/", 1)[-1])
    except Exception as e:
        _log(f"could not list models: {e}")
    _models_cache = out
    return out


def _fallbacks(primary: str) -> list[str]:
    env = os.getenv("GEMINI_FALLBACK_MODELS", "").strip()
    if env:
        return [m.strip() for m in env.split(",") if m.strip() and m.strip() != primary]
    cands = []
    for m in _list_models():
        g = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)-(flash-lite|flash)", m)  # stable text models only
        if g and m != primary:
            cands.append((float(g.group(1)), g.group(2) == "flash", m))
    cands.sort(reverse=True)
    return [m for _, _, m in cands[:3]]


def _payload(name, system, messages, max_tokens, json_mode, think):
    contents = [
        {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
        for m in messages
    ]
    gen = {"maxOutputTokens": min(max_tokens * 2 + 4000, 60000)}  # thinking tokens count too
    if json_mode:
        gen["responseMimeType"] = "application/json"
    if think and name.startswith("gemini-3"):
        gen["thinkingConfig"] = {"thinkingLevel": think}
    return {
        "contents": contents,
        "systemInstruction": {"parts": [{"text": _system_text(system)}]},
        "generationConfig": gen,
    }


def complete(system, messages, max_tokens=2000, fast=False, json_mode=False) -> str:
    """messages: [{'role': 'user'|'assistant', 'content': str}, ...] -> reply text."""
    global LAST_USED
    key = _key()
    if not key:
        raise LLMError("GEMINI_API_KEY is not set.")
    primary = model(fast)
    total_timeout = float(os.getenv("GEMINI_TIMEOUT", "150"))
    think = os.getenv("GEMINI_THINKING", "low").strip()
    size = sum(len(m["content"]) for m in messages) + len(_system_text(system))
    headers = {"x-goog-api-key": key, "Content-Type": "application/json"}

    start = time.time()
    queue, loaded_fallbacks = [primary], False
    last, not_found = "", None

    while queue:
        name = queue.pop(0)
        payload = _payload(name, system, messages, max_tokens, json_mode, think)
        url = f"{API_ROOT}/{name}:generateContent"
        for attempt in (1, 2):
            remaining = total_timeout - (time.time() - start)
            if remaining < 5:
                queue = []
                break
            _log(f"model={name} attempt {attempt}: prompt~{size:,} chars, up to {int(remaining)}s left")
            try:
                r = requests.post(url, headers=headers, json=payload, timeout=(10, min(remaining, 120)))
            except requests.RequestException as e:
                last = f"{type(e).__name__}: {str(e)[:150]}"
                _log(f"network problem: {last}")
                time.sleep(min(2, max(0, remaining - 5)))
                continue
            _log(f"HTTP {r.status_code} after {time.time() - start:.1f}s")

            if r.status_code == 400 and "thinkingConfig" in payload["generationConfig"] and "thinking" in r.text.lower():
                del payload["generationConfig"]["thinkingConfig"]
                _log("retrying without the thinking setting")
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"{r.status_code}: {r.text[:200]}"
                wait = 2 * attempt
                try:
                    wait = max(wait, min(int(r.headers.get("Retry-After", 0)), 20))
                except (TypeError, ValueError, AttributeError):
                    pass
                if attempt == 1:
                    time.sleep(min(wait, max(0, remaining - 5)))
                continue
            if r.status_code == 404:
                not_found = not_found or f"Gemini model '{name}' was not found or is not available to your account."
                last = f"404 for {name}"
                break
            if r.status_code >= 400:
                raise LLMError(f"Gemini API error {r.status_code}: {r.text[:300]}")

            data = r.json()
            block = (data.get("promptFeedback") or {}).get("blockReason")
            if block:
                raise LLMError(f"Gemini blocked the request ({block}).")
            cands = data.get("candidates") or []
            if not cands:
                raise LLMError("Gemini returned no answer.")
            parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            if not text.strip():
                raise LLMError(f"Gemini returned an empty answer (finish reason: {cands[0].get('finishReason')}).")
            LAST_USED = name
            if name != primary:
                _log(f"answered by fallback model {name} (primary {primary} was unavailable)")
            return text

        # this model did not work: queue other models once
        if not queue and not loaded_fallbacks and total_timeout - (time.time() - start) >= 5:
            loaded_fallbacks = True
            queue = _fallbacks(primary)
            if queue:
                _log(f"{primary} is not responding; trying: {', '.join(queue)}")

    if not_found and not last.startswith(("429", "5")):
        raise LLMError(not_found + " Set GEMINI_MODEL in .env to a model your key can use "
                       "(run `python check_gemini.py --list` to see them), then restart.")
    if last.startswith("429"):
        raise LLMError("Gemini rate limit or quota reached. Wait a minute and retry, or check your quota in Google AI Studio.")
    if last[:3] in ("500", "502", "503", "504"):
        raise LLMError("Gemini is overloaded right now (high demand) and no other model answered. "
                       "Wait a minute and try again, or set GEMINI_MODEL in .env to another model "
                       "(`python check_gemini.py --list` shows the ones you can use).")
    raise LLMError(
        f"Gemini did not answer within {int(total_timeout)}s (last problem: {last or 'no response'}). "
        "Check your internet connection and that GEMINI_API_KEY is valid; run `python check_gemini.py` to test.")
