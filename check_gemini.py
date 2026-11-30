"""Quick connection test.

    python check_gemini.py          send one tiny request using the settings in .env
    python check_gemini.py --list   list the Gemini models your key can use
"""
import sys
import time

import app  # noqa: F401  (loads .env)
from summarizer import llm

print("Key set:", llm.available())
print("Model  :", llm.model())
if not llm.available():
    raise SystemExit("No GEMINI_API_KEY found. Put it in the .env file next to app.py.")

if "--list" in sys.argv:
    names = llm._list_models()
    print("\nModels your key can use for generateContent:")
    print("\n".join("  " + n for n in names) if names else "  (could not list models - check key/connection)")
    raise SystemExit(0)

t = time.time()
try:
    reply = llm.complete("Answer in one word.", [{"role": "user", "content": "Say OK"}], max_tokens=20)
    print(f"Reply  : {reply.strip()!r}  ({time.time() - t:.1f}s) from {llm.last_model()}  -> Gemini works.")
except llm.LLMError as e:
    print(f"FAILED after {time.time() - t:.1f}s:\n{e}")
