# Research Paper Summarizer

Upload a research paper (PDF), get a structured summary, and chat with the paper.
Answers cite page numbers; click a page chip to jump to that page in the viewer.

## Features

| Feature | How it works |
|---|---|
| **PDF upload and extraction** | `pdfplumber` reads the text layer, rebuilds two-column reading order, strips running headers and page numbers, and detects the title, authors, abstract, headings, figure/table captions and ruled tables. |
| **Scanned PDFs** | Pages with no text layer are rendered at 300 dpi and OCR'd with Tesseract; title, authors and headings are still detected. "Force OCR" re-reads every page. |
| **Structured summary** | Five sections: problem and objective, methodology, dataset and experiments, key results and contributions, limitations and future work. Each claim is tagged `[p. N]`. |
| **Adjustable** | Style: overview, detailed, beginner-friendly, technical. Length: short, medium, long. Pick any subset of sections. Export as Markdown. |
| **Chat** | Short papers are sent whole (sent with every question); long ones use BM25 page retrieval. Questions like "What does Table 2 show?" are routed to the page holding that caption. |
| **Demo mode** | With no API key, an extractive (non-AI) summary and chat run so you can try the pipeline offline. |

## Setup

1. Python 3.10+.
2. Install Tesseract OCR (only needed for scanned PDFs):
   - macOS: `brew install tesseract`
   - Ubuntu/Debian: `sudo apt install tesseract-ocr`
   - Windows: install from https://github.com/UB-Mannheim/tesseract/wiki and set `TESSERACT_CMD` in `.env`
3. Install and run:

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then put your GEMINI_API_KEY in .env
python app.py               # open http://localhost:5000
```

Run the tests: `python -m unittest discover -s tests -v`

## If something seems stuck

- Watch the terminal where `python app.py` is running: every Gemini call prints `[gemini] ...` lines (attempt, HTTP status, seconds).
- If the model is overloaded (503) or unavailable (404), other Gemini Flash models your key can use are tried automatically; set `GEMINI_FALLBACK_MODELS=a,b` to choose them yourself.
- Run `python check_gemini.py --list` to see which models your key can use, and `python check_gemini.py` to test your key, model and connection with one tiny request.
- Calls stop after 150 s (`GEMINI_TIMEOUT`) with an explanatory message instead of spinning forever.
- `GEMINI_THINKING` (default `low`) sets how much Gemini 3 models reason before answering; `low` is faster and enough for summaries.

## Project layout

```
app.py                  Flask API + static file server
summarizer/
  pdf_extract.py        text, OCR, title/authors/abstract/headings/captions/tables
  summarize.py          prompts, styles/lengths, JSON parsing, metadata cleanup
  chat.py               grounded Q&A with page citations
  retrieval.py          BM25 + table/figure/section boosts
  fallback.py           extractive demo mode
  llm.py                Google Gemini API client (plain HTTP)
  store.py              on-disk document store (data/<id>/)
static/                 index.html, app.js, style.css
tests/test_pipeline.py  15 tests (extraction, OCR, LLM path with mocks, HTTP API)
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/upload` (multipart `file`, optional `ocr=auto|off|force`) | extract and store; returns metadata, outline, captions |
| `POST /api/summarize` `{doc_id, mode, length, sections}` | structured summary |
| `POST /api/chat` `{doc_id, question, history, mode}` | answer + cited pages |
| `GET /api/docs/<id>` / `/pdf` / `/pages/<n>` | metadata, original PDF, page text |
| `DELETE /api/docs/<id>` | remove a paper |
| `GET /api/health` | LLM and OCR status |

## Configuration (`.env`)

`GEMINI_API_KEY`, `GEMINI_TIMEOUT`, `GEMINI_THINKING`, `GEMINI_FALLBACK_MODELS`, `GEMINI_MODEL` (default `gemini-3.8-flash`), `GEMINI_FAST_MODEL` (metadata cleanup,
default `gemini-3.5-flash-lite`), `TESSERACT_CMD`, `OCR_LANG`, `FULL_CONTEXT_CHARS`, `MAX_UPLOAD_MB`, `PORT`.

## Known limits

- Figures are not interpreted visually; for "Figure N" questions the model sees the caption and surrounding text only.
  Sending page images to a vision-capable model would be the natural next step.
- Only ruled tables are detected as tables; borderless tables stay in the page text, where the model can usually still read them.
- Equations are extracted as plain text and may lose formatting.
- The app is single-user and has no login; it binds to 127.0.0.1. Put authentication in front of it before exposing it
  to a network. Uploaded papers are stored in `data/` and sent to the Google Gemini API when AI features are on.
- Heading and author detection are heuristics tuned on typical IEEE/ACM/arXiv layouts; unusual templates may need tweaks
  in `pdf_extract.py`.
