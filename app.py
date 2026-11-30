"""Research Paper Summarizer - Flask backend.

Run:  python app.py      then open http://localhost:5000
"""
import os
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory
from werkzeug.utils import secure_filename

BASE = Path(__file__).resolve().parent


def _load_dotenv():
    env = BASE / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()

from summarizer import chat as chat_mod  # noqa: E402
from summarizer import llm, pdf_extract, store  # noqa: E402
from summarizer import summarize as summ  # noqa: E402

app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_UPLOAD_MB", "50")) * 1024 * 1024


def err(message, status=400):
    return jsonify({"error": message}), status


def public_meta(doc):
    return {
        "doc_id": doc["doc_id"],
        "filename": doc.get("filename", ""),
        "n_pages": doc["n_pages"],
        "title": doc.get("title", ""),
        "authors": doc.get("authors", []),
        "abstract": doc.get("abstract", ""),
        "headings": doc.get("headings", []),
        "captions": doc.get("captions", []),
        "scanned_pages": doc.get("scanned_pages", []),
        "warnings": doc.get("warnings", []),
        "metadata_source": doc.get("metadata_source", "layout"),
        "pages": [{"page": p["page"], "method": p["method"], "chars": p["chars"]} for p in doc["pages"]],
        "llm_enabled": llm.available(),
    }


def get_doc_or_404(doc_id):
    doc = store.load_doc(doc_id)
    return doc


@app.errorhandler(413)
def too_large(_e):
    return err(f"File too large (limit {app.config['MAX_CONTENT_LENGTH'] // 1024 // 1024} MB).", 413)


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify({"ok": True, "llm": llm.available(), "model": llm.model() if llm.available() else None,
                    "ocr": pdf_extract.ocr_available()})


@app.post("/api/upload")
def upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return err("No file uploaded.")
    head = f.stream.read(5)
    f.stream.seek(0)
    if head != b"%PDF-":
        return err("That does not look like a PDF file.")
    ocr = request.form.get("ocr", "auto")
    if ocr not in ("auto", "off", "force"):
        ocr = "auto"

    doc_id = uuid.uuid4().hex
    path = store.pdf_path(doc_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    f.save(path)
    try:
        doc = pdf_extract.extract_pdf(path, ocr=ocr)
    except Exception as e:  # encrypted, corrupt, ...
        store.delete_doc(doc_id)
        msg = str(e)
        if "password" in msg.lower() or "encrypt" in msg.lower():
            return err("This PDF is password-protected. Remove the password and try again.", 422)
        return err(f"Could not read this PDF: {msg[:200]}", 422)

    if sum(p["chars"] for p in doc["pages"]) < 200:
        store.delete_doc(doc_id)
        return err("No readable text found in this PDF. If it is a scan, install Tesseract OCR and try again.", 422)

    doc["doc_id"] = doc_id
    doc["filename"] = secure_filename(f.filename)
    try:
        summ.refine_metadata(doc)
    except Exception:
        pass  # metadata cleanup is best-effort
    store.save_doc(doc)
    return jsonify(public_meta(doc))


@app.get("/api/docs/<doc_id>")
def doc_meta(doc_id):
    doc = get_doc_or_404(doc_id)
    return jsonify(public_meta(doc)) if doc else err("Document not found.", 404)


@app.get("/api/docs/<doc_id>/pdf")
def doc_pdf(doc_id):
    if not store.valid_id(doc_id) or not store.pdf_path(doc_id).exists():
        return err("Document not found.", 404)
    return send_file(store.pdf_path(doc_id), mimetype="application/pdf", download_name="paper.pdf")


@app.get("/api/docs/<doc_id>/pages/<int:n>")
def doc_page(doc_id, n):
    doc = get_doc_or_404(doc_id)
    if not doc or not 1 <= n <= doc["n_pages"]:
        return err("Page not found.", 404)
    p = doc["pages"][n - 1]
    return jsonify({"page": n, "method": p["method"], "text": p["text"], "tables": p.get("tables", [])})


@app.delete("/api/docs/<doc_id>")
def doc_delete(doc_id):
    store.delete_doc(doc_id)
    return jsonify({"ok": True})


@app.post("/api/summarize")
def api_summarize():
    body = request.get_json(silent=True) or {}
    doc = get_doc_or_404(body.get("doc_id", ""))
    if not doc:
        return err("Document not found. Upload the paper again.", 404)
    try:
        result = summ.summarize(doc, body.get("mode", "detailed"), body.get("length", "medium"),
                                body.get("sections"))
    except llm.LLMError as e:
        return err(str(e), 502)
    return jsonify(result)


@app.post("/api/chat")
def api_chat():
    body = request.get_json(silent=True) or {}
    doc = get_doc_or_404(body.get("doc_id", ""))
    question = (body.get("question") or "").strip()
    if not doc:
        return err("Document not found. Upload the paper again.", 404)
    if not question:
        return err("Please type a question.")
    try:
        result = chat_mod.answer(doc, question[:2000], body.get("history"), body.get("mode", "detailed"))
    except llm.LLMError as e:
        return err(str(e), 502)
    return jsonify(result)


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    print(f"Research Paper Summarizer on http://localhost:{port}  "
          f"(LLM: {'on' if llm.available() else 'OFF - demo mode'}, OCR: {'on' if pdf_extract.ocr_available() else 'OFF'})")
    app.run(host="127.0.0.1", port=port, debug=False)
