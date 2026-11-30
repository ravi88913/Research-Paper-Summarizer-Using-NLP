"""End-to-end tests: extraction, OCR, summary, chat, HTTP API.

Run from the project root:   python -m unittest discover -s tests -v
(needs reportlab; OCR tests are skipped when Tesseract is not installed)
"""
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("GOOGLE_API_KEY", None)

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

import pdfplumber

from summarizer import chat, llm, pdf_extract, retrieval, store, summarize

BODY = (
    "We study image classification under label noise. Convolutional neural networks (CNN) learn local features "
    "that are robust to small shifts, which is why we adopt a CNN backbone. "
)


def make_paper(path):
    ss = getSampleStyleSheet()
    title = ParagraphStyle("t", parent=ss["Title"], fontSize=20, leading=24)
    h = ParagraphStyle("h", parent=ss["Heading2"], fontSize=13)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=13)
    doc = SimpleDocTemplate(str(path), pagesize=letter)
    s = [
        Paragraph("Robust Image Classification with Noisy Labels", title),
        Paragraph("Jane Doe, John Smith", ss["Normal"]),
        Paragraph("Department of Computer Science, Example University", ss["Normal"]),
        Spacer(1, 12),
        Paragraph("Abstract", h),
        Paragraph("We propose a noise-robust training method for CNN classifiers and show it improves accuracy by 4.2% "
                  "on CIFAR-10 with 40% label noise.", body),
        Paragraph("1 Introduction", h),
        Paragraph(BODY * 12, body),
        Paragraph("2 Method", h),
        Paragraph("Our approach adds a loss-correction term to a ResNet backbone. " * 10, body),
        PageBreak(),
        Paragraph("3 Experiments", h),
        Paragraph("We evaluate on the CIFAR-10 dataset with 50,000 training images and compare with three baselines. " * 8, body),
        Paragraph("Table 2. Accuracy of all methods on CIFAR-10 with 40% noise.", body),
        Paragraph("4 Results", h),
        Paragraph("Our method outperforms all baselines, reaching 87.1% accuracy and improving by 4.2%. " * 8, body),
        Paragraph("5 Conclusion", h),
        Paragraph("A limitation is the reliance on a known noise rate. Future work will relax this assumption. " * 4, body),
        PageBreak(),
        Paragraph("References", h),
        Paragraph("[1] A. Author. A paper. 2020.", body),
    ]
    doc.build(s)


def make_scanned(src_pdf, dst_pdf):
    with pdfplumber.open(src_pdf) as pdf:
        imgs = [p.to_image(resolution=200).original.convert("RGB") for p in pdf.pages[:2]]
    imgs[0].save(dst_pdf, save_all=True, append_images=imgs[1:], resolution=200)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.pdf = Path(cls.tmp.name) / "paper.pdf"
        make_paper(cls.pdf)
        cls.doc = pdf_extract.extract_pdf(cls.pdf, ocr="off")
        cls.doc["doc_id"] = "a" * 32

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class TestExtraction(Base):
    def test_metadata(self):
        d = self.doc
        self.assertEqual(d["n_pages"], 3)
        self.assertIn("Noisy Labels", d["title"])
        self.assertIn("Jane Doe", d["authors"])
        self.assertIn("noise-robust", d["abstract"])

    def test_headings_and_captions(self):
        names = [h["text"] for h in self.doc["headings"]]
        for want in ("1 Introduction", "3 Experiments", "5 Conclusion"):
            self.assertIn(want, names)
        cap = [c for c in self.doc["captions"] if c["kind"] == "table" and c["num"] == 2]
        self.assertTrue(cap and cap[0]["page"] == 2)

    def test_references_excluded_from_body(self):
        self.assertEqual(self.doc["ref_start_page"], 3)
        self.assertNotIn("A. Author", self.doc["pages"][2]["body_text"])
        self.assertIn("A. Author", self.doc["pages"][2]["text"])

    @unittest.skipUnless(pdf_extract.ocr_available(), "Tesseract not installed")
    def test_scanned_pdf_uses_ocr(self):
        scan = Path(self.tmp.name) / "scan.pdf"
        make_scanned(self.pdf, scan)
        d = pdf_extract.extract_pdf(scan, ocr="auto")
        self.assertEqual(d["scanned_pages"], [1, 2])
        self.assertIn("classification", d["pages"][0]["text"].lower())
        self.assertIn("Noisy Labels", d["title"])
        self.assertIn("Jane Doe", d["authors"])


class TestRetrieval(Base):
    def test_table_reference_boosts_caption_page(self):
        self.assertEqual(retrieval.rank_pages(self.doc, "What does Table 2 show?", k=2)[0], 2)

    def test_roman_labels(self):
        self.assertEqual(retrieval.mentioned_labels("explain TABLE II and Fig. 3"), [("table", 2), ("figure", 3)])

    def test_cited_pages(self):
        self.assertEqual(chat.cited_pages("a [p. 2] b [pp. 3-4] c [p. 9]", 5), [2, 3, 4])


class TestDemoMode(Base):
    def test_summary_sections(self):
        r = summarize.summarize(self.doc, "overview", "short")
        self.assertTrue(r["demo"])
        self.assertEqual([s["key"] for s in r["sections"]], summarize.SECTION_KEYS)

    def test_chat_cites_pages(self):
        r = chat.answer(self.doc, "Why CNN?")
        self.assertTrue(r["demo"])
        self.assertTrue(r["sources"])


class TestLLMPath(Base):
    FAKE = json.dumps({
        "title": "Robust Image Classification with Noisy Labels",
        "tldr": "A noise-robust training method.",
        "sections": {k: f"Text for {k} [p. 1]" for k in summarize.SECTION_KEYS},
        "key_terms": [{"term": "CNN", "meaning": "a type of network"}],
    })

    def test_summary_json_and_beginner_terms(self):
        calls = []

        def fake(system, messages, max_tokens=0, fast=False, json_mode=False):
            calls.append(messages[0]["content"])
            return "```json\n" + self.FAKE + "\n```"

        with mock.patch.object(llm, "available", return_value=True), mock.patch.object(llm, "complete", fake):
            doc = dict(self.doc, doc_id="b" * 32)
            r = summarize.summarize(doc, "beginner", "medium", ["problem", "results"])
        self.assertFalse(r["demo"])
        self.assertEqual([s["key"] for s in r["sections"]], ["problem", "results"])
        self.assertEqual(r["key_terms"][0]["term"], "CNN")
        self.assertIn("=== PAGE 2 ===", calls[0])
        self.assertNotIn("A. Author", calls[0])      # references stripped
        self.assertIn("BEGINNER", calls[0])

    def test_invalid_json_triggers_retry(self):
        replies = iter(["sorry, here you go: not json", self.FAKE])
        with mock.patch.object(llm, "available", return_value=True), \
             mock.patch.object(llm, "complete", lambda *a, **k: next(replies)):
            r = summarize.summarize(dict(self.doc, doc_id="c" * 32), "detailed", "short")
        self.assertEqual(r["sections"][0]["key"], "problem")

    def test_chat_full_context_and_citations(self):
        seen = {}

        def fake(system, messages, max_tokens=0, fast=False, json_mode=False):
            seen["system"], seen["messages"] = system, messages
            return "They used a CNN because it is robust to shifts [p. 1]."

        with mock.patch.object(llm, "available", return_value=True), mock.patch.object(llm, "complete", fake):
            r = chat.answer(self.doc, "Why did the authors use CNN?",
                            history=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
        self.assertEqual(r["sources"], [1])
        self.assertEqual([m["role"] for m in seen["messages"]], ["user", "assistant", "user"])
        self.assertIn("Table 2", seen["system"])   # caption index included


class TestGeminiClient(unittest.TestCase):
    def _resp(self, status=200, body=None):
        r = mock.Mock(status_code=status, text=json.dumps(body or {}))
        r.json.return_value = body or {}
        return r

    def test_request_shape_and_parsing(self):
        ok = {"candidates": [{"content": {"parts": [{"text": "hi ", "thought": True}, {"text": "answer"}]}}]}
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), \
             mock.patch("summarizer.llm.requests.post", return_value=self._resp(200, ok)) as post:
            out = llm.complete("SYS", [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                                       {"role": "user", "content": "q2"}], max_tokens=500, json_mode=True)
        self.assertEqual(out, "answer")                      # thought parts are dropped
        url = post.call_args.args[0]
        kw = post.call_args.kwargs
        self.assertTrue(url.endswith("/gemini-3.8-flash:generateContent"))
        self.assertEqual(kw["headers"]["x-goog-api-key"], "k")
        self.assertEqual([c["role"] for c in kw["json"]["contents"]], ["user", "model", "user"])
        self.assertEqual(kw["json"]["systemInstruction"]["parts"][0]["text"], "SYS")
        self.assertEqual(kw["json"]["generationConfig"]["responseMimeType"], "application/json")

    def test_errors(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
            with mock.patch("summarizer.llm.requests.post", return_value=self._resp(400, {"error": "API key not valid"})):
                with self.assertRaises(llm.LLMError):
                    llm.complete("s", [{"role": "user", "content": "x"}])
            with mock.patch("summarizer.llm.requests.post", return_value=self._resp(200, {"promptFeedback": {"blockReason": "SAFETY"}})):
                with self.assertRaises(llm.LLMError):
                    llm.complete("s", [{"role": "user", "content": "x"}])
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(llm.available())


class TestGeminiRobustness(unittest.TestCase):
    def setUp(self):
        p = mock.patch("summarizer.llm._list_models", return_value=[])
        p.start()
        self.addCleanup(p.stop)

    def test_gives_up_with_clear_message_instead_of_hanging(self):
        import requests
        calls = []

        def boom(*a, **k):
            calls.append(1)
            raise requests.ConnectionError("network unreachable")

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k", "GEMINI_TIMEOUT": "150"}), \
             mock.patch("summarizer.llm.requests.post", boom), mock.patch("summarizer.llm.time.sleep"):
            with self.assertRaises(llm.LLMError) as cm:
                llm.complete("s", [{"role": "user", "content": "x"}])
        self.assertLessEqual(len(calls), 4)
        self.assertIn("check_gemini.py", str(cm.exception))

    def test_deadline_stops_retries(self):
        import requests
        t = {"now": 1000.0}

        def fake_time():
            return t["now"]

        attempts = []

        def slow_fail(*a, **k):
            attempts.append(1)
            t["now"] += 100          # each attempt "takes" 100 s
            raise requests.Timeout("read timed out")

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k", "GEMINI_TIMEOUT": "150"}), \
             mock.patch("summarizer.llm.requests.post", slow_fail), \
             mock.patch("summarizer.llm.time.time", fake_time), mock.patch("summarizer.llm.time.sleep"):
            with self.assertRaises(llm.LLMError):
                llm.complete("s", [{"role": "user", "content": "x"}])
        self.assertEqual(len(attempts), 2)       # 150 s budget: second attempt uses it up

    def test_thinking_setting_dropped_if_rejected(self):
        import copy
        seen = []
        bad = mock.Mock(status_code=400, text='{"error": "thinkingConfig not supported"}', headers={})
        ok = mock.Mock(status_code=200, text="{}", headers={})
        ok.json.return_value = {"candidates": [{"content": {"parts": [{"text": "fine"}]}}]}
        replies = iter([bad, ok])

        def fake_post(url, **kw):
            seen.append(copy.deepcopy(kw["json"]["generationConfig"]))
            return next(replies)

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), \
             mock.patch("summarizer.llm.requests.post", fake_post):
            self.assertEqual(llm.complete("s", [{"role": "user", "content": "x"}]), "fine")
        self.assertIn("thinkingConfig", seen[0])
        self.assertNotIn("thinkingConfig", seen[1])


class TestGeminiFallback(unittest.TestCase):
    def test_overloaded_primary_falls_back_to_another_model(self):
        ok = mock.Mock(status_code=200, text="{}", headers={})
        ok.json.return_value = {"candidates": [{"content": {"parts": [{"text": "from fallback"}]}}]}
        busy = mock.Mock(status_code=503, text='{"error": {"status": "UNAVAILABLE"}}', headers={})
        urls = []

        def fake_post(url, **kw):
            urls.append(url)
            return busy if "gemini-3.8-flash:" in url else ok

        models = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-pro", "gemini-3.8-flash-tts"]
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}, clear=False), \
             mock.patch("summarizer.llm._list_models", return_value=models), \
             mock.patch("summarizer.llm.requests.post", fake_post), mock.patch("summarizer.llm.time.sleep"):
            os.environ.pop("GEMINI_FALLBACK_MODELS", None)
            out = llm.complete("s", [{"role": "user", "content": "x"}])
        self.assertEqual(out, "from fallback")
        self.assertEqual(llm.last_model(), "gemini-3.5-flash")
        self.assertEqual(sum("gemini-3.8-flash:" in u for u in urls), 2)   # two tries, then switch
        self.assertFalse(any("tts" in u or "2.5-pro" in u for u in urls))

    def test_all_overloaded_gives_clear_message(self):
        busy = mock.Mock(status_code=503, text="high demand", headers={})
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), \
             mock.patch("summarizer.llm._list_models", return_value=["gemini-3.8-flash", "gemini-3.5-flash"]), \
             mock.patch("summarizer.llm.requests.post", return_value=busy), mock.patch("summarizer.llm.time.sleep"):
            with self.assertRaises(llm.LLMError) as cm:
                llm.complete("s", [{"role": "user", "content": "x"}])
        self.assertIn("overloaded", str(cm.exception))


class TestHTTP(Base):
    def setUp(self):
        import app as appmod
        self.appmod = appmod
        self.client = appmod.app.test_client()
        self._orig = store.DATA_DIR
        store.DATA_DIR = Path(self.tmp.name) / "data"

    def tearDown(self):
        store.DATA_DIR = self._orig

    def _upload(self):
        with open(self.pdf, "rb") as f:
            return self.client.post("/api/upload", data={"file": (io.BytesIO(f.read()), "paper.pdf"), "ocr": "off"},
                                    content_type="multipart/form-data")

    def test_full_flow(self):
        r = self._upload()
        self.assertEqual(r.status_code, 200, r.get_data(as_text=True))
        meta = r.get_json()
        self.assertEqual(meta["n_pages"], 3)
        did = meta["doc_id"]
        self.assertEqual(self.client.get(f"/api/docs/{did}/pdf").mimetype, "application/pdf")
        self.assertIn("Experiments", self.client.get(f"/api/docs/{did}/pages/2").get_json()["text"])
        s = self.client.post("/api/summarize", json={"doc_id": did, "mode": "technical", "length": "long"})
        self.assertEqual(s.status_code, 200)
        self.assertEqual(len(s.get_json()["sections"]), 5)
        c = self.client.post("/api/chat", json={"doc_id": did, "question": "What does Table 2 show?"})
        self.assertEqual(c.status_code, 200)
        self.assertIn(2, c.get_json()["context_pages"])
        self.assertEqual(self.client.delete(f"/api/docs/{did}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/docs/{did}").status_code, 404)

    def test_rejects_non_pdf_and_bad_ids(self):
        r = self.client.post("/api/upload", data={"file": (io.BytesIO(b"hello"), "x.pdf")},
                             content_type="multipart/form-data")
        self.assertEqual(r.status_code, 400)
        self.assertEqual(self.client.get("/api/docs/../../etc/passwd").status_code, 404)
        self.assertEqual(self.client.post("/api/chat", json={"doc_id": "zz", "question": "x"}).status_code, 404)

    def test_index_served(self):
        self.assertEqual(self.client.get("/").status_code, 200)


if __name__ == "__main__":
    unittest.main()
