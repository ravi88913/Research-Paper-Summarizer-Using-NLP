"use strict";

const SECTIONS = [
  ["problem", "Research problem and objective"],
  ["methodology", "Proposed methodology"],
  ["experiments", "Dataset and experiments"],
  ["results", "Key results and contributions"],
  ["limitations", "Limitations and future work"],
];
const SUGGESTIONS = [
  "What problem does this paper solve?",
  "Why did the authors choose their method?",
  "What datasets were used?",
  "What are the main limitations?",
];

const $ = (id) => document.getElementById(id);
const state = { doc: null, mode: "detailed", length: "medium", history: [], lastMarkdown: "", busy: false };

// ---------- helpers ----------
function toast(msg, ok) {
  const t = $("toast");
  t.textContent = msg;
  t.style.background = ok ? "#067647" : "#b42318";
  t.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => (t.hidden = true), 6000);
}
async function api(path, opts, timeoutMs = 0) {
  let r;
  const ctl = timeoutMs ? new AbortController() : null;
  const timer = ctl ? setTimeout(() => ctl.abort(), timeoutMs) : null;
  try {
    r = await fetch(path, ctl ? { ...opts, signal: ctl.signal } : opts);
  } catch (e) {
    if (e.name === "AbortError") {
      throw new Error("No answer after " + Math.round(timeoutMs / 1000) + " s. Look at the terminal running the app for [gemini] lines, or run: python check_gemini.py");
    }
    throw new Error("Cannot reach the app. Is `python app.py` still running?");
  } finally {
    if (timer) clearTimeout(timer);
  }
  let data = {};
  try { data = await r.json(); } catch (_) {}
  if (!r.ok) throw new Error(data.error || `Request failed (${r.status})`);
  return data;
}
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// Markdown-lite -> HTML, with [p. N] turned into clickable page chips
function chips(html) {
  return html.replace(/\[(?:pp?\.?)\s*([\d,\s\u2013\-and]+)\]/gi, (m, list) => {
    const nums = [...new Set((list.match(/\d+/g) || []).map(Number))];
    return nums.map((n) => `<button class="chip" data-page="${n}">p. ${n}</button>`).join("");
  });
}
function inline(s) {
  return chips(esc(s).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/`(.+?)`/g, "<code>$1</code>"));
}
function md(text) {
  const out = [];
  let list = null;
  const close = () => { if (list) { out.push(`</${list}>`); list = null; } };
  for (const line of String(text).split("\n")) {
    const b = line.match(/^\s*[-*]\s+(.*)/), n = line.match(/^\s*\d+[.)]\s+(.*)/);
    if (b) { if (list !== "ul") { close(); out.push("<ul>"); list = "ul"; } out.push(`<li>${inline(b[1])}</li>`); }
    else if (n) { if (list !== "ol") { close(); out.push("<ol>"); list = "ol"; } out.push(`<li>${inline(n[1])}</li>`); }
    else if (line.trim()) { close(); out.push(`<p>${inline(line)}</p>`); }
    else close();
  }
  close();
  return out.join("");
}

// ---------- viewer ----------
function showPage(n) {
  if (!state.doc) return;
  n = Math.max(1, Math.min(state.doc.n_pages, n));
  $("pdfFrame").src = `/api/docs/${state.doc.doc_id}/pdf#page=${n}&view=FitH`;
  loadPageText(n);
}
async function loadPageText(n) {
  try {
    const p = await api(`/api/docs/${state.doc.doc_id}/pages/${n}`);
    $("pageInfo").textContent = `Page ${n} - extracted via ${p.method === "ocr" ? "OCR" : "text layer"}`;
    $("pageText").textContent = p.text + (p.tables.length ? "\n\n[Tables]\n" + p.tables.join("\n\n") : "");
  } catch (e) { $("pageText").textContent = e.message; }
}
document.addEventListener("click", (e) => {
  const c = e.target.closest(".chip");
  if (c) showPage(Number(c.dataset.page));
});

// ---------- tabs ----------
document.querySelectorAll("[data-tab]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("[data-tab]").forEach((x) => x.classList.toggle("active", x === b));
  $("tab-summary").hidden = b.dataset.tab !== "summary";
  $("tab-chat").hidden = b.dataset.tab !== "chat";
}));
document.querySelectorAll("[data-vtab]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll("[data-vtab]").forEach((x) => x.classList.toggle("active", x === b));
  $("v-pdf").hidden = b.dataset.vtab !== "pdf";
  $("v-text").hidden = b.dataset.vtab !== "text";
}));

// ---------- segmented controls ----------
function seg(id, key) {
  $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    state[key] = b.dataset.v;
    [...$(id).children].forEach((x) => x.classList.toggle("on", x === b));
  });
}
seg("modeSeg", "mode");
seg("lenSeg", "length");
$("secChecks").innerHTML = SECTIONS.map(([k, t]) => `<label><input type="checkbox" value="${k}" checked> ${esc(t)}</label>`).join("");

// ---------- upload ----------
const drop = $("drop");
drop.addEventListener("click", () => $("file").click());
drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") $("file").click(); });
["dragover", "dragenter"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) upload(e.dataTransfer.files[0]); });
$("file").addEventListener("change", (e) => { if (e.target.files[0]) upload(e.target.files[0]); });

async function upload(file) {
  $("uploadMsg").innerHTML = `<span class="spinner"></span>Reading ${esc(file.name)} (scanned pages are OCR'd, which can take a while)...`;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("ocr", $("forceOcr").checked ? "force" : "auto");
  try {
    const meta = await api("/api/upload", { method: "POST", body: fd });
    setDoc(meta);
    $("uploadMsg").textContent = "";
    (meta.warnings || []).forEach(toast);
  } catch (e) {
    $("uploadMsg").textContent = "";
    toast(e.message);
  }
}

function setDoc(meta) {
  state.doc = meta;
  state.history = [];
  $("chatLog").innerHTML = "";
  $("docInfo").hidden = false;
  $("docTitle").textContent = meta.title || meta.filename || "Untitled paper";
  $("docAuthors").textContent = meta.authors.length ? meta.authors.join(", ") : "Authors not detected";
  const ocrN = meta.scanned_pages.length;
  $("docStats").textContent = `${meta.n_pages} pages` + (ocrN ? ` - ${ocrN} read with OCR` : "") +
    (meta.metadata_source === "llm" ? " - metadata refined by AI" : "");
  $("docAbstract").textContent = meta.abstract || "Abstract not detected.";
  $("outline").innerHTML = meta.headings.map((h) =>
    `<li style="padding-left:${(h.level - 1) * 12}px" data-page="${h.page}"><span>${esc(h.text)}</span><span class="pg">p. ${h.page}</span></li>`).join("")
    || '<li class="muted">No headings detected</li>';
  $("outline").onclick = (e) => { const li = e.target.closest("li[data-page]"); if (li) showPage(Number(li.dataset.page)); };
  $("genBtn").disabled = false;
  $("q").disabled = false;
  $("sendBtn").disabled = false;
  $("summaryOut").innerHTML = '<p class="muted">Ready. Choose a style and length, then click "Generate summary".</p>';
  $("sumActions").hidden = true;
  $("suggest").innerHTML = SUGGESTIONS.map((s) => `<button>${esc(s)}</button>`).join("");
  $("status").textContent = meta.llm_enabled ? "AI on" : "Demo mode (no API key)";
  showPage(1);
}

// ---------- summary ----------
$("genBtn").addEventListener("click", generate);
async function generate() {
  if (!state.doc || state.busy) return;
  const sections = [...document.querySelectorAll("#secChecks input:checked")].map((i) => i.value);
  if (!sections.length) return toast("Select at least one section.");
  state.busy = true;
  $("genBtn").disabled = true;
  $("sumActions").hidden = true;
  const t0 = Date.now();
  const tick = () => {
    $("summaryOut").innerHTML = `<p><span class="spinner"></span>Summarizing... ${Math.round((Date.now() - t0) / 1000)} s ` +
      '<span class="muted small">(usually 10-40 s; stops after about 3 minutes)</span></p>';
  };
  tick();
  const iv = setInterval(tick, 1000);
  try {
    const r = await api("/api/summarize", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_id: state.doc.doc_id, mode: state.mode, length: state.length, sections }),
    }, 200000);
    clearInterval(iv);
    renderSummary(r);
  } catch (e) {
    clearInterval(iv);
    $("summaryOut").innerHTML = `<p class="muted">Summary failed: ${esc(e.message)}</p>`;
    toast(e.message);
  } finally {
    clearInterval(iv);
    state.busy = false;
    $("genBtn").disabled = false;
  }
}
function renderSummary(r) {
  let html = "";
  let mdOut = `# ${r.title || state.doc.title || "Paper summary"}\n\n*Style: ${r.mode}, length: ${r.length}*\n\n`;
  if (r.demo) html += '<div class="banner">Demo mode: extractive summary only. Set GEMINI_API_KEY for AI summaries.</div>';
  if (r.tldr) { html += `<div class="tldr"><strong>TL;DR</strong> ${inline(r.tldr)}</div>`; mdOut += `**TL;DR:** ${r.tldr}\n\n`; }
  for (const s of r.sections) {
    html += `<div class="card"><h3>${esc(s.title)}</h3>${md(s.content)}</div>`;
    mdOut += `## ${s.title}\n\n${s.content}\n\n`;
  }
  if (r.key_terms && r.key_terms.length) {
    html += '<div class="card"><h3>Key terms</h3><ul>' +
      r.key_terms.map((t) => `<li><strong>${esc(t.term)}</strong>: ${esc(t.meaning)}</li>`).join("") + "</ul></div>";
    mdOut += "## Key terms\n\n" + r.key_terms.map((t) => `- **${t.term}**: ${t.meaning}`).join("\n") + "\n";
  }
  $("summaryOut").innerHTML = html;
  state.lastMarkdown = mdOut;
  $("sumActions").hidden = false;
}
$("copyBtn").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(state.lastMarkdown); toast("Copied.", true); } catch (_) { toast("Copy failed."); }
});
$("dlBtn").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([state.lastMarkdown], { type: "text/markdown" }));
  a.download = ((state.doc.title || "summary").replace(/[^\w\- ]+/g, "").trim().slice(0, 60) || "summary") + ".md";
  a.click();
  URL.revokeObjectURL(a.href);
});

// ---------- chat ----------
$("sendBtn").addEventListener("click", send);
$("q").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });
$("suggest").addEventListener("click", (e) => { const b = e.target.closest("button"); if (b) { $("q").value = b.textContent; send(); } });

function addMsg(role, html) {
  const d = document.createElement("div");
  d.className = "msg " + (role === "user" ? "user" : "bot");
  d.innerHTML = html;
  $("chatLog").appendChild(d);
  $("chatLog").scrollTop = $("chatLog").scrollHeight;
  return d;
}
async function send() {
  const q = $("q").value.trim();
  if (!q || !state.doc || state.busy) return;
  $("q").value = "";
  state.busy = true;
  $("suggest").innerHTML = "";
  addMsg("user", esc(q));
  const wait = addMsg("bot", '<span class="spinner"></span>Thinking...');
  try {
    const r = await api("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_id: state.doc.doc_id, question: q, history: state.history, mode: state.mode }),
    }, 200000);
    let html = md(r.answer);
    if (r.sources && r.sources.length) {
      html += `<div class="src">Pages: ${r.sources.map((n) => `<button class="chip" data-page="${n}">p. ${n}</button>`).join(" ")}</div>`;
    }
    wait.innerHTML = html;
    state.history.push({ role: "user", content: q }, { role: "assistant", content: r.answer });
    if (r.sources && r.sources[0]) showPage(r.sources[0]);
  } catch (e) {
    wait.remove();
    toast(e.message);
  } finally {
    state.busy = false;
    $("chatLog").scrollTop = $("chatLog").scrollHeight;
  }
}

// ---------- boot ----------
api("/api/health").then((h) => {
  $("status").textContent = h.llm ? `AI on (${h.model})` : "Demo mode (no API key)";
  if (!h.ocr) $("uploadMsg").textContent = "Note: Tesseract OCR not found - scanned PDFs will not be readable.";
}).catch(() => {});
