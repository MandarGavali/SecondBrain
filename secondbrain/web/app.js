"use strict";

// Minimal SecondBrain UI: chat, upload, document list. Vanilla JS, no build step.

const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const prettyDoc = (n) => String(n || "").replace(/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}_/i, "");

const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* ignore */ } },
};

const newThreadId = () => Math.floor(100000 + Math.random() * 900000000);
const state = {
  threadId: store.get("sb.thread", null) || newThreadId(),
  userId: store.get("sb.userId", "me"),
  busy: false,
};
store.set("sb.thread", state.threadId);

const messages = $("#messages");
const input = $("#input");

function toast(text) {
  const t = $("#toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, 3500);
}

async function api(path, options) {
  const res = await fetch(path, options);
  let body = null;
  try { body = await res.json(); } catch { /* not json */ }
  if (!res.ok) {
    const d = body?.detail ?? body?.error?.message;
    throw new Error(Array.isArray(d) ? d.map((x) => x.msg).join("; ")
      : d || (res.status === 503 ? "The model is temporarily unavailable. Try again later." : `Request failed (${res.status})`));
  }
  return body;
}

// ---------- rendering ----------
const inline = (s) => esc(s)
  .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
  .replace(/`([^`]+)`/g, "<code>$1</code>");

function markdown(text) {
  const out = [];
  let para = [], list = null, kind = "ul";
  const flushP = () => { if (para.length) { out.push(`<p>${para.map(inline).join("<br>")}</p>`); para = []; } };
  const flushL = () => { if (list) { out.push(`<${kind}>${list.map((i) => `<li>${inline(i)}</li>`).join("")}</${kind}>`); list = null; } };
  for (const raw of String(text || "").split("\n")) {
    const line = raw.trim();
    const b = line.match(/^[-*•]\s+(.*)$/), n = line.match(/^\d+[.)]\s+(.*)$/);
    if (!line) { flushP(); flushL(); }
    else if (b || n) {
      flushP();
      const k = n ? "ol" : "ul";
      if (list && kind !== k) flushL();
      kind = k;
      (list ??= []).push((b || n)[1]);
    } else { flushL(); para.push(line.replace(/^#{1,6}\s+/, "")); }
  }
  flushP(); flushL();
  return out.join("");
}

function add(cls, html) {
  $("#empty")?.remove();
  const m = document.createElement("div");
  m.className = `msg ${cls}`;
  m.innerHTML = html;
  messages.append(m);
  messages.scrollTop = messages.scrollHeight;
  return m;
}

function metaLine(r) {
  const bits = [];
  if (r.confidence && r.confidence !== "N/A" && r.confidence !== "Unverified") bits.push(`${r.confidence} confidence`);
  if (r.abstained) bits.push("not enough evidence");
  const n = r.sources?.length || 0;
  if (!n && !bits.length) return "";
  const label = [...bits, n ? `${n} source${n > 1 ? "s" : ""}` : ""].filter(Boolean).join(" · ");
  if (!n) return `<div class="meta">${esc(label)}</div>`;
  const items = r.sources.map((s) =>
    `<li><b>${esc(prettyDoc(s.document))}</b>, p.${esc(s.page ?? "?")}${s.snippet ? `<br>${esc(s.snippet)}` : ""}</li>`).join("");
  return `<details class="meta"><summary>${esc(label)}</summary><ul>${items}</ul></details>`;
}

// ---------- chat ----------
async function send(text) {
  const query = text.trim();
  if (!query || state.busy) return;
  state.busy = true;
  $("#send").disabled = true;
  input.value = "";
  autosize();

  add("user", `<div class="text">${esc(query)}</div>`);
  const pending = add("bot pending", `<div class="text">Thinking…</div>`);
  try {
    const r = await api("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, thread_id: state.threadId, user_id: state.userId }),
    });
    pending.className = "msg bot";
    pending.innerHTML = `<div class="text">${markdown(r.answer)}</div>${metaLine(r)}`;
  } catch (e) {
    pending.className = "msg bot error";
    pending.innerHTML = `<div class="text">${esc(e.message)}</div>`;
  } finally {
    state.busy = false;
    $("#send").disabled = false;
    messages.scrollTop = messages.scrollHeight;
    input.focus();
  }
}

function autosize() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
}

$("#composer").addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });
input.addEventListener("input", autosize);
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(input.value); }
});

$("#newBtn").addEventListener("click", () => {
  state.threadId = newThreadId();
  store.set("sb.thread", state.threadId);
  messages.innerHTML = `<p class="empty" id="empty">Ask anything about your documents.</p>`;
  input.focus();
});

// ---------- documents ----------
$("#uploadBtn").addEventListener("click", () => $("#file").click());
$("#file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  if (!/\.pdf$/i.test(file.name)) { toast("Only PDF files are supported."); return; }
  toast(`Indexing ${file.name}…`);
  const form = new FormData();
  form.append("file", file);
  try {
    const r = await api("/upload", { method: "POST", body: form });
    const n = r?.chunks_indexed ?? r?.result?.chunks_indexed;
    toast(n != null ? `Indexed ${file.name} (${n} chunks)` : `Indexed ${file.name}`);
  } catch (err) {
    toast(err.message);
  }
});

$("#docsBtn").addEventListener("click", async () => {
  const panel = $("#docsPanel");
  if (!panel.hidden) { panel.hidden = true; return; }
  panel.hidden = false;
  panel.innerHTML = `<div class="none">Loading…</div>`;
  try {
    const { documents } = await api("/documents");
    panel.innerHTML = documents?.length
      ? documents.map((d) => `<div>${esc(prettyDoc(d))}</div>`).join("")
      : `<div class="none">No documents yet.</div>`;
  } catch (err) {
    panel.innerHTML = `<div class="none">${esc(err.message)}</div>`;
  }
});
document.addEventListener("click", (e) => {
  if (!e.target.closest("#docsPanel, #docsBtn")) $("#docsPanel").hidden = true;
});

input.focus();
