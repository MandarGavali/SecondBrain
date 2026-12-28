"use strict";

// SecondBrain UI: sidebar of chats + centered composer. Vanilla JS, no build step.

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
  threads: store.get("sb.threads", []),   // [{ id, title, turns: [{ q, r?, error? }] }]
  activeId: store.get("sb.active", null),
  userId: store.get("sb.userId", "me"),
  busy: false,
};
const save = () => { store.set("sb.threads", state.threads); store.set("sb.active", state.activeId); };
const active = () => state.threads.find((t) => t.id === state.activeId);

const app = $("#app");
const messages = $("#messages");
const input = $("#input");
const scroller = $("#scroll");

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

function metaLine(r) {
  const bits = [];
  if (r.confidence && r.confidence !== "N/A" && r.confidence !== "Unverified") bits.push(`${r.confidence} confidence`);
  if (r.abstained) bits.push("passed on for review");
  const n = r.sources?.length || 0;
  const label = [...bits, n ? `${n} source${n > 1 ? "s" : ""}` : ""].filter(Boolean).join(" · ");
  if (!label) return "";
  if (!n) return `<div class="meta">${esc(label)}</div>`;
  const items = r.sources.map((s) => {
    const where = s.page == null ? "Memory" : `<b>${esc(prettyDoc(s.document))}</b>, p.${esc(s.page)}`;
    const open = s.doc_id
      ? ` <a href="/documents/${encodeURIComponent(s.doc_id)}/pages/${encodeURIComponent(s.page)}" target="_blank" data-cite>Open page</a>` : "";
    return `<li>${where}${open}${s.snippet ? `<br>${esc(s.snippet)}` : ""}</li>`;
  }).join("");
  return `<details class="meta"><summary>${esc(label)}</summary><ul>${items}</ul></details>`;
}

function botHtml(turn) {
  if (turn.error) return `<div class="text">${esc(turn.error)}</div>`;
  return `<div class="text">${markdown(turn.r?.answer)}</div>${turn.r ? metaLine(turn.r) : ""}`;
}

function addMsg(cls, html) {
  const m = document.createElement("div");
  m.className = `msg ${cls}`;
  m.innerHTML = html;
  messages.append(m);
  scroller.scrollTop = scroller.scrollHeight;
  return m;
}

function renderChat() {
  const t = active();
  messages.innerHTML = "";
  app.classList.toggle("empty", !t || !t.turns.length);
  if (!t) return;
  for (const turn of t.turns) {
    addMsg("user", `<div class="text">${esc(turn.q)}</div>`);
    addMsg(`bot${turn.error ? " error" : ""}`, botHtml(turn));
  }
}

function renderSidebar() {
  const list = $("#chats");
  list.innerHTML = "";
  if (!state.threads.length) { list.innerHTML = `<li class="none">No chats yet</li>`; return; }
  for (const t of state.threads) {
    const li = document.createElement("li");
    li.className = t.id === state.activeId ? "active" : "";
    li.innerHTML = `<span>${esc(t.title)}</span><button class="del" title="Delete chat" aria-label="Delete chat"><svg viewBox="0 0 24 24"><path d="M3 6h18M8 6V4h8v2M6 6l1 15h10l1-15"/></svg></button>`;
    li.addEventListener("click", () => { state.activeId = t.id; save(); closeMobileMenu(); render(); });
    li.querySelector(".del").addEventListener("click", (e) => {
      e.stopPropagation();
      state.threads = state.threads.filter((x) => x.id !== t.id);
      if (state.activeId === t.id) state.activeId = null;
      save();
      render();
    });
    list.append(li);
  }
}

function render() { renderSidebar(); renderChat(); input.focus(); }

// ---------- chat ----------
async function send(text) {
  const query = text.trim();
  if (!query || state.busy) return;
  state.busy = true;
  $("#send").disabled = true;
  input.value = "";
  autosize();

  let t = active();
  if (!t) {
    t = { id: newThreadId(), title: query.length > 40 ? `${query.slice(0, 38)}…` : query, turns: [] };
    state.threads.unshift(t);
    state.activeId = t.id;
  }
  const turn = { q: query };
  t.turns.push(turn);
  save();
  renderSidebar();
  app.classList.remove("empty");
  addMsg("user", `<div class="text">${esc(query)}</div>`);
  const pending = addMsg("bot pending", `<div class="text">Thinking…</div>`);

  try {
    turn.r = await api("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, thread_id: t.id, user_id: state.userId }),
    });
  } catch (e) {
    turn.error = e.message;
  }
  save();
  if (active() === t) {
    pending.className = `msg bot${turn.error ? " error" : ""}`;
    pending.innerHTML = botHtml(turn);
    scroller.scrollTop = scroller.scrollHeight;
  }
  state.busy = false;
  $("#send").disabled = !input.value.trim();
  input.focus();
}

function autosize() {
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
}

$("#composer").addEventListener("submit", (e) => { e.preventDefault(); send(input.value); });
input.addEventListener("input", () => { autosize(); $("#send").disabled = state.busy || !input.value.trim(); });
input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(input.value); }
});
$("#chips").addEventListener("click", (e) => {
  const b = e.target.closest("[data-q]");
  if (b) send(b.dataset.q);
});

$("#newBtn").addEventListener("click", () => {
  const t = active();
  if (t?.turns.some((x) => x.r)) {  // the chat is over: long-term memory is reviewed in the background
    fetch(`/sessions/${t.id}/end?user_id=${encodeURIComponent(state.userId)}`, { method: "POST" }).catch(() => {});
  }
  state.activeId = null;
  save();
  closeMobileMenu();
  render();
});

// Citation viewer: show the cited page in a dialog instead of raw JSON.
messages.addEventListener("click", async (e) => {
  const link = e.target.closest("[data-cite]");
  if (!link) return;
  e.preventDefault();
  try {
    const page = await api(link.getAttribute("href"));
    const box = document.createElement("dialog");
    box.className = "cite";
    box.innerHTML = `<h2>${esc(prettyDoc(page.document))}, p.${esc(page.page)}</h2>
      ${page.passages.map((p) => `<p>${esc(p)}</p>`).join("")}<form method="dialog"><button>Close</button></form>`;
    box.addEventListener("close", () => box.remove());
    document.body.append(box);
    box.showModal();
  } catch (err) { toast(err.message); }
});

// ---------- sidebar chrome ----------
const isMobile = () => matchMedia("(max-width: 760px)").matches;
function closeMobileMenu() { app.classList.remove("open"); }
$("#menuBtn").addEventListener("click", () => {
  if (isMobile()) app.classList.toggle("open"); else app.classList.toggle("collapsed");
});
$("#scrim").addEventListener("click", closeMobileMenu);

// ---------- documents ----------
$("#uploadBtn").addEventListener("click", () => $("#file").click());
$("#file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  e.target.value = "";
  if (!file) return;
  if (!/\.(pdf|docx|txt)$/i.test(file.name)) { toast("Only PDF, DOCX and TXT files are supported."); return; }
  if (file.size > 20 * 1024 * 1024) { toast("The file is larger than 20 MB."); return; }
  toast(`Indexing ${file.name}…`);
  const form = new FormData();
  form.append("file", file);
  try {
    let r = await api("/upload", { method: "POST", body: form });
    while (!["Indexed", "Rejected", "Deprecated"].includes(r.status)) {  // queued: follow the document's state
      toast(`${file.name}: ${r.status.toLowerCase()}…`);
      await new Promise((done) => setTimeout(done, 1500));
      r = await api(`/documents/${r.doc_id}`);
    }
    if (r.status === "Rejected") throw new Error(`${file.name}: ${r.error || "rejected"}`);
    toast(r?.chunks_indexed != null ? `Indexed ${file.name} (${r.chunks_indexed} chunks)` : `Indexed ${file.name}`);
    if (!$("#docs").hidden) loadDocs();
  } catch (err) {
    toast(err.message);
  }
});

async function loadDocs() {
  const box = $("#docs");
  box.textContent = "Loading…";
  try {
    const { documents } = await api("/documents");
    box.innerHTML = documents?.length ? documents.map((d) => `<div>${esc(prettyDoc(d.name))}${d.status === "Indexed" ? "" : ` (${esc(d.status.toLowerCase())})`}</div>`).join("") : "No documents yet.";
  } catch (err) {
    box.textContent = err.message;
  }
}
$("#docsBtn").addEventListener("click", () => {
  const box = $("#docs");
  box.hidden = !box.hidden;
  $("#docsBtn").setAttribute("aria-expanded", String(!box.hidden));
  if (!box.hidden) loadDocs();
});

render();
