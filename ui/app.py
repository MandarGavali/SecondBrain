"""Streamlit interface: chat with citations, document upload, review queue, memory.

Run:  streamlit run ui/app.py      (the API must be running; set API_URL if it is not on port 8000 of this computer)
"""
import os
import time
import uuid

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
DONE = {"Indexed", "Rejected", "Deprecated"}


def api(method: str, path: str, **kwargs):
    """Call the REST API; show the reason and return None if it fails."""
    try:
        r = httpx.request(method, API_URL + path, timeout=300, **kwargs)
    except httpx.HTTPError:
        st.error(f"The API at {API_URL} is not reachable. Start it and try again.")
        return None
    try:
        body = r.json()
    except ValueError:
        body = {}
    if r.is_error:
        detail = body.get("detail") or (body.get("error") or {}).get("message") or f"Request failed ({r.status_code})"
        st.error(detail if isinstance(detail, str) else "; ".join(d.get("msg", "") for d in detail))
        return None
    return body


@st.dialog("Source", width="large")
def show_source(source: dict):
    st.markdown(f"**{source['document']}**, page {source['page']}")
    page = api("GET", f"/documents/{source['doc_id']}/pages/{source['page']}")
    for text in (page or {}).get("passages", []):
        st.markdown("---")
        st.text(text)


def show_reply(reply: dict, key: str):
    st.markdown(reply["content"])
    if reply.get("abstained"):
        st.warning("Not confident enough to answer. This question was passed on for review.")
    elif reply.get("confidence") in ("High", "Medium", "Low"):
        st.caption(f"{reply['confidence']} confidence")
    for i, s in enumerate(reply.get("sources") or []):
        if s.get("doc_id"):
            if st.button(f"{s['document']}, p. {s['page']}", key=f"{key}-{i}", icon=":material/description:"):
                show_source(s)
        else:
            st.caption(f"From memory: {s['snippet']}")


def end_chat():
    if st.session_state.messages:
        api("POST", f"/sessions/{st.session_state.session_id}/end", params={"user_id": st.session_state.user_id})
    st.session_state.session_id = f"ui_{uuid.uuid4().hex[:12]}"
    st.session_state.messages = []


def chat_page():
    st.title("Ask your documents")
    with st.sidebar:
        if st.button("New chat", icon=":material/add:", width="stretch",
                     help="Ends this chat. Lasting facts from it are saved to memory in the background."):
            end_chat()
            st.rerun()
        history = api("GET", "/sessions", params={"user_id": st.session_state.user_id}) or {}
        for s in history.get("sessions", [])[:15]:
            if st.button(s["title"], key=s["session_id"], type="tertiary"):
                full = api("GET", f"/sessions/{s['session_id']}")
                if full:
                    st.session_state.session_id, st.session_state.messages = s["session_id"], full["messages"]
                    st.rerun()

    if not st.session_state.messages:
        st.write("Upload documents on the Documents page, then ask a question in plain language. "
                 "Answers cite the document and page.")
    for i, m in enumerate(st.session_state.messages):
        with st.chat_message(m["role"]):
            if m["role"] == "assistant":
                show_reply(m, f"m{i}")
            else:
                st.markdown(m["content"])

    question = st.chat_input("Ask a question", max_chars=1000)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Searching the documents"):
            r = api("POST", "/chat", json={"query": question, "thread_id": st.session_state.session_id,
                                           "user_id": st.session_state.user_id})
        if r:
            st.session_state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": r["answer"], "confidence": r["confidence"],
                 "abstained": r["abstained"], "sources": r["sources"]}]
            st.rerun()


def documents_page():
    st.title("Documents")
    files = st.file_uploader("Add PDF, DOCX or TXT files (up to 20 MB and 300 pages each)",
                             type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if files and st.button("Upload", type="primary"):
        for f in files:
            with st.status(f"{f.name}: uploading") as box:
                r = api("POST", "/upload", files={"file": (f.name, f.getvalue())})
                state = (r or {}).get("status", "Rejected")
                deadline = time.time() + 600
                while r and state not in DONE and time.time() < deadline:
                    box.update(label=f"{f.name}: {state.lower()}")
                    time.sleep(1.5)
                    r = api("GET", f"/documents/{r['doc_id']}")
                    state = (r or {}).get("status", "Rejected")
                if r and r.get("error"):
                    st.write(r["error"])
                box.update(label=f"{f.name}: {state.lower()}", state="complete" if state == "Indexed" else "error")

    rows = (api("GET", "/documents") or {}).get("documents", [])
    if not rows:
        st.info("No documents yet.")
        return
    st.dataframe([{"Name": d["name"], "Type": d["type"], "Pages": d["pages"], "Status": d["status"],
                   "Passages": d.get("chunks_indexed"), "Flagged": (d.get("quality") or {}).get("flagged"),
                   "Uploaded": d["upload_time"][:16].replace("T", " "), "Note": d.get("error") or ""}
                  for d in rows], hide_index=True, width="stretch")
    active = {f"{d['name']} ({d['doc_id']})": d["doc_id"] for d in rows if d["status"] == "Indexed"}
    if active:
        with st.expander("Remove a document from search"):
            choice = st.selectbox("Document", list(active))
            if st.button("Remove from search"):
                if api("DELETE", f"/documents/{active[choice]}"):
                    st.rerun()


def review_page():
    st.title("Review")
    questions = (api("GET", "/review/escalations") or {}).get("escalations", [])
    st.subheader(f"Questions without a reliable answer ({len(questions)})")
    for q in questions:
        with st.container(border=True):
            st.markdown(q["query"])
            st.caption(f"{q['created_at'][:16].replace('T', ' ')} · {q['reason'] or 'low confidence'}")
            answer = st.text_area("Answer or note", key=f"a-{q['escalation_id']}")
            if st.button("Mark as resolved", key=q["escalation_id"], disabled=not answer.strip()):
                if api("POST", f"/review/escalations/{q['escalation_id']}/resolve", json={"answer": answer}):
                    st.rerun()

    chunks = (api("GET", "/review/chunks") or {}).get("chunks", [])
    st.subheader(f"Passages the quality check flagged ({len(chunks)})")
    for c in chunks[:30]:
        with st.container(border=True):
            st.caption(f"{c['document']}, page {c['page']} · quality {c['quality_score']}")
            st.text(c["text"])
            left, right = st.columns(2)
            for col, label, decision in ((left, "Add to search", "approve"), (right, "Keep out", "reject")):
                if col.button(label, key=f"{decision}-{c['flag_id']}", width="stretch"):
                    if api("POST", f"/review/chunks/{c['flag_id']}/{decision}"):
                        st.rerun()

    summary = api("GET", "/logs/summary")
    if summary and summary["questions"]:
        st.subheader("Usage")
        cols = st.columns(4)
        cols[0].metric("Questions", summary["questions"])
        cols[1].metric("Median time", f"{(summary['latency_p50_ms'] or 0) / 1000:.1f} s")
        cols[2].metric("95th percentile", f"{(summary['latency_p95_ms'] or 0) / 1000:.1f} s")
        cols[3].metric("Tokens per question", summary["mean_tokens"])


def memory_page():
    st.title("Memory")
    user = st.session_state.user_id
    with st.form("add", clear_on_submit=True):
        text = st.text_input("Something to remember about you")
        if st.form_submit_button("Remember") and text.strip():
            if api("POST", "/memories", json={"text": text, "user_id": user}):
                st.toast("Saved")
    for m in (api("GET", "/memories", params={"user_id": user}) or {}).get("results", []):
        left, right = st.columns([6, 1])
        left.write(m["memory"])
        if right.button("Forget", key=m["id"]):
            if api("DELETE", f"/memories/{m['id']}"):
                st.rerun()
    old = (api("GET", "/memories/history", params={"user_id": user}) or {}).get("history", [])
    if old:
        st.subheader("Outdated facts")
        st.dataframe([{"Old": h["old_text"], "Replaced by": h["new_text"], "On": h["deprecated_at"][:10]}
                      for h in old], hide_index=True, width="stretch")


st.set_page_config(page_title="Agentic Knowledge Navigator", page_icon=":material/explore:")
st.session_state.setdefault("user_id", "me")
st.session_state.setdefault("session_id", f"ui_{uuid.uuid4().hex[:12]}")
st.session_state.setdefault("messages", [])
page = st.navigation([
    st.Page(chat_page, title="Chat", icon=":material/chat:", default=True),
    st.Page(documents_page, title="Documents", icon=":material/folder:"),
    st.Page(review_page, title="Review", icon=":material/fact_check:"),
    st.Page(memory_page, title="Memory", icon=":material/psychology:"),
])
with st.sidebar:
    st.text_input("Your name", key="user_id")
page.run()
