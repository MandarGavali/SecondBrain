import io
import threading
import time

import pytest
from fastapi.testclient import TestClient

from files import LEAVE, LIBRARY, docx, pdf
from secondbrain.core.exceptions import GeminiError
from secondbrain.main import app
from secondbrain.queues import jobs


@pytest.fixture
def client(monkeypatch, tmp_path, qdrant):
    monkeypatch.setattr(jobs, "TMP_DIR", tmp_path / "tmp")
    return TestClient(app)


def upload(client, data, name):
    return client.post("/upload", files={"file": (name, io.BytesIO(data))})


def test_tc01_upload_list_view_and_remove(client):
    r = upload(client, pdf([LEAVE * 2, LIBRARY * 2] * 5), "handbook.pdf")
    assert r.status_code == 200 and r.json()["status"] == "Indexed"
    doc_id = r.json()["doc_id"]
    assert client.get("/documents").json()["documents"][0]["pages"] == 10
    page = client.get(f"/documents/{doc_id}/pages/2").json()
    assert page["document"] == "handbook.pdf" and "library" in page["passages"][0]
    assert client.get(f"/documents/{doc_id}/pages/99").status_code == 404
    assert client.delete(f"/documents/{doc_id}").json()["changed"] is True
    assert client.get(f"/documents/{doc_id}").json()["status"] == "Deprecated"


def test_tc02_bad_files_get_a_reason(client):
    for data, name in ((b"", "a.pdf"), (b"junk", "a.pdf"), (b"x", "a.png")):
        r = upload(client, data, name)
        assert r.status_code == 400 and r.json()["detail"]
    r = upload(client, docx([" "]), "blank.docx")
    assert r.status_code == 400 and "No readable text" in r.json()["detail"]


def test_review_endpoints(client):
    upload(client, (LEAVE * 2 + "\fThe hostel gate closes at 10 pm.").encode(), "rules.txt")
    flag = client.get("/review/chunks").json()["chunks"][0]
    assert client.post(f"/review/chunks/{flag['flag_id']}/maybe").status_code == 400
    assert client.post(f"/review/chunks/{flag['flag_id']}/approve").json()["status"] == "approved"
    assert client.get("/review/chunks").json()["chunks"] == []


def test_chat_errors_are_clear(client, monkeypatch):
    from secondbrain.api import chat

    assert client.post("/chat", json={"query": " ", "thread_id": 1}).status_code == 400
    assert client.post("/chat", json={"query": "x" * 1001, "thread_id": 1}).status_code == 400

    def fail(*a, **kw):
        raise GeminiError("RESOURCE_EXHAUSTED: the Gemini API quota is used up. Please try again later.")

    monkeypatch.setattr(chat, "run_turn", fail)
    r = client.post("/chat", json={"query": "hello", "thread_id": 1})
    assert r.status_code == 503 and r.json()["detail"] == "The Gemini API quota is used up. Please try again later."


def test_sessions_and_escalations(client, db):
    from secondbrain.documents import review
    from secondbrain.storage import sessions

    sessions.record_turn("s1", "asha", "Leave days?", {"answer": "20", "confidence": "High", "sources": []})
    assert client.get("/sessions", params={"user_id": "asha"}).json()["sessions"][0]["title"] == "Leave days?"
    assert client.get("/sessions/s1").json()["messages"][1]["content"] == "20"
    assert client.get("/sessions/none").status_code == 404
    eid = review.escalate("s1", "asha", "CEO phone?", 0.2, "not found")
    assert client.get("/review/escalations").json()["escalations"][0]["escalation_id"] == eid
    assert client.post(f"/review/escalations/{eid}/resolve", json={"answer": "Ask HR"}).status_code == 200
    assert client.post(f"/review/escalations/{eid}/resolve", json={"answer": "Ask HR"}).status_code == 404


def test_twenty_concurrent_users(client, monkeypatch):
    """SRS 6.4.3: requests of 20 users overlap instead of waiting for each other."""
    from secondbrain.api import chat

    def slow_turn(query, thread_id, user_id):
        time.sleep(0.5)
        return {"answer": thread_id, "confidence": "High", "metrics": {}}

    monkeypatch.setattr(chat, "run_turn", slow_turn)
    out = []
    threads = [threading.Thread(target=lambda i=i: out.append(
        client.post("/chat", json={"query": "q", "thread_id": f"u{i}"}).json()["answer"])) for i in range(20)]
    start = time.perf_counter()
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(out) == sorted(f"u{i}" for i in range(20)) and time.perf_counter() - start < 4
