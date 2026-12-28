import io

import pytest
from langchain_core.documents import Document

from secondbrain.config import settings
from secondbrain.core.exceptions import DocumentRejected
from secondbrain.documents import registry, review
from secondbrain.queues import jobs
from secondbrain.rag.loaders.document_loader import load_document, safe_name, validate_file
from secondbrain.rag.processors import cross_encoder
from secondbrain.rag.processors.chunker import chunk_documents, split_semantic
from secondbrain.rag.processors.quality_filter import screen_chunks
from secondbrain.rag.services.retrieval_service import retrieve_with_scores
from files import LEAVE, LIBRARY, docx, pdf


@pytest.fixture(autouse=True)
def tmp_uploads(monkeypatch, tmp_path):
    monkeypatch.setattr(jobs, "TMP_DIR", tmp_path / "tmp")
    return tmp_path / "tmp"


def submit(data: bytes, name: str) -> dict:
    return jobs.submit_file(io.BytesIO(data), name)


@pytest.mark.parametrize("name, data", [
    ("policy.pdf", pdf([LEAVE * 2, LIBRARY * 2])),
    ("policy.docx", docx([LEAVE * 2, LIBRARY * 2])),
    ("policy.txt", (LEAVE * 2 + "\f" + LIBRARY * 2).encode()),
], ids=["pdf", "docx", "txt"])
def test_every_format_is_indexed_with_its_page(qdrant, tmp_uploads, name, data):
    r = submit(data, name)
    assert r["status"] == "Indexed" and r["chunks_indexed"] >= 2
    doc, score = retrieve_with_scores("how many books may students borrow from the library", k=1)[0]
    assert "borrow four books" in doc.page_content and score > 0.3
    assert doc.metadata["page_label"] == "2" and doc.metadata["document_name"] == name
    assert doc.metadata["status"] == "active" and 0.5 <= doc.metadata["quality_score"] <= 1
    record = registry.get(r["doc_id"])
    assert record["pages"] == 2 and record["type"] == name.split(".")[1].upper()
    assert [h["status"] for h in record["history"]] == [
        "Uploaded", "Extracting", "Chunked", "Quality-checked", "Embedded", "Indexed"]
    assert list(tmp_uploads.iterdir()) == []  # the uploaded file is deleted after ingestion


@pytest.mark.parametrize("name, data, reason", [
    ("a.pdf", b"", "empty"),
    ("a.pdf", b"not a pdf at all", "corrupt"),
    ("a.pdf", b"%PDF-1.4 truncated", "corrupt"),
    ("a.docx", b"PK\x03\x04 broken", "corrupt"),
    ("a.txt", b"\x00\x01\x02\x03", "plain-text"),
    ("a.exe", b"MZ", "Only PDF, DOCX and TXT"),
    ("a.txt", b"x" * (1024 * 1024 + 1), "larger than 1 MB"),
], ids=["empty", "not-pdf", "truncated-pdf", "broken-docx", "binary-txt", "wrong-type", "too-big"])
def test_invalid_files_are_refused_and_leave_nothing_behind(monkeypatch, tmp_uploads, name, data, reason):
    monkeypatch.setenv("UPLOAD_MAX_MB", "1")
    with pytest.raises(DocumentRejected, match=reason):
        submit(data, name)
    assert registry.list_all() == [] and list(tmp_uploads.iterdir()) == []


def test_page_limit(monkeypatch, tmp_path):
    monkeypatch.setenv("UPLOAD_MAX_PAGES", "2")
    f = tmp_path / "long.pdf"
    f.write_bytes(pdf(["a", "b", "c"]))
    with pytest.raises(DocumentRejected, match="3 pages"):
        validate_file(f)


def test_document_without_text_is_rejected(qdrant, tmp_uploads):
    r = submit(pdf([""]), "scan.pdf")
    assert r["status"] == "Rejected" and "Scanned" in r["error"]
    assert registry.get(r["doc_id"])["status"] == "Rejected" and list(tmp_uploads.iterdir()) == []


def test_new_version_replaces_the_old_one_in_search(qdrant):
    old = submit((LEAVE * 2).encode(), "leave.txt")
    new = submit((LEAVE * 2).replace("twenty", "thirty").encode(), "leave.txt")
    assert new["replaced"] == [old["doc_id"]] and registry.get(old["doc_id"])["status"] == "Deprecated"
    found = retrieve_with_scores("days of paid annual leave", k=10)
    assert found and all("thirty" in d.page_content for d, _ in found)


def test_failed_ingestion_can_be_repeated(qdrant, monkeypatch, tmp_uploads):
    from secondbrain.rag import pipeline

    real = pipeline.upsert_chunks
    monkeypatch.setattr(pipeline, "upsert_chunks", lambda *a: (_ for _ in ()).throw(ConnectionError("down")))
    monkeypatch.setattr(jobs, "_retries_left", lambda: True)
    with pytest.raises(ConnectionError):
        submit((LEAVE * 2).encode(), "leave.txt")
    doc = registry.list_all()[0]
    path = next(tmp_uploads.rglob("upload.txt"))  # kept for the retry
    assert doc["status"] == "Uploaded" and "not available" in doc["error"]
    monkeypatch.setattr(pipeline, "upsert_chunks", real)
    for _ in range(2):  # running a job twice must not duplicate chunks
        path.parent.mkdir(exist_ok=True)
        path.write_text(LEAVE * 2)
        assert jobs.process_document(doc["doc_id"], str(path), "leave.txt")["status"] == "Indexed"
    n = registry.get(doc["doc_id"])["chunks_indexed"]
    assert qdrant.client().count(settings.documents_collection).count == n


def test_flagged_chunk_is_searchable_only_after_approval(qdrant):
    r = submit((LEAVE * 2 + "\fThe hostel gate closes at 10 pm.").encode(), "rules.txt")
    assert r["quality"]["flagged"] == 1
    flag = review.list_flagged()[0]
    assert "hostel" in flag["text"]
    assert all("hostel" not in d.page_content for d, _ in retrieve_with_scores("hostel gate", k=10))
    assert review.decide_flagged(flag["flag_id"], approve=True)["status"] == "approved"
    assert "hostel" in retrieve_with_scores("hostel gate closes", k=1)[0][0].page_content
    assert review.list_flagged() == [] and review.decide_flagged(flag["flag_id"], approve=True) is None


def test_flags_of_a_replaced_document_are_closed(qdrant):
    data = (LEAVE * 2 + "\fThe hostel gate closes at 10 pm.").encode()
    submit(data, "rules.txt")
    new = submit(data, "rules.txt")
    assert [f["doc_id"] for f in review.list_flagged()] == [new["doc_id"]]


def test_approving_a_chunk_revives_a_document_that_had_no_accepted_one(qdrant):
    r = submit(b"The hostel gate closes at 10 pm.", "short.txt")
    assert r["status"] == "Rejected" and "waiting for review" in r["error"]
    review.decide_flagged(review.list_flagged()[0]["flag_id"], approve=True)
    assert registry.get(r["doc_id"])["status"] == "Indexed" and retrieve_with_scores("hostel gate", k=1)


def _garble(text):
    return text.translate(str.maketrans({"e": "3", "a": "@"}))


@pytest.mark.parametrize("use_model", [False, True], ids=["text-only", "cross-encoder"])
def test_garbled_text_is_flagged(monkeypatch, use_model):
    monkeypatch.setattr(cross_encoder, "problem", lambda: None if use_model else "missing")
    monkeypatch.setattr(cross_encoder, "page_agreement", lambda items: [0.99] * len(items))  # it is part of its page
    garbled, good = Document(page_content=_garble(LIBRARY), metadata={"page_index": 0}), Document(page_content=LEAVE, metadata={"page_index": 0})
    kept, flagged, stats = screen_chunks([garbled, good], {0: garbled.page_content + LEAVE})
    assert kept == [good] and flagged == [garbled] and stats["reasons"] == {"garbled": 1}


def test_quality_score_follows_equation_12(monkeypatch):
    monkeypatch.setattr(cross_encoder, "problem", lambda: None)
    monkeypatch.setattr(cross_encoder, "page_agreement", lambda items: [0.9, 0.1])
    chunks = [Document(page_content=LEAVE, metadata={"page_index": 0}), Document(page_content=LIBRARY, metadata={"page_index": 0})]
    kept, flagged, _ = screen_chunks(chunks, {0: LEAVE})
    assert kept[0].metadata["quality_score"] == pytest.approx(0.7 * 0.9 + 0.3 * 1.0)
    assert flagged[0].metadata["quality_score"] == pytest.approx(0.7 * 0.1 + 0.3 * 1.0)


@pytest.mark.skipif(not cross_encoder.available(), reason="model files not downloaded")
def test_real_cross_encoder_tells_pages_apart():
    page = LEAVE + LIBRARY
    own, other = cross_encoder.page_agreement([(LIBRARY.strip(), page), (LIBRARY.strip(), LEAVE * 2)])
    assert own > 0.8 and other < 0.2


def test_running_headers_and_footers_are_removed(tmp_path):
    f = tmp_path / "h.pdf"
    body = ["Leave rules apply to staff.", "Library hours are long.", "Exams start in May.", "Fees are due in June.", "Hostel gates close."]
    f.write_bytes(pdf([f"DYP Policy Handbook 2025".ljust(90) + b.ljust(90) + f"Page {i} of 5" for i, b in enumerate(body, 1)]))
    assert [d.page_content for d in load_document(f)] == body


def test_semantic_chunks_break_at_the_topic_change():
    leave = [f"Annual leave rule {i} says employees request leave days in the leave portal." for i in range(6)]
    books = [f"Library rule {i} says students borrow library books at the library counter." for i in range(6)]
    parts = split_semantic(" ".join(leave + books), size=600, overlap=0)
    assert not any("Annual leave" in p and "Library rule" in p for p in parts)


def test_chunks_respect_size_and_overlap_and_lose_no_text(monkeypatch):
    sentences = [f"Sentence number {i} explains regulation {i * 7} of the handbook." for i in range(80)]
    page = Document(page_content=" ".join(sentences), metadata={"page_label": "4", "document_name": "h.pdf"})
    chunks = chunk_documents([page])
    assert all(len(c.page_content) <= 1000 for c in chunks) and all(c.metadata["page_label"] == "4" for c in chunks)
    joined = " ".join(c.page_content for c in chunks)
    assert all(s in joined for s in sentences)
    first, second = chunks[0].page_content, chunks[1].page_content
    assert second.split(". ")[0] in first  # contextual overlap


def test_short_last_sentence_is_not_lost():
    text = " ".join(f"Rule {i} of the examination handbook applies to every student." for i in range(17)) + " Fees: 500 INR."
    assert "500 INR" in " ".join(split_semantic(text, 1000, 200))


def test_docx_page_break_is_counted_once(tmp_path):
    f = tmp_path / "x.docx"
    f.write_bytes(docx(["one", "two", "three"]))
    assert [(d.metadata["page_label"], d.page_content) for d in load_document(f)] == [("1", "one"), ("2", "two"), ("3", "three")]


def test_docx_without_page_breaks_is_divided(tmp_path):
    f = tmp_path / "long.docx"
    from docx import Document as Docx

    d = Docx()
    for i in range(120):
        d.add_paragraph(f"Rule {i} of the handbook applies to every student and employee.")
    d.save(f)
    assert [d.metadata["page_label"] for d in load_document(f)] == ["1", "2", "3"]


def test_window_finds_the_chunk_across_line_breaks():
    page = "\n".join(f"Line {i} about topic {i}." for i in range(200))
    assert "Line 150 about" in cross_encoder._window("Line 150 about topic 150. Line 151 about topic 151. Line 152", page)


def test_safe_name():
    assert safe_name("../../etc/passwd.txt") == "passwd.txt"
    assert safe_name("C:\\x\\report?.pdf") == "report_.pdf"


def test_mcp_upload_stays_inside_the_allowed_folder(monkeypatch, tmp_path, qdrant):
    from secondbrain.agent.service import upload_document

    allowed = tmp_path / "in"
    allowed.mkdir()
    (allowed / "ok.txt").write_text(LEAVE * 2)
    (tmp_path / "secret.txt").write_text(LEAVE * 2)
    monkeypatch.setenv("MCP_UPLOAD_DIR", str(allowed))
    assert upload_document(str(allowed / "ok.txt"))["status"] == "Indexed"
    assert (allowed / "ok.txt").exists()  # the user's own file is never deleted
    with pytest.raises(DocumentRejected):
        upload_document(str(allowed / ".." / "secret.txt"))


def test_upload_is_queued_when_a_worker_runs(monkeypatch, tmp_uploads):
    from secondbrain.queues import client

    class Job:
        id = "job-1"

    calls = []
    monkeypatch.setattr(client, "worker_available", lambda: True)
    monkeypatch.setattr(client.queue, "enqueue", lambda fn, *a, **kw: calls.append((fn, a, kw)) or Job())
    r = submit((LEAVE * 2).encode(), "leave.txt")
    assert r["status"] == "Uploaded" and r["job_id"] == "job-1"
    assert calls[0][0] is jobs.process_document and calls[0][2]["retry"].max == 2
    assert next(tmp_uploads.rglob("upload.txt")).exists()  # the worker still needs the file
