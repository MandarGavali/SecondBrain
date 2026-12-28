"""Work for a person: chunks the quality filter flagged, and questions the confidence gate escalated."""
import uuid
from datetime import datetime, timezone

from secondbrain.documents import registry
from secondbrain.storage.mongo import get_db


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- flagged chunks (verification stage 1) ---------------------------------------------------------
def save_flagged(doc_id: str, chunks: list) -> None:
    """Idempotent, so a re-run ingestion job does not duplicate the queue."""
    for c in chunks:
        md = dict(c.metadata)
        get_db().flagged_chunks.update_one(
            {"flag_id": f"{doc_id}:{md['chunk_id']}"},
            {"$set": {"flag_id": f"{doc_id}:{md['chunk_id']}", "doc_id": doc_id, "document": md.get("document_name"),
                      "page": md.get("page_label"), "text": c.page_content, "metadata": md,
                      "quality_score": md.get("quality_score"), "status": "open", "created_at": _now()}},
            upsert=True,
        )


def list_flagged(status: str = "open") -> list[dict]:
    return list(get_db().flagged_chunks.find({"status": status}, {"_id": 0}))


def decide_flagged(flag_id: str, approve: bool) -> dict | None:
    """Approve -> the chunk is embedded and becomes searchable. Reject -> it stays out."""
    row = get_db().flagged_chunks.find_one({"flag_id": flag_id}, {"_id": 0})
    if not row or row["status"] != "open":
        return None
    if approve:
        from langchain_core.documents import Document

        from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model
        from secondbrain.rag.vectorstore.qdrant_store import upsert_chunks

        vectors = get_embedding_model().embed_documents([row["text"]])
        upsert_chunks([Document(page_content=row["text"], metadata=row["metadata"])], vectors)
        doc = registry.get(row["doc_id"])
        if doc and doc["status"] == registry.REJECTED:  # it had no accepted passage until now
            registry.set_status(row["doc_id"], registry.INDEXED, error=None)
    status = "approved" if approve else "rejected"
    get_db().flagged_chunks.update_one({"flag_id": flag_id}, {"$set": {"status": status, "decided_at": _now()}})
    return {**row, "status": status}


# --- escalated questions (verification stage 2) ----------------------------------------------------
def escalate(session_id: str, user_id: str, query: str, confidence: float | None, reason: str | None) -> str:
    eid = f"esc_{uuid.uuid4().hex[:10]}"
    get_db().escalations.insert_one({"escalation_id": eid, "session_id": session_id, "user_id": user_id,
                                     "query": query, "confidence": confidence, "reason": reason,
                                     "status": "open", "answer": None, "created_at": _now()})
    return eid


def list_escalations(status: str = "open") -> list[dict]:
    rows = list(get_db().escalations.find({"status": status}, {"_id": 0}))
    return sorted(rows, key=lambda r: r["created_at"], reverse=True)


def resolve_escalation(escalation_id: str, answer: str) -> bool:
    res = get_db().escalations.update_one({"escalation_id": escalation_id, "status": "open"},
                                          {"$set": {"status": "resolved", "answer": answer, "resolved_at": _now()}})
    return res.matched_count == 1
