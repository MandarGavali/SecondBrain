"""Document records and their lifecycle (MongoDB `documents`).

Uploaded -> Extracting -> Chunked -> Quality-checked -> (Rejected | Embedded) -> Indexed -> Deprecated
"""
import uuid
from datetime import datetime, timezone

from secondbrain.core.logger import get_logger
from secondbrain.storage.mongo import get_db

logger = get_logger("documents.registry")

UPLOADED, EXTRACTING, CHUNKED, QUALITY_CHECKED = "Uploaded", "Extracting", "Chunked", "Quality-checked"
REJECTED, EMBEDDED, INDEXED, DEPRECATED = "Rejected", "Embedded", "Indexed", "Deprecated"
IN_PROGRESS = (UPLOADED, EXTRACTING, CHUNKED, QUALITY_CHECKED, EMBEDDED)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_doc_id() -> str:
    return f"doc_{uuid.uuid4().hex[:12]}"


def create(doc_id: str, name: str, doc_type: str, size: int, pages: int | None) -> dict:
    now = _now()
    doc = {"doc_id": doc_id, "name": name, "type": doc_type, "size": size, "pages": pages, "upload_time": now,
           "status": UPLOADED, "history": [{"status": UPLOADED, "at": now}], "error": None}
    get_db().documents.insert_one(dict(doc))
    return doc


def set_status(doc_id: str, status: str, **fields) -> None:
    get_db().documents.update_one(
        {"doc_id": doc_id},
        {"$set": {"status": status, **fields}, "$push": {"history": {"status": status, "at": _now()}}},
    )
    logger.info(f"{doc_id}: {status}")


def get(doc_id: str) -> dict | None:
    return get_db().documents.find_one({"doc_id": doc_id}, {"_id": 0})


def list_all(status: str | None = None) -> list[dict]:
    rows = list(get_db().documents.find({"status": status} if status else {}, {"_id": 0}))
    return sorted(rows, key=lambda d: d["upload_time"], reverse=True)


def deprecate(doc_id: str, replaced_by: str | None = None) -> bool:
    """Take a document out of search. Its chunks stay stored, marked deprecated, so the change is auditable."""
    from secondbrain.rag.vectorstore.qdrant_store import set_document_status

    doc = get(doc_id)
    if not doc or doc["status"] == DEPRECATED:
        return False
    set_document_status(doc_id, "deprecated")
    get_db().flagged_chunks.update_many({"doc_id": doc_id, "status": "open"}, {"$set": {"status": "closed"}})
    set_status(doc_id, DEPRECATED, replaced_by=replaced_by)
    return True


def deprecate_older_versions(doc_id: str, name: str) -> list[str]:
    """A newly indexed file replaces earlier indexed files of the same name (a policy that was updated)."""
    old = [d["doc_id"] for d in list_all(INDEXED) if d["name"].lower() == name.lower() and d["doc_id"] != doc_id]
    return [o for o in old if deprecate(o, replaced_by=doc_id)]
