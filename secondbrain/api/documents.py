from fastapi import APIRouter, HTTPException

from secondbrain.documents import registry

router = APIRouter()


@router.get("/documents")
def get_documents(status: str | None = None):
    """All documents with type, pages, state and quality statistics, newest first."""
    return {"documents": registry.list_all(status)}


@router.get("/documents/{doc_id}")
def get_document(doc_id: str):
    doc = registry.get(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@router.delete("/documents/{doc_id}")
def deprecate_document(doc_id: str):
    """Take a document out of search. It is marked Deprecated, not erased."""
    if not registry.get(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"doc_id": doc_id, "status": registry.DEPRECATED, "changed": registry.deprecate(doc_id)}


@router.get("/documents/{doc_id}/pages/{page}")
def view_citation(doc_id: str, page: str):
    """Citation viewer: the indexed passages of the cited page."""
    from secondbrain.rag.vectorstore.qdrant_store import page_chunks

    doc, chunks = registry.get(doc_id), page_chunks(doc_id, page)
    if not doc or not chunks:
        raise HTTPException(status_code=404, detail="Page not found.")
    return {"doc_id": doc_id, "document": doc["name"], "page": page, "status": doc["status"],
            "passages": [c.page_content for c in chunks]}
