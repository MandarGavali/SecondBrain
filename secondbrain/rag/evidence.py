import os
from langchain_core.documents import Document


def doc_to_evidence(doc: Document, score: float | None) -> dict:
    md = doc.metadata or {}
    source = str(md.get("source", ""))
    return {
        "text": doc.page_content,
        "page": str(md.get("page_label", md.get("page", "N/A"))),
        "document": md.get("document_name") or (os.path.basename(source) if source else "unknown"),
        "doc_id": md.get("doc_id"),
        "source": source,
        "chunk_id": md.get("chunk_id"),
        "score": float(score) if score is not None else None,
    }


def evidence_to_doc(e: dict) -> Document:
    return Document(
        page_content=e["text"],
        metadata={
            "page_label": e.get("page"),
            "source": e.get("source") or e.get("document"),
            "document_name": e.get("document"),
            "chunk_id": e.get("chunk_id"),
        },
    )


def memory_to_evidence(m: dict) -> dict:
    """A recalled long-term fact, in the same shape as a document passage."""
    return {"text": m.get("memory", ""), "page": None, "document": "memory", "doc_id": None, "source": "memory",
            "chunk_id": m.get("id"), "score": float(m.get("score") or 0.0)}


def build_sources(evidence: list[dict]) -> list[dict]:
    """Citations: the passages graded relevant (all of them if none was graded), best score per page first."""
    if any(e.get("relevant") for e in evidence or []):
        evidence = [e for e in evidence if e.get("relevant")]
    best: dict[tuple, dict] = {}
    for e in evidence or []:
        key = (e.get("doc_id") or e.get("document"), e.get("page"))
        score = e.get("score")
        if key not in best or (score or 0) > (best[key].get("score") or 0):
            best[key] = {"document": e.get("document"), "doc_id": e.get("doc_id"), "page": e.get("page"),
                         "score": score, "snippet": (e.get("text") or "")[:400]}
    return sorted(best.values(), key=lambda s: s.get("score") or 0, reverse=True)


def with_citations(answer: str, evidence: list[dict]) -> str:
    """Every answer cites document and page: add the sources if the model left them out."""
    sources = build_sources(evidence)
    if not answer or not sources or any((s["document"] or "") in answer for s in sources):
        return answer
    cited = "; ".join(s["document"] if s["page"] is None else f"{s['document']}, p. {s['page']}" for s in sources[:4])
    return f"{answer}\n\nSources: [{cited}]"
