from secondbrain.config import settings
from secondbrain.core.exceptions import DocumentRejected
from secondbrain.core.logger import get_logger
from secondbrain.documents import registry, review
from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model
from secondbrain.rag.loaders.document_loader import load_document
from secondbrain.rag.processors.chunker import chunk_documents
from secondbrain.rag.processors.quality_filter import apply_coherence, screen_chunks
from secondbrain.rag.vectorstore.qdrant_store import upsert_chunks

logger = get_logger("rag.pipeline")


def ingest_document(path: str, doc_id: str, name: str) -> dict:
    """File -> pages -> chunks -> quality filter (P4 stage 1) -> embeddings -> Qdrant, tracking the state.

    Safe to repeat for the same doc_id: an interrupted job can simply run again.
    """
    registry.set_status(doc_id, registry.EXTRACTING, error=None)
    pages = load_document(path, name)

    chunks = chunk_documents(pages)
    for c in chunks:
        c.metadata["doc_id"] = doc_id
    registry.set_status(doc_id, registry.CHUNKED, chunks=len(chunks))

    kept, flagged, quality = chunks, [], None
    if settings.quality_enabled:
        kept, flagged, quality = screen_chunks(chunks)
    vectors = get_embedding_model().embed_documents([c.page_content for c in kept]) if kept else []
    if settings.quality_enabled and kept:
        keep = apply_coherence(kept, vectors)
        flagged += [c for c, ok in zip(kept, keep) if not ok]
        vectors = [v for v, ok in zip(vectors, keep) if ok]
        kept = [c for c, ok in zip(kept, keep) if ok]
        quality.update(kept=len(kept), flagged=len(flagged))
    if flagged:
        review.save_flagged(doc_id, flagged)
    registry.set_status(doc_id, registry.QUALITY_CHECKED, quality=quality)
    logger.info(f"Quality filter: {quality}")
    if not kept:
        raise DocumentRejected("No chunk passed the quality check."
                               + (" The flagged chunks are waiting for review." if flagged else ""))

    upsert_chunks(kept, vectors)
    registry.set_status(doc_id, registry.EMBEDDED)
    replaced = registry.deprecate_older_versions(doc_id, name) if settings.replace_same_name else []
    registry.set_status(doc_id, registry.INDEXED, chunks_indexed=len(kept))
    return {"doc_id": doc_id, "status": registry.INDEXED, "chunks_indexed": len(kept), "quality": quality,
            "replaced": replaced}
