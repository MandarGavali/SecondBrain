from langchain_core.documents import Document

from secondbrain.core.exceptions import RetrieverError
from secondbrain.core.logger import get_logger
from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model
from secondbrain.rag.vectorstore.qdrant_store import search_chunks

logger = get_logger("rag.services.retrieval")


def retrieve_with_scores(query: str, k: int = 5) -> list[tuple[Document, float]]:
    """Top-k active chunks as (Document, cosine similarity)."""
    try:
        results = search_chunks(get_embedding_model().embed_query(query), k)
        logger.info(f"Retrieved {len(results)} chunks")
        return results
    except Exception as e:
        logger.exception("Error occurred during document retrieval.")
        raise RetrieverError(f"Document retrieval failed: {e}") from e


def retrieve_relevant_documents(query: str, k: int = 5) -> list[Document]:
    return [doc for doc, _ in retrieve_with_scores(query, k)]
