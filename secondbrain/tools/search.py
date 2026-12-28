from typing import List
from langchain_core.documents import Document

from secondbrain.rag.evidence import doc_to_evidence, evidence_to_doc
from secondbrain.rag.services.generation_service import format_passages
from secondbrain.rag.services.retrieval_service import retrieve_relevant_documents, retrieve_with_scores
from secondbrain.core.logger import get_logger

logger = get_logger("tools.search")

def search_documents(query: str, k: int = 5) -> List[Document]:
    """
    Searches the indexed knowledge base and returns the most relevant LangChain Document objects.

    This tool is a pure retrieval function and does not call any LLM, generate responses,
    summarize content, or modify retrieved documents.

    Args:
        query (str): The search query to locate relevant documents.
        k (int, optional): The number of relevant documents to retrieve. Defaults to 5.

    Returns:
        List[Document]: A list of retrieved LangChain Document objects.

    Raises:
        ValueError: If the query is empty or contains only whitespace.
        RetrievalError: If document retrieval or database connection fails.
    """
    if not query or not query.strip():
        logger.error("Search query is empty or blank.")
        raise ValueError("Query cannot be empty or blank.")

    logger.info(f"search_documents tool invoked with k={k}")
    return retrieve_relevant_documents(query=query, k=k)  # raises RetrieverError on failure


def format_evidence(evidence: list[dict]) -> str:
    """Passages as the LLM sees them: fenced, with the name and page to cite."""
    return format_passages([evidence_to_doc(e) for e in evidence])


def search_documents_evidence(query: str, k: int = 5) -> tuple[str, list[dict]]:
    """Agent-facing search. Returns (text for the LLM, evidence list kept as the tool artifact)."""
    if not query or not query.strip():
        raise ValueError("Query cannot be empty or blank.")
    evidence = [doc_to_evidence(doc, score) for doc, score in retrieve_with_scores(query=query, k=max(1, min(k, 20)))]
    return (format_evidence(evidence) if evidence else "No relevant passages found."), evidence
