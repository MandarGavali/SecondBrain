from secondbrain.core.logger import get_logger
from secondbrain.rag.llm.gemini_llm import UNTRUSTED_NOTE, ask_llm
from secondbrain.tools.search import format_evidence, search_documents_evidence

logger = get_logger("tools.summarize")


def summarize_documents(query: str, k: int = 10) -> tuple[str, list[dict]]:
    """Summarize what the documents say about a topic. Returns (summary with citations, evidence)."""
    logger.info(f"summarize_documents tool invoked with k={k}")
    _, evidence = search_documents_evidence(query=query, k=k)
    if not evidence:
        return "No relevant documents were found to summarize.", []
    summary = ask_llm(
        "Summarize what these passages say about the topic. Use only the passages, remove repetition and keep key "
        "facts and numbers. Cite each point as [document name, p. page]. If they say too little about the topic, "
        f"say so. {UNTRUSTED_NOTE}\n\nTopic: {query}\n\nPassages:\n{format_evidence(evidence)}")
    return summary, evidence
