from langchain_core.documents import Document

from secondbrain.core.exceptions import GeminiError, GenerationError
from secondbrain.core.logger import get_logger
from secondbrain.rag.llm.gemini_llm import generate_answer

logger = get_logger("rag.services.generation")


def format_passages(documents: list[Document]) -> str:
    """Numbered, fenced passages. A fence inside the text is removed so it cannot close the block early."""
    return "\n".join(
        f'<document id="{i}" name="{d.metadata.get("document_name", "unknown")}" page="{d.metadata.get("page_label", "?")}">\n'
        f'{d.page_content.replace("<document", "").replace("</document>", "")}\n</document>'
        for i, d in enumerate(documents, start=1)
    )


def generate_grounded_answer(query: str, documents: list[Document], history: list | None = None,
                             memory: str = "") -> str:
    logger.info(f"Generating answer from {len(documents)} passages")
    try:
        return generate_answer(query=query, context=format_passages(documents), history=history, memory=memory)
    except GeminiError:
        raise
    except Exception as e:
        logger.exception("Error occurred during answer generation.")
        raise GenerationError(f"Answer generation failed: {e}") from e
