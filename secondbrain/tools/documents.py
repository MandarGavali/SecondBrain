from secondbrain.core.exceptions import RetrievalError
from secondbrain.core.logger import get_logger
from secondbrain.documents import registry

logger = get_logger("tools.documents")


def list_documents() -> list[str]:
    """Names of all documents that are currently searchable, in alphabetical order."""
    try:
        return sorted({d["name"] for d in registry.list_all(registry.INDEXED)}, key=str.lower)
    except Exception as e:
        logger.exception("Error occurred during list_documents")
        raise RetrievalError(f"Failed to list documents: {e}") from e
