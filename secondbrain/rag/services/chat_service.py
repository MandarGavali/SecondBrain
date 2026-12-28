from secondbrain.core.exceptions import GeminiError, GenerationError
from secondbrain.core.logger import get_logger
from secondbrain.rag.llm.gemini_llm import generate_chat_response

logger = get_logger("rag.services.chat")


def generate_standard_chat(query: str, history: list | None = None, memory: str = "") -> str:
    """Reply without document context; `history` is the conversation restored from the checkpoint."""
    try:
        return generate_chat_response(query=query, history=history, memory=memory)
    except GeminiError:
        raise
    except Exception as e:
        logger.exception("Error occurred during chat generation.")
        raise GenerationError(f"Chat generation failed: {e}") from e
