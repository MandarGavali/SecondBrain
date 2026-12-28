from secondbrain.core.logger import get_logger
from secondbrain.rag.llm.gemini_llm import UNTRUSTED_NOTE, ask_llm
from secondbrain.tools.search import format_evidence, search_documents_evidence

logger = get_logger("tools.questions")

_DIFFICULTY = {
    "easy": "Ask fundamental, conceptual questions suitable for beginners.",
    "medium": "Ask application-based, moderately complex questions.",
    "hard": "Ask advanced, scenario-based, analytical questions.",
    "mixed": "Order the questions from easy to hard.",
}


def generate_questions(query: str, difficulty: str = "mixed", num_questions: int = 10) -> tuple[str, list[dict]]:
    """Practice or interview questions with short answers about a topic. Returns (questions, evidence)."""
    level = difficulty.lower()
    if level not in _DIFFICULTY:
        raise ValueError(f"Invalid difficulty '{difficulty}'. Must be one of: {sorted(_DIFFICULTY)}")
    if num_questions <= 0:
        raise ValueError(f"num_questions must be a positive integer, got {num_questions}")
    logger.info(f"generate_questions tool invoked: difficulty={level}, num_questions={num_questions}")

    _, evidence = search_documents_evidence(query=query, k=15)
    if not evidence:
        return "No relevant documents were found to generate questions from.", []
    text = ask_llm(
        f"Write exactly {num_questions} interview questions about the topic, each followed by a concise answer that "
        f"cites its passage as [document name, p. page]. Use only the passages. {_DIFFICULTY[level]} {UNTRUSTED_NOTE}\n"
        "Format:\nQ1. question\nAnswer: answer\n\n"
        f"Topic: {query}\n\nPassages:\n{format_evidence(evidence)}")
    return text, evidence
