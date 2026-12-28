from secondbrain.rag.services.chat_service import generate_standard_chat


def run_chat_agent(query: str, history: list | None = None, memory: str = "") -> str:
    """Level 0: answer directly, without retrieval."""
    return generate_standard_chat(query=query, history=history, memory=memory)
