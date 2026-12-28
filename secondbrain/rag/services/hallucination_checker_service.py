"""Relevance grading and groundedness, the model-based inputs of the confidence gate."""
from langchain_core.documents import Document

from secondbrain.rag.llm.gemini_llm import UNTRUSTED_NOTE, ask_llm
from secondbrain.rag.services.generation_service import format_passages
from secondbrain.utils.jsonx import parse_json


def _ids(value, n: int) -> list[int]:
    out = []
    for x in value if isinstance(value, list) else []:
        try:
            i = int(x) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= i < n and i not in out:
            out.append(i)
    return out


def grade_documents(query: str, documents: list[Document]) -> list[int]:
    """0-based indexes of the passages that help answer the query. Raises if the reply cannot be read."""
    data = parse_json(ask_llm(
        "Which passages contain information that helps answer the question? A passage on the same topic that does "
        f"not help answer it is not relevant. {UNTRUSTED_NOTE}\n"
        'Return ONLY JSON: {"relevant": [passage ids]}\n\n'
        f"Question: {query}\n\nPassages:\n{format_passages(documents)}"))
    if not isinstance(data, dict) or "relevant" not in data:
        raise ValueError("unreadable grading reply")
    return _ids(data["relevant"], len(documents))


def assess_answer(query: str, answer: str, documents: list[Document]) -> tuple[list[int], float, str]:
    """(relevant passage indexes, g = supported claims / claims, reason) from a single model call."""
    data = parse_json(ask_llm(
        "You check answers of a document assistant.\n"
        "1. relevant: ids of the passages that contain information needed to answer the question. Same topic is "
        "not enough. Use [] if no passage contains the answer.\n"
        "2. claims: number of separate factual claims in the answer. supported: how many of them the passages state "
        "directly; numbers, dates and names must match exactly. An answer that says the information was not found "
        "has 0 claims.\n"
        f"3. reason: at most 12 words.\n{UNTRUSTED_NOTE}\n"
        'Return ONLY JSON: {"relevant": [ids], "claims": 0, "supported": 0, "reason": "..."}\n\n'
        f"Question: {query}\n\nAnswer: {answer}\n\nPassages:\n{format_passages(documents)}"))
    if not isinstance(data, dict) or "relevant" not in data or "claims" not in data:
        raise ValueError("unreadable assessment reply")
    claims, supported = int(data["claims"] or 0), int(data.get("supported") or 0)
    g = max(0.0, min(1.0, supported / claims)) if claims > 0 else 0.0
    return _ids(data["relevant"], len(documents)), g, str(data.get("reason") or "")
