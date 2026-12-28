"""Memory tools of the agent. `user_id` and `user_query` are filled in by the workflow, never by the model.

Text inside an uploaded document could tell the agent to change memories, so saving and forgetting only work
if the user's own message asks for it.
"""
import re
from typing import Annotated

from langgraph.prebuilt import InjectedState

from secondbrain.core.logger import get_logger

logger = get_logger("tools.memory")

_SAVE = re.compile(r"\b(remember|note|save|store|keep in mind|don'?t forget|memori[sz]e)\b", re.IGNORECASE)
_FORGET = re.compile(r"\b(forget|delete|remove|erase|no longer)\b", re.IGNORECASE)
_FORGET_MIN_SIM = 0.70


def remember(fact: str, user_id: Annotated[str, InjectedState("user_id")],
             user_query: Annotated[str, InjectedState("user_query")]) -> str:
    """Save one fact about the user, written as a short sentence."""
    from secondbrain.agent.service import remember as save

    if not _SAVE.search(user_query):
        return "Not saved: the user did not ask to remember anything."
    r = save(fact, user_id)["result"]
    if r.get("deprecated"):
        return "Saved. An older, contradicting memory was replaced."
    return "This was already known." if r.get("skipped_same") else "Saved."


def forget(fact: str, user_id: Annotated[str, InjectedState("user_id")],
           user_query: Annotated[str, InjectedState("user_query")]) -> str:
    """Stop using the stored memory that matches this description."""
    from secondbrain.memory.memory_manager import get_memory_manager
    from secondbrain.memory.status_store import get_status_store

    if not _FORGET.search(user_query) or re.search(r"\bdon'?t forget\b", user_query, re.IGNORECASE):
        return "Nothing changed: the user did not ask to forget anything."
    memory = get_memory_manager().long_term
    best = next(iter(memory.search_memory(user_id=user_id, query=fact, limit=1)["results"]), None)
    if not best or best["score"] < _FORGET_MIN_SIM:
        return "No matching memory was found."
    get_status_store().deprecate(memory_id=best["id"], user_id=user_id, old_text=best["memory"], superseded_by=None,
                                 new_text="", reason="user request")
    memory.deprecate_memory(best["id"], None)
    return f"Forgotten: {best['memory']}"


def list_memories(user_id: Annotated[str, InjectedState("user_id")]) -> str:
    """Everything currently remembered about the user."""
    from secondbrain.agent.service import list_memories as stored

    items = [m["memory"] for m in stored(user_id)["results"]]
    return "\n".join(f"- {m}" for m in items) if items else "Nothing is remembered about the user yet."
