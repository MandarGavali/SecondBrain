import time
from pathlib import Path

from langchain_core.callbacks import UsageMetadataCallbackHandler

from secondbrain.config import settings
from secondbrain.core.exceptions import DocumentRejected, GeminiError, ValidationError
from secondbrain.core.logger import get_logger
from secondbrain.documents import review
from secondbrain.graph.workflow import create_graph
from secondbrain.memory.memory_manager import get_memory_manager
from secondbrain.storage import sessions
from secondbrain.utils.text import message_text

logger = get_logger("agent.service")

_graph = None


def upload_document(path: str) -> dict:
    """Index a local file (MCP `upload_document`). The file must be inside MCP_UPLOAD_DIR (default: home folder)."""
    from secondbrain.queues.jobs import submit_file

    root = Path(settings.mcp_upload_dir).expanduser().resolve() if settings.mcp_upload_dir else Path.home().resolve()
    file = Path(path).expanduser().resolve()  # follows links, so a link cannot point outside the folder
    if not file.is_relative_to(root) or not file.is_file():
        raise DocumentRejected(f"The file was not found inside {root}.")
    with open(file, "rb") as fh:
        return submit_file(fh, file.name)


def get_graph():
    global _graph
    if _graph is None:
        _graph = create_graph()
    return _graph


_adaptive_graph = None


def get_adaptive_graph():
    global _adaptive_graph
    if _adaptive_graph is None:
        from secondbrain.graph.adaptive import create_adaptive_graph
        _adaptive_graph = create_adaptive_graph()
    return _adaptive_graph


def _check_query(query: str) -> str:
    query = (query or "").strip()
    if not query:
        raise ValidationError("The question is empty.")
    if len(query) > settings.max_query_chars:
        raise ValidationError(f"The question is longer than {settings.max_query_chars} characters.")
    return query


class _Usage(UsageMetadataCallbackHandler):
    """Tokens and number of model calls of one turn."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def on_llm_end(self, response, **kwargs):
        self.calls += 1
        super().on_llm_end(response, **kwargs)


def run_turn(query: str, thread_id=None, user_id: str | None = None, with_evidence: bool = False) -> dict:
    """Single entry point for one chat turn. Returns a dict matching ChatResponse (minus `reflection`).

    with_evidence adds every retrieved passage and the last draft answer (for the evaluation).
    """
    query = _check_query(query)
    started = time.perf_counter()
    tid = str(thread_id) if thread_id is not None else "default"
    uid = str(user_id) if user_id else tid          # same default as the old API: user_id == thread_id
    usage = _Usage()
    config = {"configurable": {"thread_id": tid}, "recursion_limit": 40, "callbacks": [usage]}

    if settings.graph_mode == "adaptive":
        result = _run_adaptive(query, uid, config)
    else:
        result = _run_legacy(query, uid, config)
    evidence, draft = result.pop("evidence", []), result.pop("draft_answer", None)
    metrics = result["metrics"]
    for name, key in (("tokens", "total_tokens"), ("prompt_tokens", "input_tokens"),
                      ("completion_tokens", "output_tokens")):
        metrics[name] = sum(u.get(key, 0) for u in usage.usage_metadata.values())
    metrics["llm_calls"] = usage.calls
    metrics["latency_ms"] = int((time.perf_counter() - started) * 1000)

    if result["needs_review"]:
        try:
            result["escalation_id"] = review.escalate(tid, uid, query, result["confidence_score"],
                                                      result.pop("verification_reason", None))
        except Exception as e:
            logger.warning(f"Escalation could not be saved: {type(e).__name__}")
    result.pop("verification_reason", None)
    sessions.record_turn(tid, uid, query, result)
    sessions.log_query(tid, query, result)
    if with_evidence:
        result.update(evidence=evidence, draft_answer=draft)
    return result


def _run_adaptive(query: str, uid: str, config: dict) -> dict:
    from secondbrain.graph.adaptive import new_turn_input
    from secondbrain.rag.evidence import build_sources

    state = get_adaptive_graph().invoke(new_turn_input(query, uid), config=config)
    metrics = dict(state.get("metrics") or {})
    metrics.update(route_method=state.get("route_method"), route_probs=state.get("route_probs"),
                   retries=state.get("retries", 0))
    label = state.get("confidence_label")
    if label is None and settings.enable_verify:
        label = "N/A"  # nothing to verify: a direct reply, or document search was not available
    abstained = bool(state.get("abstained"))
    return {
        "answer": state.get("answer") or message_text(state["messages"][-1].content),
        "confidence": label or "Unverified",
        "confidence_score": state.get("confidence_score"),
        "route": state.get("route"),
        "grounded": state.get("is_grounded"),
        "abstained": abstained,
        "needs_review": bool(state.get("needs_review")),
        "sources": [] if abstained else build_sources(state.get("evidence") or []),
        "verification_reason": state.get("verification_reason"),
        "evidence": state.get("evidence") or [],
        "draft_answer": state.get("draft_answer"),
        "metrics": metrics,
    }


def _run_legacy(query: str, uid: str, config: dict) -> dict:
    """GRAPH_MODE=agent: the original two-node loop, without routing or verification."""
    result = get_graph().invoke({"messages": [("user", query)], "user_id": uid}, config=config)
    return {
        "answer": message_text(result["messages"][-1].content),
        "confidence": "Unverified",
        "confidence_score": None, "route": None, "grounded": None,
        "abstained": False, "needs_review": False, "sources": [], "metrics": {},
    }


def answer_query(query: str, thread_id: str | None = None, user_id: str | None = None) -> str:
    """Kept for the MCP `ask_secondbrain` tool (returns text only)."""
    try:
        return run_turn(query, thread_id or "default", user_id)["answer"]
    except (GeminiError, ValidationError) as e:
        return str(e)


def end_session(thread_id, user_id: str | None = None, background_tasks=None) -> dict:
    """Signal that a conversation is over -> AAM reflection runs in the background."""
    if not settings.enable_aam:
        return {"status": "skipped", "reason": "ENABLE_AAM=0"}
    from secondbrain.memory.reflection import build_transcript, schedule_reflection

    tid = str(thread_id)
    uid = str(user_id) if user_id else tid
    graph = get_adaptive_graph() if settings.graph_mode == "adaptive" else get_graph()
    snapshot = graph.get_state({"configurable": {"thread_id": tid}})
    messages = (snapshot.values or {}).get("messages", []) if snapshot else []
    try:
        sessions.mark_ended(tid)
    except Exception as e:
        logger.warning(f"Session could not be marked as ended: {type(e).__name__}")
    return schedule_reflection(uid, build_transcript(messages), background_tasks)

# ============================
# Long-Term Memory Services
# ============================


def remember(text: str, user_id: str = "default") -> dict:
    """Store a fact in long-term memory. With AAM on, a memory it contradicts is deprecated."""
    text = (text or "").strip()
    if not text:
        raise ValidationError("The memory is empty.")
    if settings.enable_aam:
        from secondbrain.memory.reflection import reconcile_facts

        return {"status": "success", "result": reconcile_facts(user_id, [text])}
    result = get_memory_manager().save_long_term(user_id=user_id, messages=[{"role": "user", "content": text}])
    return {"status": "success", "result": result}


def list_memories(user_id: str = "default") -> dict:
    """Return the user's active memories (AAM-deprecated ones are hidden, as on recall)."""
    from secondbrain.memory.reflection import filter_active

    return filter_active(get_memory_manager().long_term.get_all_memories(user_id=user_id), user_id)


def forget(memory_id: str) -> dict:
    """Delete a memory from long-term storage (and its AAM status row, if any)."""
    from secondbrain.memory.status_store import get_status_store

    result = get_memory_manager().long_term.delete_memory(memory_id=memory_id)
    get_status_store().remove(memory_id)
    return {"status": "success", "deleted": True, "result": result}
