"""Chat sessions {session_id, user_id, created_at, messages[]} and per-question logs, in MongoDB."""
import uuid
from datetime import datetime, timezone

from secondbrain.core.logger import get_logger
from secondbrain.storage.mongo import get_db

logger = get_logger("storage.sessions")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _msg_id() -> str:
    return f"msg_{uuid.uuid4().hex[:12]}"


# Stages of the latency budget (IEEE paper, eq. 2 and Table VI) -> the workflow nodes they consist of
STAGES = {
    "route": ("t_contextualize_ms", "t_classify_ms"),
    "tool": ("t_select_tools_ms",),
    "ret": ("t_memory_ms", "t_retrieve_ms", "t_tools_ms"),
    "gen": ("t_chat_ms", "t_agent_ms", "t_generate_ms", "t_rewrite_ms"),
    "gate": ("t_grade_ms", "t_verify_ms"),
}


def stage_latencies(metrics: dict) -> dict:
    return {stage: round(sum(metrics.get(k) or 0 for k in keys), 1) for stage, keys in STAGES.items()}


def record_turn(session_id: str, user_id: str, query: str, result: dict) -> None:
    """Append the turn to the session. Never raises: history must not break answering."""
    now = _now()
    reply = {"msg_id": _msg_id(), "role": "assistant", "content": result["answer"], "at": now, "confidence": result.get("confidence"),
             "abstained": result.get("abstained", False), "sources": result.get("sources", [])}
    try:
        get_db().sessions.update_one(
            {"session_id": session_id},
            {"$setOnInsert": {"session_id": session_id, "user_id": user_id, "created_at": now},
             "$set": {"updated_at": now, "ended": False},
             "$push": {"messages": {"$each": [{"msg_id": _msg_id(), "role": "user", "content": query, "at": now}, reply]}}},
            upsert=True,
        )
    except Exception as e:
        logger.warning(f"Session could not be saved: {type(e).__name__}")


def list_sessions(user_id: str) -> list[dict]:
    rows = get_db().sessions.find({"user_id": user_id}, {"_id": 0})
    out = [{"session_id": s["session_id"], "created_at": s["created_at"], "updated_at": s["updated_at"],
            "title": s["messages"][0]["content"][:60], "messages": len(s["messages"])} for s in rows]
    return sorted(out, key=lambda s: s["updated_at"], reverse=True)


def get_session(session_id: str) -> dict | None:
    return get_db().sessions.find_one({"session_id": session_id}, {"_id": 0})


def mark_ended(session_id: str) -> None:
    get_db().sessions.update_one({"session_id": session_id}, {"$set": {"ended": True, "ended_at": _now()}})


def log_query(session_id: str, query: str, result: dict) -> None:
    """QueryLog {query, label, tools_used, latency, tokens, confidence}. Never raises."""
    m = result.get("metrics") or {}
    try:
        get_db().query_logs.insert_one({
            "session_id": session_id, "at": _now(), "query": query, "label": result.get("route"),
            "route_method": m.get("route_method"), "posterior": m.get("route_probs"),
            "tools_used": m.get("tools_selected") or [], "tool_fallback": bool(m.get("tool_fallback")),
            "latency_ms": m.get("latency_ms"), "stages_ms": stage_latencies(m), "llm_calls": m.get("llm_calls"),
            "tokens": m.get("tokens"), "prompt_tokens": m.get("prompt_tokens"),
            "completion_tokens": m.get("completion_tokens"), "step_confidence": m.get("step_confidence") or [],
            "states": m.get("states") or [], "state": (m.get("states") or [None])[-1],
            "schema_tokens_full": m.get("schema_tokens_full"),
            "schema_tokens_selected": m.get("schema_tokens_selected"), "retries": m.get("retries"),
            "confidence": result.get("confidence_score"), "abstained": result.get("abstained", False),
        })
    except Exception as e:
        logger.warning(f"Query log could not be saved: {type(e).__name__}")


def query_summary(limit: int = 1000) -> dict:
    """Route mix, latency percentiles and token use over the latest questions."""
    rows = list(get_db().query_logs.find({}, {"_id": 0}).sort("at", -1).limit(limit))
    lat = sorted(r["latency_ms"] for r in rows if r.get("latency_ms") is not None)

    def pct(p):
        return lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None

    by_route: dict[str, list] = {}
    for r in rows:
        by_route.setdefault(r.get("label") or "unknown", []).append(r.get("latency_ms") or 0)
    tokens = [r["tokens"] for r in rows if r.get("tokens") is not None]
    return {"questions": len(rows), "routes": {k: len(v) for k, v in by_route.items()},
            "mean_latency_ms": {k: round(sum(v) / len(v)) for k, v in by_route.items()},  # L_c in eq. (4)
            "tool_fallback_rate": round(sum(bool(r.get("tool_fallback")) for r in rows) / len(rows), 3) if rows else None,
            "latency_p50_ms": pct(0.5), "latency_p95_ms": pct(0.95),
            "under_3s": round(sum(x < 3000 for x in lat) / len(lat), 3) if lat else None,
            "mean_tokens": round(sum(tokens) / len(tokens)) if tokens else None,
            "abstained": sum(bool(r.get("abstained")) for r in rows)}
