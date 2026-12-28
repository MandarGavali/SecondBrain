from fastapi import APIRouter, BackgroundTasks, HTTPException

from secondbrain.agent.service import end_session, run_turn
from secondbrain.core.logger import get_logger
from secondbrain.models.requests import ChatRequest
from secondbrain.models.responses import ChatResponse
from secondbrain.storage import sessions

logger = get_logger("api.chat")
router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, background_tasks: BackgroundTasks):
    result = run_turn(request.query, request.thread_id, request.user_id)
    reflection = None
    if request.session_end:
        reflection = end_session(request.thread_id, request.user_id, background_tasks)
    logger.info(f"Chat done. route={result.get('route')} latency_ms={result['metrics'].get('latency_ms')}")
    return ChatResponse(**result, reflection=reflection)


@router.get("/sessions")
def list_sessions(user_id: str):
    return {"sessions": sessions.list_sessions(user_id)}


@router.get("/sessions/{thread_id}")
def session_history(thread_id: str):
    """The full conversation with sources."""
    session = sessions.get_session(thread_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")
    return session


@router.post("/sessions/{thread_id}/end")
def end_chat_session(thread_id: str, background_tasks: BackgroundTasks, user_id: str | None = None):
    """End a conversation without sending another message -> AAM memory reflection."""
    return end_session(thread_id, user_id, background_tasks)
