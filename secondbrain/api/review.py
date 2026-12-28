"""Administrator's work: flagged chunks, escalated questions, usage figures."""
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from secondbrain.documents import review
from secondbrain.storage import sessions

router = APIRouter(tags=["review"])


class Resolution(BaseModel):
    answer: str = Field(..., min_length=1, max_length=5000)


@router.get("/review/chunks")
def flagged_chunks(status: str = "open"):
    return {"chunks": review.list_flagged(status)}


@router.post("/review/chunks/{flag_id}/{decision}")
def decide_chunk(flag_id: str, decision: str):
    """decision: approve (index the chunk) or reject (keep it out)."""
    if decision not in ("approve", "reject"):
        raise HTTPException(status_code=400, detail="The decision must be approve or reject.")
    row = review.decide_flagged(flag_id, approve=decision == "approve")
    if not row:
        raise HTTPException(status_code=404, detail="No open flagged chunk with this id.")
    return {"flag_id": flag_id, "status": row["status"]}


@router.get("/review/escalations")
def escalations(status: str = "open"):
    return {"escalations": review.list_escalations(status)}


@router.post("/review/escalations/{escalation_id}/resolve")
def resolve(escalation_id: str, body: Resolution):
    if not review.resolve_escalation(escalation_id, body.answer):
        raise HTTPException(status_code=404, detail="No open escalation with this id.")
    return {"escalation_id": escalation_id, "status": "resolved"}


@router.get("/logs/summary")
def logs_summary():
    """Route mix, latency (median and 95th percentile) and token use, from the query log."""
    return sessions.query_summary()
