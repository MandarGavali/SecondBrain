"""Verification stage 2: the runtime confidence gate."""
import re

from secondbrain.config import settings


def retrieval_strength(scores: list[float]) -> float:
    """s_top: best similarity, clipped to [0, 1]."""
    if not scores:
        return 0.0
    return max(0.0, min(1.0, max(scores)))


def relevance_ratio(scores: list[float], min_score: float | None = None) -> float:
    """r: share of retrieved chunks whose similarity >= min_score."""
    if not scores:
        return 0.0
    min_score = settings.score_rel_min if min_score is None else min_score
    return sum(1 for s in scores if s >= min_score) / len(scores)


def compute_confidence(
    scores: list[float],
    groundedness: float | bool | None,
    relevant: int | None = None,
    w_ret: float | None = None,
    w_rel: float | None = None,
    w_grd: float | None = None,
) -> float:
    """C = w1*s_top + w2*r + w3*g.

    scores: similarities of the retrieved chunks. relevant: how many of them were graded relevant
    (None = no grading available, r then falls back to the similarity cut-off). groundedness: g in [0, 1];
    None = check unavailable, the other weights are renormalised.
    """
    w_ret = settings.w_retrieval if w_ret is None else w_ret
    w_rel = settings.w_relevance if w_rel is None else w_rel
    w_grd = settings.w_grounded if w_grd is None else w_grd

    r = relevance_ratio(scores) if relevant is None else (relevant / len(scores) if scores else 0.0)
    parts = [(w_ret, retrieval_strength(scores)), (w_rel, r)]
    if groundedness is not None:
        parts.append((w_grd, float(groundedness)))
    total = sum(w for w, _ in parts)
    if total <= 0:
        return 0.0
    return round(sum(w * v for w, v in parts) / total, 4)


def label_for(score: float) -> str:
    """High / Medium are delivered answers, Low is below theta_2."""
    if score >= settings.conf_high:
        return "High"
    return "Medium" if score >= settings.conf_accept else "Low"


def decide(grounded: bool | None, score: float, retries: int) -> str:
    """'deliver' if C >= theta_2 and the answer is not ungrounded; otherwise retry once, then 'abstain'."""
    if grounded is not False and score >= settings.conf_accept:
        return "deliver"
    return "retry" if retries < settings.max_retries else "abstain"


# Models sometimes add their own "Confidence: High" line; the measured confidence replaces it.
_VERBAL = re.compile(r"\s*\**Confidence\**\s*:?\s*\**\s*(High|Medium|Low)\b[^\n]*\s*$", re.IGNORECASE)


def strip_verbal_confidence(text: str) -> str:
    return _VERBAL.sub("", text or "").rstrip()
