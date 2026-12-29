"""Keeps the evaluation below the per-minute limit, so that waiting for Gemini is not measured as response time.

The free tier accepts 15 answers a minute per model. Set EVAL_RPM for another limit.
"""
import os
import time
from collections import deque

WINDOW_S = 61.0
_sent: deque = deque()


def sent() -> int:
    """Model requests counted since the last wait; the difference around one question is what it used."""
    return len(_sent)


def pace(calls: int = 1) -> None:
    """Call it before work that needs up to `calls` model calls: waits until they fit into the current minute."""
    from secondbrain.rag.llm import gemini_llm

    if not hasattr(gemini_llm.get_llm, "counted"):  # count every request, also repeated ones
        original = gemini_llm.get_llm

        def get_llm(model=None):
            _sent.append(time.monotonic())
            return original(model)
        get_llm.counted = True
        gemini_llm.get_llm = get_llm
    limit = int(os.getenv("EVAL_RPM", "15"))
    while _sent and (_sent[0] <= time.monotonic() - WINDOW_S or len(_sent) + calls > limit):
        time.sleep(max(0.0, _sent[0] + WINDOW_S - time.monotonic()))
        _sent.popleft()
