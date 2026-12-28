"""P1: query-complexity router with a cumulative-risk rule.

Levels: 0 no_search, 1 simple (one retrieval), 2 complex (agent loop). Heuristics or Gemini give a probability
for each level; the router takes the CHEAPEST level whose cumulative probability reaches 1 - epsilon. Sending a
hard question down the cheap path is the costlier mistake, so a likely-simple question that still has more than
epsilon chance of being complex goes to the agent. epsilon = 0 always uses the full agent.

ROUTER_MODE: hybrid (rules for clear cases, then the few-shot prompt), heuristic, llm, or encoder (a classifier
trained on question embeddings, encoder_router.py), the second variant compared in the evaluation.
"""
import re

from secondbrain.config import settings
from secondbrain.core.logger import get_logger
from secondbrain.utils.jsonx import parse_json

logger = get_logger("routing.classifier")

NO_SEARCH, SIMPLE, COMPLEX = "no_search", "simple", "complex"
LEVELS = (NO_SEARCH, SIMPLE, COMPLEX)
VALID_LABELS = set(LEVELS)

_SMALL_TALK = re.compile(
    r"^\s*((hi|hello|hey|namaste|thanks|thank you|ok|okay|great|cool|good (morning|afternoon|evening|night)|bye|goodbye|"
    r"how are you( doing)?( today)?|how('s| is) it going|nice to meet you|who are you|what can you do|there|"
    r"so much|very much)\b[\s,!.?]*)+$",
    re.IGNORECASE,
)
# Questions about the conversation itself are answered from the session history (level 0).
_CONVERSATION = re.compile(
    r"\b(what (did|have) (i|you|we) (just |already )?(say|said|ask|asked|mean|talk)|(say|repeat) (that|it) again|"
    r"what were (we|you) (talking|discussing)|start over|"
    r"repeat (that|your (last )?answer)|your (last|previous) (answer|reply|message)|my (last|previous|first) (question|message)|"
    r"(this|our) (chat|conversation)( so far)?)\b",
    re.IGNORECASE,
)
_MEMORY_COMMAND = re.compile(
    r"^\s*(please\s+)?(remember|forget|keep in mind|note that|don'?t forget)\b|\bwhat do you (remember|know) about me\b",
    re.IGNORECASE,
)
_COMPLEX_HINTS = re.compile(
    r"\b(compare|comparison|difference between|differences|differ|versus|vs\.?|across|"
    r"all (the |my )?(documents|files|pdfs)|every|summari[sz]e|summary|overview|why|how (do|does|would|can)|"
    r"trade-?offs?|pros and cons|list all|step[- ]by[- ]step|relationship|impact|"
    r"analy[sz]e|evaluate|generate|interview questions)\b",
    re.IGNORECASE,
)
_SIMPLE_HINTS = re.compile(
    r"^\s*(what|when|where|who|which|how many|how much|how long|is|are|does|do|can|define|list)\b",
    re.IGNORECASE,
)

_CLEARLY_COMPLEX = re.compile(r"\b(compare|comparison|summari[sz]e|summary|interview questions|analy[sz]e)\b", re.IGNORECASE)
# Signs that a rule would be guessing: the question has several parts or several answers, compares things, or is
# addressed to the assistant. The model decides these.
_UNCLEAR = re.compile(
    r"\b(you|your)\b|\band (who|what|when|how|which|why|where)\b|^\s*(which|what) (?!is\b|was\b|does\b|this\b)\w+s\b|"
    r"\b(both|all|than|contradicts?|changed|affected|steps|in order|exceptions?)\b",
    re.IGNORECASE,
)

# (P(no_search), P(simple), P(complex)) for each heuristic outcome
_HEURISTIC_PROBS = {
    "empty": (1.0, 0.0, 0.0),
    "small_talk": (0.98, 0.02, 0.0),
    "conversation": (0.95, 0.03, 0.02),
    "memory_command": (0.0, 0.05, 0.95),  # needs the memory tools
    "simple_hint": (0.02, 0.91, 0.07),
    "complex_hint": (0.0, 0.07, 0.93),
}

_LLM_PROMPT = """Estimate how much work a message to a document question-answering assistant needs.
Give a probability for each level; the three must sum to 1.

no_search - greeting, thanks, chit-chat, a clarification, or a question about this conversation itself
simple - one fact that a single passage of the documents (or a remembered fact about the user) answers
complex - needs several passages, comparison, summary, reasoning or multiple steps, or a tool such as listing documents, generating questions, or saving or forgetting something about the user

Examples:
"good morning, can you help me?" -> {{"no_search": 0.96, "simple": 0.03, "complex": 0.01}}
"tell me the hostel fee" -> {{"no_search": 0.01, "simple": 0.94, "complex": 0.05}}
"exam eligibility rules for students with medical leave" -> {{"no_search": 0.0, "simple": 0.55, "complex": 0.45}}
"which circular changed the purchase limit and what was it before" -> {{"no_search": 0.0, "simple": 0.1, "complex": 0.9}}

Return ONLY JSON: {{"no_search": 0.0, "simple": 0.0, "complex": 0.0}}

Message: {query}"""


def heuristic_classify(query: str) -> tuple[str | None, str]:
    """Return (label or None if unsure, reason)."""
    q = (query or "").strip()
    if not q:
        return NO_SEARCH, "empty"
    if _SMALL_TALK.match(q):
        return NO_SEARCH, "small_talk"
    if _MEMORY_COMMAND.search(q):
        return COMPLEX, "memory_command"
    if _CONVERSATION.search(q):
        return NO_SEARCH, "conversation"
    words = len(q.split())
    if words <= 25 and _UNCLEAR.search(q) and not _CLEARLY_COMPLEX.search(q):
        return None, "unclear"
    if _COMPLEX_HINTS.search(q) or words > 25 or q.count("?") > 1:
        return COMPLEX, "complex_hint"
    if _SIMPLE_HINTS.match(q) and words <= 14:
        return SIMPLE, "simple_hint"
    return None, "uncertain"


def choose_level(probs: tuple[float, float, float], epsilon: float | None = None) -> str:
    """Cheapest level c with P(level <= c) >= 1 - epsilon."""
    epsilon = settings.router_epsilon if epsilon is None else epsilon
    if epsilon <= 0:  # no under-routing risk accepted: the standard agent
        return COMPLEX
    cumulative = 0.0
    for label, p in zip(LEVELS, probs):
        cumulative += p
        if cumulative >= 1.0 - epsilon - 1e-9:
            return label
    return COMPLEX


def _llm_text(prompt: str) -> str:
    from secondbrain.rag.llm.gemini_llm import ask_llm

    return ask_llm(prompt)


def llm_probabilities(query: str, llm_call=None) -> tuple[float, float, float] | None:
    """Level probabilities from Gemini, normalised to 1; None if the call or the reply fails."""
    llm_call = llm_call or _llm_text
    try:
        data = parse_json(llm_call(_LLM_PROMPT.format(query=query)))
        probs = [max(0.0, float(data[label])) for label in LEVELS]
    except Exception as e:  # network, quota or malformed reply -> caller falls back to COMPLEX
        logger.warning(f"LLM classifier failed: {type(e).__name__}")
        return None
    total = sum(probs)
    return tuple(p / total for p in probs) if total > 0 else None


def classify_query(query: str, llm_call=None) -> dict:
    """Return {'label', 'method', 'reason', 'probs'}. Never raises; unsure -> COMPLEX."""
    mode = (settings.router_mode or "hybrid").lower()
    if mode in ("heuristic", "hybrid"):
        label, reason = heuristic_classify(query)
        if label:
            probs = _HEURISTIC_PROBS[reason]
            return {"label": choose_level(probs), "method": "heuristic", "reason": reason, "probs": list(probs)}
        if mode == "heuristic":
            return {"label": COMPLEX, "method": "heuristic", "reason": "uncertain->complex", "probs": None}
    if mode == "encoder":
        from secondbrain.routing.encoder_router import encoder_probabilities

        probs, method = encoder_probabilities(query), "encoder"
    else:
        probs, method = llm_probabilities(query, llm_call), "llm"
    if probs:
        return {"label": choose_level(probs), "method": method, "reason": "cumulative_risk",
                "probs": [round(p, 3) for p in probs]}
    return {"label": COMPLEX, "method": "fallback", "reason": "default_complex", "probs": None}
