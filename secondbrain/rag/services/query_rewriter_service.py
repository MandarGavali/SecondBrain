import re

from langchain_core.messages import AIMessage

from secondbrain.rag.llm.gemini_llm import UNTRUSTED_NOTE, _recent, ask_llm

_FOLLOW_UP = re.compile(
    r"\b(it|its|they|them|their|those|these|this one|that one|he|she|his|her|the same|the above|previous|earlier)\b"
    r"|^\s*(and|also|then|but|what about|how about|why|which one|what else|tell me more|explain more|more)\b",
    re.IGNORECASE,
)


def rewrite_query(query: str, evidence: list[dict] | None = None) -> str:
    """Rewrite(q, E): a new wording, given the passages that did not answer it. Used at most once per turn."""
    found = "\n".join(f'<document name="{e.get("document")}">{e["text"][:200].replace("</document>", "")}</document>'
                      for e in (evidence or [])[:4])
    return ask_llm("Rewrite this question so that a semantic search over an organization's documents finds better "
                   "passages. Use the words a policy or manual would use and keep the meaning. Do not answer it. "
                   "Return only the rewritten question.\n\n"
                   + (f"The first search found only these passages, which did not answer it, so use other terms. "
                      f"{UNTRUSTED_NOTE}\n{found}\n\n" if found else "")
                   + f"Question: {query}") or query


def needs_context(query: str, history: list) -> bool:
    """True for follow-ups that cannot be understood without the conversation ("and for interns?")."""
    if not any(isinstance(m, AIMessage) for m in history or []):
        return False
    return bool(_FOLLOW_UP.search(query)) or len(query.split()) <= 3


def make_standalone(query: str, history: list) -> str:
    """Resolve a follow-up question from the session history."""
    lines = "\n".join(f"{'Assistant' if isinstance(m, AIMessage) else 'User'}: {m.content[:600]}"
                      for m in _recent(history))
    return ask_llm("Rewrite the last user message as one self-contained question, using the conversation to replace "
                   "pronouns and missing words. If it already stands alone or is only a greeting or thanks, return it "
                   f"unchanged. Return only the question.\n\nConversation:\n{lines}\n\nLast message: {query}") or query
