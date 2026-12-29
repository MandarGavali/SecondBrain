"""The agent workflow (SRS 3.4.3, IEEE paper Algorithm 1).

contextualize -> classify (P1) -> recall_memory -> select_tools (P2)
  level 0 no_search: chat
  level 1 simple:    retrieve -> grade -> generate -> verify
  level 2 complex:   agent -> tools -> monitor -> agent ... -> collect_evidence -> verify
verify (P4 stage 2): deliver, or rewrite and retry once, or abstain and escalate to a person.
"""
import re
import time
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from secondbrain.agent.agent import create_agent
from secondbrain.agent.tools import get_tools
from secondbrain.config import settings
from secondbrain.core.exceptions import GeminiError
from secondbrain.core.logger import get_logger
from secondbrain.graph.checkpointer import get_checkpointer
from secondbrain.graph.state import AdaptiveState
from secondbrain.graph.tool_node import tool_node
from secondbrain.lomcp.predictor import get_index, predict_tools
from secondbrain.lomcp.specs import REQUEST_TOOLS_SCHEMA, schema_tokens, tool_schema
from secondbrain.memory.memory_manager import get_memory_manager
from secondbrain.memory.reflection import filter_active
from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model
from secondbrain.rag.evidence import doc_to_evidence, evidence_to_doc, memory_to_evidence, with_citations
from secondbrain.rag.services.generation_service import generate_grounded_answer
from secondbrain.rag.services.hallucination_checker_service import assess_answer, grade_documents
from secondbrain.rag.services.query_rewriter_service import make_standalone, needs_context, rewrite_query
from secondbrain.rag.services.retrieval_service import retrieve_with_scores
from secondbrain.routing.classifier import (
    COMPLEX, NO_SEARCH, VALID_LABELS, classify_query, heuristic_classify,
)
from secondbrain.utils.text import message_text
from secondbrain.verification.confidence import (
    compute_confidence, decide, label_for, strip_verbal_confidence,
)

logger = get_logger("graph.adaptive")

SEARCH_TOOL = "search_documents"
NO_INFO_MESSAGE = "I couldn't find relevant information in your documents for this question."
SEARCH_DOWN_MESSAGE = "Document search is not available right now, so I can't answer this. Please try again shortly."
FALLBACK_MESSAGE = "I wasn't able to produce an answer. Please try rephrasing your question."
WEAK_NOTE = ("[weak match: these passages may not answer the question. Do not rely on them unless they state the "
             "answer directly; search again with other words or say it was not found.]")
_FIXED_MESSAGES = (NO_INFO_MESSAGE, SEARCH_DOWN_MESSAGE, FALLBACK_MESSAGE)
# The whole reply is one sentence saying that nothing was found (the generation prompt asks for it).
_NOT_FOUND = re.compile(r"\s*((hello|hi|sorry)[!,.]?\s+|i'?m sorry,?\s+(but\s+)?)?i (could not|couldn't|cannot|can't|was unable to) "
                        r"find\b[^.!?\n]*[.!?]?\s*", re.IGNORECASE)
_POOL = ThreadPoolExecutor(max_workers=32, thread_name_prefix="embed")


def abstain_message() -> str:
    return ("I couldn't find a reliable answer to this in the documents, so I won't guess. "
            f"The question has been passed to {settings.review_contact} for review. "
            "You can also rephrase it or upload the document that covers it.")


def _metric(state, key: str, t0: float, phase: str | None = None, **extra) -> dict:
    """Metrics with the node's time added. `phase`: the query state entered (SRS 6.4.4)."""
    m = dict(state.get("metrics") or {})
    if phase and (m.get("states") or [None])[-1] != phase:
        m["states"] = [*(m.get("states") or []), phase]
    m[key] = round(m.get(key, 0) + (time.perf_counter() - t0) * 1000, 1)  # a node can run twice (retry)
    m.update(extra)
    return m


def new_turn_input(query: str, user_id: str) -> dict:
    """Initial state for one turn. Resets every per-turn field (state is checkpointed per thread)."""
    return {
        "messages": [("user", query)],
        "user_id": user_id,
        "user_query": query,
        "standalone_query": query,
        "rewritten_query": None,
        "route": None,
        "route_method": None,
        "route_probs": None,
        "memory_context": "",
        "memories": [],
        "selected_tools": [],
        "use_agent": False,
        "tool_fallback": False,
        "agent_steps": 0,
        "evidence": [],
        "answer": None,
        "retries": 0,
        "graded": None,
        "is_grounded": None,
        "groundedness": None,
        "verification_reason": None,
        "confidence_score": None,
        "confidence_label": None,
        "abstained": False,
        "needs_review": False,
        "draft_answer": None,
        "metrics": {"states": ["Received"]},
    }


def _history(state: AdaptiveState) -> list:
    """The conversation before the current user message."""
    msgs = state.get("messages") or []
    start = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=0)
    return msgs[:start]


def _query(state: AdaptiveState) -> str:
    return state.get("standalone_query") or state["user_query"]


# ------------------------------------------------------------------ understand the question
def contextualize_node(state: AdaptiveState) -> dict:
    """Follow-up questions ("and for interns?") are resolved from the session history."""
    t0 = time.perf_counter()
    query, history = state["user_query"], _history(state)
    if heuristic_classify(query)[0] == NO_SEARCH or not needs_context(query, history):
        return {"standalone_query": query}
    try:
        query = make_standalone(query, history)
    except Exception as e:
        logger.warning(f"follow-up could not be resolved, using it as typed: {type(e).__name__}")
    return {"standalone_query": query, "metrics": _metric(state, "t_contextualize_ms", t0)}


def classify_node(state: AdaptiveState) -> dict:
    t0 = time.perf_counter()
    forced = (settings.force_route or "").strip().lower()
    probs = None
    if forced in VALID_LABELS:
        label, method = forced, "forced"
    elif not settings.enable_router:
        label, method = COMPLEX, "disabled"
    else:
        query, mode, early = _query(state), settings.router_mode, []
        if mode == "llm" or (mode == "hybrid" and heuristic_classify(query)[0] is None):
            # embed the question while the router model decides; memory, tool selection and search reuse the vector
            early = [_POOL.submit(lambda: get_embedding_model().embed_query(query))]
        result = classify_query(query)
        wait(early, timeout=settings.llm_timeout_s)  # a failure is handled where the vector is needed
        label, method, probs = result["label"], result["method"], result["probs"]
    logger.info(f"route={label} method={method}")
    return {"route": label, "route_method": method, "route_probs": probs,
            "metrics": _metric(state, "t_classify_ms", t0, "Classified")}


def after_classify(state: AdaptiveState) -> str:
    """A greeting needs neither memory nor documents."""
    return "chat" if state["route"] == NO_SEARCH and state.get("route_method") == "heuristic" else "recall_memory"


def recall_memory_node(state: AdaptiveState) -> dict:
    if not settings.enable_memory:
        return {}
    t0 = time.perf_counter()
    uid = state.get("user_id") or "default"
    context, memories = "", []
    try:
        mm = get_memory_manager()
        active = filter_active(mm.get_long_term(user_id=uid, query=_query(state)), uid)
        if active["results"]:
            context = mm.format_memories(active)
            memories = [memory_to_evidence(m) for m in active["results"]]
    except Exception as e:  # memory must never break answering
        logger.warning(f"recall_memory failed, continuing without memory: {type(e).__name__}")
    return {"memory_context": context, "memories": memories, "metrics": _metric(state, "t_memory_ms", t0)}


def chat_node(state: AdaptiveState) -> dict:
    from secondbrain.agents.chat_agent import run_chat_agent

    t0 = time.perf_counter()
    answer = run_chat_agent(query=state["user_query"], history=_history(state),
                            memory=state.get("memory_context") or "")
    return {"answer": message_text(answer), "metrics": _metric(state, "t_chat_ms", t0, "Generating")}


# ------------------------------------------------------------------ P2: tools
def select_tools_node(state: AdaptiveState) -> dict:
    """LO-MCP: decide which tool schemas are exposed for this question."""
    t0 = time.perf_counter()
    all_names = [t.name for t in get_tools()]
    names, use_agent, extra = all_names, state["route"] == COMPLEX, {}
    if settings.enable_lomcp:
        try:
            info = predict_tools(_query(state))
            names = info["names"] or all_names
            selected = info["tokens_selected"]
            if len(names) < len(all_names):
                selected += schema_tokens(REQUEST_TOOLS_SCHEMA)
            extra = {"schema_tokens_full": info["tokens_full"], "schema_tokens_selected": selected}
            # "List my documents" is an easy question, but searching the text cannot answer it.
            lead = info["scores"].get(info["best"], 0) - info["scores"].get(SEARCH_TOOL, 0)
            use_agent = use_agent or (info["best"] != SEARCH_TOOL and lead >= settings.lomcp_margin
                                      and not settings.force_route)
        except Exception as e:
            logger.warning(f"LO-MCP prediction failed, exposing all tools: {type(e).__name__}")
    return {"selected_tools": names, "use_agent": use_agent,
            "metrics": _metric(state, "t_select_tools_ms", t0, tools_selected=names, **extra)}


def after_select_tools(state: AdaptiveState) -> str:
    return "agent" if state.get("use_agent") else "retrieve"


@lru_cache(maxsize=32)
def _agent_for(names: tuple):
    tools = get_tools()
    if len(names) >= len(tools):
        return create_agent([tool_schema(t) for t in tools])
    return create_agent([*get_index().schemas(names), REQUEST_TOOLS_SCHEMA])


def agent_node(state: AdaptiveState) -> dict:
    t0 = time.perf_counter()
    all_names = tuple(t.name for t in get_tools())
    names = tuple(state.get("selected_tools") or all_names)
    payload = {"messages": state["messages"], "memory_context": state.get("memory_context") or ""}
    response = _agent_for(names).invoke(payload)

    fallback = bool(state.get("tool_fallback"))
    wanted = {tc["name"] for tc in getattr(response, "tool_calls", None) or []}
    if not fallback and len(names) < len(all_names) and wanted - set(names):
        logger.info("LO-MCP fallback: the agent asked for a tool that was not exposed; loading the full manifest")
        names, fallback = all_names, True
        response = _agent_for(names).invoke(payload)

    steps = (state.get("agent_steps") or 0) + 1
    return {"messages": [response], "agent_steps": steps, "selected_tools": list(names), "tool_fallback": fallback,
            "metrics": _metric(state, "t_agent_ms", t0, None if getattr(response, "tool_calls", None) else "Generating",
                               agent_steps=steps, tool_fallback=fallback)}


def agent_decision(state: AdaptiveState) -> str:
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None) and (state.get("agent_steps") or 0) < settings.max_agent_steps:
        return "tools"
    return "done"


def monitor_node(state: AdaptiveState) -> dict:
    """Runtime confidence of the intermediate steps, without a model call.

    Each search step is rated by its best similarity. After a weak step the agent is told that the passages may not
    answer the question, so it does not build on them; after two weak steps in a row the loop ends.
    """
    t0 = time.perf_counter()
    steps = list((state.get("metrics") or {}).get("step_confidence") or [])
    replaced = []
    for m in reversed(state["messages"]):  # the results of the last tool call(s)
        if not isinstance(m, ToolMessage):
            break
        if isinstance(m.artifact, list):
            top = max((e.get("score") or 0.0 for e in m.artifact if isinstance(e, dict)), default=0.0)
            steps.append(round(top, 3))
            if top < settings.step_min_sim and settings.enable_verify:
                replaced.append(ToolMessage(content=f"{WEAK_NOTE}\n{message_text(m.content)}", artifact=m.artifact,
                                            tool_call_id=m.tool_call_id, name=m.name, id=m.id))
    return {"messages": replaced, "metrics": _metric(state, "t_tools_ms", t0, "Retrieving", step_confidence=steps)}


def after_monitor(state: AdaptiveState) -> str:
    last_two = ((state.get("metrics") or {}).get("step_confidence") or [])[-2:]
    weak = len(last_two) == 2 and all(c < settings.step_min_sim for c in last_two)
    return "collect_evidence" if weak and settings.enable_verify else "agent"


def _merge(*groups: list[dict]) -> list[dict]:
    out, seen = [], set()
    for e in (e for g in groups for e in g):
        key = (e.get("doc_id") or e.get("document"), e.get("page"), e.get("chunk_id"), e["text"][:80])
        if key not in seen:
            seen.add(key)
            out.append(e)
    return out


def _turn_tool_messages(state: AdaptiveState) -> list[ToolMessage]:
    return [m for m in (state.get("messages") or [])[len(_history(state)):] if isinstance(m, ToolMessage)]


def collect_evidence_node(state: AdaptiveState) -> dict:
    artifacts = [m.artifact for m in _turn_tool_messages(state) if isinstance(getattr(m, "artifact", None), list)]
    evidence = _merge(*[[e for e in a if isinstance(e, dict) and "text" in e] for a in artifacts])
    last = state["messages"][-1]
    answer = ""
    if isinstance(last, AIMessage) and not getattr(last, "tool_calls", None):
        answer = strip_verbal_confidence(message_text(last.content).strip())
    return {"evidence": evidence, "answer": answer}


def after_collect(state: AdaptiveState) -> str:
    if not state.get("answer"):  # step limit reached before the agent answered
        return "generate" if state.get("evidence") else "retrieve"
    if settings.enable_verify and not _turn_tool_messages(state):
        return "retrieve"  # answered without looking anything up: do not trust it
    return "verify"


# ------------------------------------------------------------------ retrieve, grade, generate
def retrieve_node(state: AdaptiveState) -> dict:
    t0 = time.perf_counter()
    retrying = (state.get("retries") or 0) > 0
    query = state.get("rewritten_query") or _query(state)
    kept = [e for e in state.get("evidence") or [] if e.get("relevant")]  # good passages of the first try
    try:
        pairs = retrieve_with_scores(query=query, k=settings.retry_k if retrying else settings.simple_k)
    except Exception as e:
        logger.warning(f"retrieval failed: {type(e).__name__}")
        return {"evidence": kept, "answer": None if kept else SEARCH_DOWN_MESSAGE,
                "metrics": _metric(state, "t_retrieve_ms", t0, "Retrieving", retrieval_failed=True)}
    return {"evidence": _merge(kept, [doc_to_evidence(doc, score) for doc, score in pairs]), "answer": None,
            "metrics": _metric(state, "t_retrieve_ms", t0, "Retrieving")}


def grade_node(state: AdaptiveState) -> dict:
    """Grade passages before generating. On the first try GRADE_MODE=combined leaves this to `verify`, which
    grades and checks groundedness in one model call to stay within the latency budget."""
    evidence = state.get("evidence") or []
    if not settings.enable_verify or not evidence:
        return {}
    if settings.grade_mode != "separate" and not state.get("retries"):
        return {}
    t0 = time.perf_counter()
    try:
        relevant = set(grade_documents(_query(state), [evidence_to_doc(e) for e in evidence]))
    except Exception as e:
        logger.warning(f"grading failed, using all passages: {type(e).__name__}")
        return {"graded": None}
    return {"evidence": [{**e, "relevant": i in relevant} for i, e in enumerate(evidence)], "graded": len(relevant),
            "metrics": _metric(state, "t_grade_ms", t0)}


def after_grade(state: AdaptiveState) -> str:
    if state.get("answer") == SEARCH_DOWN_MESSAGE:
        return "finalize"
    if state.get("graded") == 0 and not state.get("memories"):  # nothing useful: do not generate from it
        return "rewrite" if (state.get("retries") or 0) < settings.max_retries else "abstain"
    return "generate"


def generate_node(state: AdaptiveState) -> dict:
    t0 = time.perf_counter()
    evidence = state.get("evidence") or []
    if state.get("graded") is not None:
        evidence = [e for e in evidence if e.get("relevant")]
    memory = state.get("memory_context") or ""
    if not evidence and not memory:
        return {"answer": NO_INFO_MESSAGE, "metrics": _metric(state, "t_generate_ms", t0, "Generating")}
    answer = generate_grounded_answer(query=_query(state), documents=[evidence_to_doc(e) for e in evidence],
                                      history=_history(state), memory=memory)
    return {"answer": strip_verbal_confidence(answer), "metrics": _metric(state, "t_generate_ms", t0, "Generating")}


# ------------------------------------------------------------------ P4 stage 2: confidence gate
def verify_node(state: AdaptiveState) -> dict:
    """C = w1*s_top + w2*r + w3*g over the retrieved passages and the memories the answer relies on."""
    t0 = time.perf_counter()
    evidence, memories = state.get("evidence") or [], state.get("memories") or []
    answer = state.get("answer") or ""

    def out(**kw):
        return {"metrics": _metric(state, "t_verify_ms", t0, "Verified"), "draft_answer": answer, **kw}

    if not settings.enable_verify:
        return out(confidence_label=None, confidence_score=None, is_grounded=None)
    agent_without_passages = not evidence and bool(_turn_tool_messages(state))  # e.g. only list_documents
    if answer in _FIXED_MESSAGES or not answer or agent_without_passages or not (evidence or memories):
        return out(confidence_label="N/A", confidence_score=None, is_grounded=None)
    if _NOT_FOUND.fullmatch(answer):  # no claims, so g = 0 without a model call; the retry grades the passages again
        score = compute_confidence([e["score"] for e in evidence if e.get("score") is not None], 0.0, 0)
        return out(evidence=[{**e, "relevant": True} for e in evidence], groundedness=0.0, is_grounded=False,
                   verification_reason="the draft says that nothing was found", confidence_score=score,
                   confidence_label=label_for(score))

    passages = evidence + memories
    relevant, g, reason = None, None, None
    try:
        ids, g, reason = assess_answer(_query(state), answer, [evidence_to_doc(e) for e in passages])
        chosen = set(ids)
        used_memories = [m for i, m in enumerate(memories, start=len(evidence)) if i in chosen]
        if state.get("graded") is None:
            evidence = [{**e, "relevant": i in chosen} for i, e in enumerate(evidence)]
        evidence = evidence + [{**m, "relevant": True} for m in used_memories]
        relevant = sum(1 for e in evidence if e.get("relevant"))
        if relevant == 0:
            g = 0.0  # nothing relevant to be grounded in, whatever the model says about "I could not find it"
    except Exception as e:
        logger.warning(f"answer assessment failed, using retrieval scores only: {type(e).__name__}")
    score = compute_confidence([e["score"] for e in evidence if e.get("score") is not None], g, relevant)
    return out(evidence=evidence, groundedness=g, is_grounded=None if g is None else g >= 0.5,
               verification_reason=reason, confidence_score=score, confidence_label=label_for(score))


def verify_decision(state: AdaptiveState) -> str:
    if not settings.enable_verify or state.get("confidence_score") is None:
        return "deliver"
    return decide(state.get("is_grounded"), state["confidence_score"], state.get("retries") or 0)


def rewrite_node(state: AdaptiveState) -> dict:
    t0 = time.perf_counter()
    query = _query(state)
    try:
        rewritten = rewrite_query(query, state.get("evidence"))
    except GeminiError:
        rewritten = query  # still retry with more passages
    return {"rewritten_query": rewritten, "retries": (state.get("retries") or 0) + 1, "graded": None,
            "metrics": _metric(state, "t_rewrite_ms", t0)}


def abstain_node(state: AdaptiveState) -> dict:
    logger.info(f"Abstaining: grounded={state.get('is_grounded')} score={state.get('confidence_score')}")
    return {"answer": abstain_message(), "abstained": True, "needs_review": True, "confidence_label": "Low"}


def finalize_node(state: AdaptiveState) -> dict:
    t0 = time.perf_counter()
    answer = (state.get("answer") or "").strip() or FALLBACK_MESSAGE
    if settings.enable_verify and not state.get("abstained") and answer not in _FIXED_MESSAGES:
        answer = with_citations(answer, state.get("evidence") or [])
    msgs = state.get("messages") or []
    last = msgs[-1] if msgs else None
    new_msgs: list = []

    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        # step limit hit with a dangling tool call: close it so the history stays valid for Gemini
        for tc in last.tool_calls:
            new_msgs.append(ToolMessage(content="Skipped: step limit reached.", tool_call_id=tc["id"]))
        new_msgs.append(AIMessage(content=answer))
    elif isinstance(last, AIMessage) and last.id:
        if message_text(last.content).strip() != answer:
            new_msgs.append(AIMessage(content=answer, id=last.id))  # same id -> replaces the message
    else:
        new_msgs.append(AIMessage(content=answer))

    if settings.enable_memory and not settings.enable_aam and not state.get("abstained"):
        try:  # baseline behaviour: synchronous per-turn memory write
            get_memory_manager().extract_and_save_memory(
                user_id=state.get("user_id") or "default",
                user_message=state["user_query"],
                assistant_message=answer,
            )
        except Exception as e:
            logger.warning(f"per-turn memory save failed: {type(e).__name__}")

    return {"answer": answer, "messages": new_msgs, "metrics": _metric(state, "t_finalize_ms", t0, "Escalated" if state.get("abstained") else "Delivered")}


# ------------------------------------------------------------------ graph
def create_adaptive_graph(checkpointer=None):
    b = StateGraph(AdaptiveState)
    for name, node in {
        "contextualize": contextualize_node, "classify": classify_node, "recall_memory": recall_memory_node,
        "chat": chat_node, "select_tools": select_tools_node, "agent": agent_node, "tools": tool_node,
        "monitor": monitor_node,
        "collect_evidence": collect_evidence_node, "retrieve": retrieve_node, "grade": grade_node,
        "generate": generate_node, "verify": verify_node, "rewrite": rewrite_node, "abstain": abstain_node,
        "finalize": finalize_node,
    }.items():
        b.add_node(name, node)

    b.add_edge(START, "contextualize")
    b.add_edge("contextualize", "classify")
    b.add_conditional_edges("classify", after_classify, ["chat", "recall_memory"])
    b.add_conditional_edges("recall_memory", lambda s: "chat" if s["route"] == NO_SEARCH else "select_tools",
                            ["chat", "select_tools"])
    b.add_edge("chat", "finalize")
    b.add_conditional_edges("select_tools", after_select_tools, ["agent", "retrieve"])
    b.add_conditional_edges("agent", agent_decision, {"tools": "tools", "done": "collect_evidence"})
    b.add_edge("tools", "monitor")
    b.add_conditional_edges("monitor", after_monitor, ["agent", "collect_evidence"])
    b.add_conditional_edges("collect_evidence", after_collect, ["generate", "retrieve", "verify"])
    b.add_edge("retrieve", "grade")
    b.add_conditional_edges("grade", after_grade, ["generate", "rewrite", "abstain", "finalize"])
    b.add_edge("generate", "verify")
    b.add_conditional_edges(
        "verify", verify_decision, {"deliver": "finalize", "retry": "rewrite", "abstain": "abstain"}
    )
    b.add_edge("rewrite", "retrieve")
    b.add_edge("abstain", "finalize")
    b.add_edge("finalize", END)

    return b.compile(checkpointer=checkpointer if checkpointer is not None else get_checkpointer())
