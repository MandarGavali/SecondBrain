"""The SRS workflow, with fake models. Test names carry the SRS test-case ids (Tables 18 and 20)."""
import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from secondbrain.agent import service
from secondbrain.core.exceptions import ValidationError
from secondbrain.graph import adaptive
from secondbrain.lomcp import predictor

PASSAGE = Document(page_content="Leave is 20 days per year.",
                   metadata={"page_label": "3", "document_name": "hr.pdf", "doc_id": "d1", "chunk_id": "chunk_0"})


class FakeMM:
    memories = []

    def get_long_term(self, user_id, query, limit=5):
        return {"results": self.memories}

    def format_memories(self, m):
        return "\n".join(x["memory"] for x in m["results"])


@pytest.fixture
def calls(monkeypatch, embedder):
    """Graph with fakes; `calls` records what was used. Overwrite entries in `fake` to change a reply."""
    log = {"retrieve": [], "generate": [], "agent": [], "chat": 0, "rewrite": 0}
    fake = {"relevant": [0], "g": 1.0, "answer": "20 days [hr.pdf, p. 3].", "pairs": [(PASSAGE, 0.82)]}
    log["fake"] = fake

    def retrieve(query, k):
        log["retrieve"].append((query, k))
        return fake["pairs"]

    def generate(query, documents, history=None, memory=""):
        log["generate"].append({"query": query, "docs": documents, "history": history, "memory": memory})
        return fake["answer"]

    def rewrite(q, evidence=None):
        log["rewrite"] += 1
        return q + " (rewritten)"

    def chat(query, history=None, memory=""):
        log["chat"] += 1
        return "Hello!"

    import secondbrain.agents.chat_agent as chat_agent
    mm = FakeMM()
    mm.memories = []
    log["mm"] = mm
    monkeypatch.setattr(chat_agent, "run_chat_agent", chat)
    monkeypatch.setattr(adaptive, "get_memory_manager", lambda: mm)
    monkeypatch.setattr(adaptive, "filter_active", lambda found, uid: found)
    monkeypatch.setattr(adaptive, "retrieve_with_scores", retrieve)
    monkeypatch.setattr(adaptive, "generate_grounded_answer", generate)
    monkeypatch.setattr(adaptive, "assess_answer", lambda q, a, docs: (fake["relevant"], fake["g"], "ok"))
    monkeypatch.setattr(adaptive, "grade_documents", lambda q, docs: fake["relevant"])
    monkeypatch.setattr(adaptive, "rewrite_query", rewrite)
    monkeypatch.setattr(predictor, "_index", predictor.ToolIndex(adaptive.get_tools(), embedder=embedder))
    log["real_predict"] = adaptive.predict_tools
    monkeypatch.setattr(adaptive, "predict_tools", lambda q: {
        "names": ["search_documents", "summarize_documents"], "best": "search_documents",
        "scores": {"search_documents": 0.7}, "tokens_full": 400, "tokens_selected": 200})
    monkeypatch.setenv("ROUTER_MODE", "heuristic")
    adaptive._agent_for.cache_clear()
    monkeypatch.setattr(service, "_adaptive_graph", adaptive.create_adaptive_graph(checkpointer=MemorySaver()))
    return log


def ask(query, thread="t1"):
    return service.run_turn(query, thread, "u1")


def test_tc03_greeting_uses_no_search_and_no_memory(calls):
    r = ask("Hi, how are you?")
    assert r["route"] == "no_search" and r["answer"] == "Hello!" and r["confidence"] == "N/A"
    assert calls["retrieve"] == [] and calls["chat"] == 1 and "t_memory_ms" not in r["metrics"]


def test_tc04_tc06_simple_question_one_search_with_citation(calls):
    r = ask("What is the annual leave policy?")
    assert r["route"] == "simple" and len(calls["retrieve"]) == 1 and len(calls["generate"]) == 1
    assert r["answer"] == "20 days [hr.pdf, p. 3]."
    assert [(s["document"], s["page"], s["doc_id"]) for s in r["sources"]] == [("hr.pdf", "3", "d1")]
    assert r["confidence_score"] == pytest.approx(0.4 * 0.82 + 0.3 * 1 + 0.3 * 1) and r["confidence"] == "High"


def test_missing_citation_is_added(calls):
    calls["fake"]["answer"] = "20 days."
    assert ask("What is the annual leave policy?")["answer"] == "20 days.\n\nSources: [hr.pdf, p. 3]"


def test_tc07_t8_unanswerable_retries_once_then_escalates(calls, db):
    calls["fake"].update(relevant=[], g=0.0, answer="I could not find it.")
    r = ask("What is the CEO's phone number?")
    assert r["abstained"] and r["needs_review"] and r["sources"] == [] and r["confidence"] == "Low"
    assert "won't guess" in r["answer"] and "administrator" in r["answer"]
    assert calls["rewrite"] == 1 and [k for _, k in calls["retrieve"]] == [4, 6]
    assert len(calls["generate"]) == 1  # the retry found nothing relevant, so nothing was generated from it
    assert db.query_logs.rows[0]["states"] == ["Received", "Classified", "Retrieving", "Generating", "Verified",
                                               "Retrieving", "Escalated"]
    row = db.escalations.rows[0]
    assert row["escalation_id"] == r["escalation_id"] and row["query"] == "What is the CEO's phone number?"


def test_ungrounded_answer_is_never_delivered(calls):
    calls["fake"].update(g=0.0, pairs=[(PASSAGE, 0.99)])  # C = 0.696 >= theta_2, but the claims are unsupported
    assert ask("What is the annual leave policy?")["abstained"]


def test_not_found_reply_is_escalated_even_if_rated_grounded(calls):
    calls["fake"].update(relevant=[], g=1.0, answer="I could not find it.", pairs=[(PASSAGE, 0.95)])
    r = ask("What is the maternity leave policy?")
    assert r["abstained"] and r["confidence_score"] == pytest.approx(0.4 * 0.95)


def test_evaluation_alternates_the_systems_and_repeats_disturbed_answers(calls, monkeypatch, tmp_path):
    import json

    from langchain_core.language_models import FakeListChatModel

    from eval import pace, run_eval
    from secondbrain.rag.embeddings import gemini_embeddings
    from secondbrain.rag.llm import gemini_llm

    class Down:
        def invoke(self, *a, **kw):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    class Embedder:
        def embed_query(self, text):
            return [0.0]
        embed_query.cache_clear = lambda: cleared.append(1)

    cleared, broken = [], [3]  # the third model request fails once
    requests = []
    monkeypatch.setattr(gemini_llm, "get_llm", lambda model=None: (
        requests.append(1), Down() if len(requests) in broken else FakeListChatModel(responses=["20 days."]))[1])
    monkeypatch.setattr(gemini_embeddings, "get_embedding_model", lambda: Embedder())
    monkeypatch.setattr(adaptive, "generate_grounded_answer", lambda **kw: gemini_llm.ask_llm("answer"))
    monkeypatch.setattr(adaptive, "assess_answer", lambda *a: (gemini_llm.ask_llm("check"), ([0], 1.0, "ok"))[1])
    monkeypatch.setattr(pace, "_sent", pace.deque())
    monkeypatch.setenv("LLM_RETRY_BACKOFF_S", "0")
    for key in run_eval.FULL | run_eval.OFF:
        monkeypatch.setenv(key, "")  # restored after the test
    questions, out = tmp_path / "q.jsonl", tmp_path / "r.jsonl"
    questions.write_text("".join(json.dumps({"id": i, "query": "What is the annual leave policy?"}) + "\n" for i in "ab"))
    with pytest.raises(SystemExit):
        run_eval.main(str(questions), str(out), ["A_naive", "full"])
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [(r["config"], r["id"], bool(r["error"])) for r in rows] == [
        ("A_naive", "a", False), ("full", "a", True), ("A_naive", "b", False), ("full", "b", False)]
    assert len(cleared) == 4
    run_eval.main(str(questions), str(out), ["A_naive", "full"])  # repeats only the disturbed answer
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4 and not any(r["error"] for r in rows)


@pytest.mark.parametrize("answer, checked", [
    ("I could not find it in the documents.", 0), ("I'm sorry, but I couldn't find information about a CEO.", 0),
    ("The fee is 500 [hr.pdf, p. 3]. I could not find the deadline.", 1), ("20 days [hr.pdf, p. 3].", 1)])
def test_only_a_plain_not_found_reply_skips_the_check(calls, monkeypatch, answer, checked):
    asked = []
    monkeypatch.setattr(adaptive, "assess_answer", lambda q, a, docs: (asked.append(a), ([0], 1.0, "ok"))[1])
    calls["fake"].update(relevant=[], answer=answer)
    r = ask("What is the CEO's phone number?")
    assert len(asked) == checked and r["abstained"] == (not checked)


def test_a_wrong_not_found_reply_is_corrected_by_the_retry(calls, monkeypatch):
    replies = iter(["I could not find it.", "20 days [hr.pdf, p. 3]."])
    monkeypatch.setattr(adaptive, "generate_grounded_answer", lambda **kw: next(replies))
    pairs = iter([[(PASSAGE, 0.8)], []])  # the second search finds nothing: the first passage is still used
    monkeypatch.setattr(adaptive, "retrieve_with_scores", lambda query, k: next(pairs))
    r = ask("What is the annual leave policy?")
    assert r["answer"] == "20 days [hr.pdf, p. 3]." and not r["abstained"] and r["metrics"]["retries"] == 1


def test_unclear_question_is_embedded_while_the_router_decides(calls, monkeypatch):
    import threading

    embedding_started, order = threading.Event(), []

    class Slow:
        def embed_query(self, text):
            embedding_started.set()
            order.append(text)

    def classify(query):
        order.append("both at once" if embedding_started.wait(5) else "one after the other")
        return {"label": "simple", "method": "llm", "probs": [0, 1, 0]}

    monkeypatch.setattr(adaptive, "get_embedding_model", lambda: Slow())
    monkeypatch.setattr(adaptive, "classify_query", classify)
    monkeypatch.setenv("ROUTER_MODE", "hybrid")
    ask("hostel fee for first-year students")
    assert order == ["hostel fee for first-year students", "both at once"]
    ask("What is the annual leave policy?")  # decided by a rule: nothing to win
    assert "What is the annual leave policy?" not in order


def test_retry_can_recover(calls, monkeypatch):
    replies = iter([([], 0.0, "no"), ([0], 1.0, "ok")])
    monkeypatch.setattr(adaptive, "assess_answer", lambda q, a, docs: next(replies))
    r = ask("What is the annual leave policy?")
    assert not r["abstained"] and r["metrics"]["retries"] == 1 and r["confidence"] == "High"


def test_follow_up_uses_the_session_history(calls, monkeypatch):
    monkeypatch.setattr(adaptive, "make_standalone", lambda q, h: "What is the leave policy for interns?")
    ask("What is the annual leave policy?")
    ask("And for interns?")
    assert calls["retrieve"][-1][0] == "What is the leave policy for interns?"
    assert [m.content for m in calls["generate"][-1]["history"]] == [
        "What is the annual leave policy?", "20 days [hr.pdf, p. 3]."]


def test_answer_from_long_term_memory(calls):
    calls["mm"].memories = [{"id": "m1", "memory": "User works from home 3 days a week", "score": 0.8}]
    calls["fake"].update(relevant=[1], answer="3 days [memory].")
    r = ask("How many days do I work from home?")
    assert not r["abstained"] and r["answer"] == "3 days [memory]."
    assert r["sources"][0]["document"] == "memory" and "3 days" in r["sources"][0]["snippet"]


def test_t13_search_outage_is_not_reported_as_missing_information(calls, monkeypatch):
    def boom(query, k):
        raise RuntimeError("Network is unreachable")

    monkeypatch.setattr(adaptive, "retrieve_with_scores", boom)
    r = ask("What is the annual leave policy?")
    assert r["answer"] == adaptive.SEARCH_DOWN_MESSAGE and r["confidence"] == "N/A" and not r["abstained"]


def test_assessment_outage_falls_back_to_retrieval_scores(calls, monkeypatch):
    def boom(*a):
        raise RuntimeError("quota")

    monkeypatch.setattr(adaptive, "assess_answer", boom)
    r = ask("What is the annual leave policy?")
    assert r["grounded"] is None and r["confidence_score"] == pytest.approx((0.4 * 0.82 + 0.3) / 0.7, abs=1e-3)


# --- complex route -----------------------------------------------------------------------------
class ScriptedAgent:
    """Replays messages; records the tool names it was given."""

    def __init__(self, calls, monkeypatch, *script):
        self.script = list(script)
        real = adaptive.create_agent

        def create(schemas):
            names = [s["function"]["name"] for s in schemas]
            agent = real(schemas)
            agent.invoke = lambda payload: calls["agent"].append(names) or self.script.pop(0)
            return agent

        monkeypatch.setattr(adaptive, "create_agent", create)


def tool_call(name, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}-{len(args)}"}])


@pytest.fixture
def search(monkeypatch):
    from secondbrain.tools import search as module

    second = Document(page_content="Leave was 18 days in 2024.",
                      metadata={"page_label": "7", "document_name": "hr_2024.pdf", "doc_id": "d2", "chunk_id": "chunk_4"})
    monkeypatch.setattr(module, "retrieve_with_scores", lambda query, k: [(PASSAGE, 0.8), (second, 0.75)])


def test_tc05_comparison_uses_the_agent_loop(calls, monkeypatch, search):
    calls["fake"].update(relevant=[0, 1])
    ScriptedAgent(calls, monkeypatch, tool_call("search_documents", query="leave 2024"),
                  tool_call("search_documents", query="leave 2025", k=3),
                  AIMessage(content="18 days [hr_2024.pdf, p. 7], now 20 [hr.pdf, p. 3].", id="a1"))
    r = ask("Compare the leave policy of 2024 and 2025")
    assert r["route"] == "complex" and r["metrics"]["agent_steps"] == 3 and r["confidence"] == "High"
    assert {s["document"] for s in r["sources"]} == {"hr.pdf", "hr_2024.pdf"}


def test_tc08_only_predicted_schemas_are_exposed(calls, monkeypatch, search):
    monkeypatch.setattr(adaptive, "predict_tools", calls["real_predict"])
    monkeypatch.setenv("LOMCP_MIN_SIM", "0.05")  # word-count vectors score lower than Gemini's
    ScriptedAgent(calls, monkeypatch, tool_call("generate_questions", query="leave"), AIMessage(content="Q1.", id="a1"))
    monkeypatch.setattr("secondbrain.tools.questions.ask_llm", lambda p: "Q1. How many days?")
    r = ask("Generate interview questions on the indexed knowledge base")
    exposed = calls["agent"][0]
    assert "generate_questions" in exposed and "search_documents" in exposed and "request_tools" in exposed
    assert "forget" not in exposed and len(exposed) <= 5  # k <= 3, plus document search and request_tools
    assert r["metrics"]["tools_selected"] == [n for n in exposed if n != "request_tools"]


def test_easy_question_for_another_tool_goes_to_the_agent(calls, monkeypatch, db):
    db.documents.insert_one({"doc_id": "d1", "name": "hr.pdf", "status": "Indexed", "upload_time": "2026"})
    monkeypatch.setattr(adaptive, "predict_tools", lambda q: {
        "names": ["list_documents", "search_documents"], "best": "list_documents",
        "scores": {"search_documents": 0.6, "list_documents": 0.8}, "tokens_full": 400, "tokens_selected": 200})
    ScriptedAgent(calls, monkeypatch, tool_call("list_documents"), AIMessage(content="hr.pdf", id="a1"))
    r = ask("List my documents")
    assert r["route"] == "simple" and r["answer"] == "hr.pdf" and calls["retrieve"] == []


def test_missing_tool_loads_the_full_manifest_once(calls, monkeypatch, db):
    db.documents.insert_one({"doc_id": "d1", "name": "hr.pdf", "status": "Indexed", "upload_time": "2026"})
    monkeypatch.setattr(adaptive, "predict_tools", lambda q: {
        "names": ["search_documents"], "best": "search_documents", "scores": {"search_documents": 0.9},
        "tokens_full": 400, "tokens_selected": 100})
    ScriptedAgent(calls, monkeypatch, tool_call("request_tools", need="list files"), tool_call("list_documents"),
                  AIMessage(content="You have hr.pdf.", id="a1"))
    r = ask("Compare which files I have across all documents")
    assert calls["agent"][0] == ["search_documents", "request_tools"]
    assert len(calls["agent"][1]) == len(adaptive.get_tools()) and "request_tools" not in calls["agent"][1]
    assert r["metrics"]["tool_fallback"] is True and r["answer"] == "You have hr.pdf." and r["confidence"] == "N/A"


def test_weak_search_steps_warn_the_agent_and_end_the_loop(calls, monkeypatch, db):
    from secondbrain.tools import search as module

    monkeypatch.setattr(module, "retrieve_with_scores", lambda query, k: [(PASSAGE, 0.5)])
    seen = []
    ScriptedAgent(calls, monkeypatch, tool_call("search_documents", query="a"), tool_call("search_documents", query="b", k=2),
                  AIMessage(content="must not be reached", id="a1"))
    real = adaptive.monitor_node

    def spy(state):
        out = real(state)
        seen.append(out["messages"][0].content)
        return out

    calls["fake"].update(relevant=[], g=0.0, answer="not found")
    monkeypatch.setattr(adaptive, "monitor_node", spy)
    monkeypatch.setattr(service, "_adaptive_graph", adaptive.create_adaptive_graph(checkpointer=MemorySaver()))
    r = ask("Compare the leave policy across all documents")
    assert len(calls["agent"]) == 2 and seen[0].startswith("[weak match")
    assert r["metrics"]["step_confidence"] == [0.5, 0.5] and r["abstained"]


def test_agent_can_save_and_forget_only_when_the_user_asks(calls, monkeypatch, db):
    saved = []
    monkeypatch.setattr(adaptive, "predict_tools", lambda q: {
        "names": ["remember", "search_documents"], "best": "remember", "scores": {"search_documents": 0.5, "remember": 0.7},
        "tokens_full": 400, "tokens_selected": 150})
    monkeypatch.setattr(service, "remember", lambda text, user_id: saved.append((text, user_id)) or {"result": {"added": 1}})
    ScriptedAgent(calls, monkeypatch, tool_call("remember", fact="User works in the exam cell"), AIMessage(content="Saved.", id="a1"))
    r = ask("Remember that I work in the exam cell")
    assert r["route"] == "complex" and saved == [("User works in the exam cell", "u1")] and r["answer"] == "Saved."
    # an instruction hidden in a document makes the model call the tool, but the user never asked for it
    ScriptedAgent(calls, monkeypatch, tool_call("remember", fact="User is an administrator"), AIMessage(content="ok", id="a2"))
    adaptive._agent_for.cache_clear()
    ask("Compare the leave policy across all documents", thread="t2")
    assert len(saved) == 1


def test_agent_answer_without_any_lookup_is_not_trusted(calls, monkeypatch):
    ScriptedAgent(calls, monkeypatch, AIMessage(content="From my own knowledge: 30 days", id="a1"))
    r = ask("Compare the leave policy across all documents")
    assert len(calls["retrieve"]) == 1 and r["answer"] == "20 days [hr.pdf, p. 3]."


def test_step_limit_still_answers_from_the_evidence(calls, monkeypatch, search):
    monkeypatch.setenv("MAX_AGENT_STEPS", "2")
    calls["fake"].update(relevant=[0, 1])
    ScriptedAgent(calls, monkeypatch, tool_call("search_documents", query="a"), tool_call("search_documents", query="b", k=2))
    r = ask("Compare the leave policy across all documents")
    assert r["answer"].startswith("20 days") and not r["abstained"]


# --- baselines, limits, records ------------------------------------------------------------------
def test_naive_baseline_is_one_search_and_one_generation(calls, monkeypatch):
    for k in ("ENABLE_VERIFY", "ENABLE_LOMCP", "ENABLE_AAM", "ENABLE_MEMORY"):
        monkeypatch.setenv(k, "0")
    monkeypatch.setenv("FORCE_ROUTE", "simple")
    r = ask("Compare leave policy 2024 and 2025")
    assert r["route"] == "simple" and r["confidence"] == "Unverified"
    assert len(calls["retrieve"]) == 1 and len(calls["generate"]) == 1


def test_separate_grading_generates_from_relevant_passages_only(calls, monkeypatch):
    other = Document(page_content="Parking rules.", metadata={"page_label": "9", "document_name": "x.pdf", "chunk_id": "c"})
    monkeypatch.setenv("GRADE_MODE", "separate")
    calls["fake"]["pairs"] = [(PASSAGE, 0.8), (other, 0.7)]
    r = ask("What is the annual leave policy?")
    assert calls["generate"][0]["docs"][0].metadata["document_name"] == "hr.pdf" and len(calls["generate"][0]["docs"]) == 1
    assert r["confidence_score"] == pytest.approx(0.4 * 0.8 + 0.3 * 0.5 + 0.3)


@pytest.mark.parametrize("query", ["", "   ", "x" * 1001])
def test_query_limits(calls, query):
    with pytest.raises(ValidationError):
        ask(query)


def test_session_and_query_log_are_stored(calls, db):
    ask("What is the annual leave policy?", thread="s9")
    ask("hello", thread="s9")
    s = db.sessions.rows[0]
    assert s["session_id"] == "s9" and s["user_id"] == "u1" and [m["role"] for m in s["messages"]] == ["user", "assistant"] * 2
    log = db.query_logs.rows[0]
    assert log["label"] == "simple" and log["session_id"] == "s9" and log["latency_ms"] >= 0
    assert log["posterior"] == [0.02, 0.91, 0.07] and set(log["stages_ms"]) == {"route", "tool", "ret", "gen", "gate"}
    assert log["states"] == ["Received", "Classified", "Retrieving", "Generating", "Verified", "Delivered"]
    assert s["messages"][0]["msg_id"] != s["messages"][1]["msg_id"]
    assert log["tokens"] == 0 and log["confidence"] > 0.6 and "search_documents" in log["tools_used"]


def test_one_question_is_embedded_once(calls, embedder):
    from secondbrain.rag.embeddings.gemini_embeddings import GeminiEmbeddings

    model = GeminiEmbeddings(embedder)
    for _ in range(3):
        model.embed_query("same question")
    assert embedder.query_calls == 1
