import json

from secondbrain.routing.classifier import choose_level, classify_query, heuristic_classify


def test_heuristics():
    assert heuristic_classify("hi")[0] == "no_search"
    assert heuristic_classify("Compare the leave policy of 2024 and 2025")[0] == "complex"
    assert heuristic_classify("What are the library timings?")[0] == "simple"
    assert heuristic_classify("tell me about leave rules")[0] is None


def test_hybrid_uses_llm_when_unsure(monkeypatch):
    monkeypatch.setenv("ROUTER_MODE", "hybrid")
    r = classify_query("tell me about leave rules", llm_call=lambda p: json.dumps({"no_search": 0, "simple": 0.95, "complex": 0.05}))
    assert r["label"] == "simple" and r["method"] == "llm"


def test_cumulative_risk_rule():
    assert choose_level((0.95, 0.03, 0.02)) == "no_search"
    assert choose_level((0.0, 0.92, 0.08)) == "simple"
    assert choose_level((0.0, 0.7, 0.3)) == "complex"  # simple is the most likely level, but the risk is too high
    assert choose_level((0.0, 0.7, 0.3), epsilon=0.3) == "simple"
    assert choose_level((1.0, 0.0, 0.0), epsilon=0) == "complex"  # epsilon = 0 recovers the standard agent


def test_questions_about_the_conversation_need_no_search():
    for q in ("What did I just ask?", "Can you repeat that?", "What was your previous answer?"):
        assert classify_query(q)["label"] == "no_search", q
    assert classify_query("What did the 2024 policy say about leave?")["label"] == "simple"


def test_rules_step_aside_when_a_question_is_not_clear():
    for q in ("Which circular changed the limit and what was it before?", "Which contracts contain a renewal clause?",
              "What can you do for me?", "Are the rules for staff stricter than those for students?"):
        assert heuristic_classify(q)[0] is None, q
    for q in ("What is the hostel fee?", "When is the exam?", "How many books can a student borrow?"):
        assert heuristic_classify(q)[0] == "simple", q


def test_memory_commands_need_the_agent():
    for q in ("Remember that I work in the exam cell", "please forget my old address", "What do you know about me?"):
        assert classify_query(q)["label"] == "complex", q


def test_encoder_router_learns_and_falls_back(monkeypatch, embedder, tmp_path):
    from secondbrain.rag.embeddings import gemini_embeddings
    from secondbrain.routing import encoder_router as e

    data = [("hello thanks", 0), ("good morning hello", 0), ("what is fee", 1), ("what is date", 1),
            ("compare fee and date", 2), ("compare both policies", 2)]
    w, b = e.train_head(embedder.embed_documents([q for q, _ in data]), [y for _, y in data])
    assert [max(range(3), key=e.probabilities(embedder.embed_query(q), w, b).__getitem__) for q, _ in data] == [y for _, y in data]
    head = tmp_path / "head.json"
    monkeypatch.setattr(e, "HEAD", head)
    monkeypatch.setattr(gemini_embeddings, "get_embedding_model", lambda: embedder)
    monkeypatch.setenv("ROUTER_MODE", "encoder")
    e._head.cache_clear()
    assert classify_query("compare policies")["label"] == "complex"  # not trained yet: the safe choice
    from secondbrain.config import settings
    head.write_text(json.dumps({"model": settings.embedding_model, "dim": settings.embedding_dim, "w": w.tolist(), "b": b.tolist()}))
    e._head.cache_clear()
    r = classify_query("hello good morning")
    assert r["method"] == "encoder" and r["label"] == "no_search"
    e._head.cache_clear()


def test_srs_router_examples():
    assert classify_query("Hi, how are you?")["label"] == "no_search"
    assert classify_query("What are the library timings?")["label"] == "simple"
    assert classify_query("Compare leave policy 2024 and 2025")["label"] == "complex"


def test_unreadable_llm_reply_is_complex(monkeypatch):
    monkeypatch.setenv("ROUTER_MODE", "hybrid")
    assert classify_query("tell me about leave rules", llm_call=lambda p: "simple")["label"] == "complex"


def test_llm_failure_falls_back_to_complex(monkeypatch):
    monkeypatch.setenv("ROUTER_MODE", "hybrid")

    def boom(_):
        raise RuntimeError("quota")

    r = classify_query("tell me about leave rules", llm_call=boom)
    assert r["label"] == "complex"


def test_heuristic_mode_unsure_is_complex(monkeypatch):
    monkeypatch.setenv("ROUTER_MODE", "heuristic")
    assert classify_query("tell me about leave rules")["label"] == "complex"
