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
