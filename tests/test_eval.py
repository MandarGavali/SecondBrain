import json

import pytest

from eval.metrics import context_precision, faithfulness, score_row
from eval.report import summarize, to_markdown
from eval.pilot import summarize as pilot, sus_score


def test_ragas_definitions():
    assert faithfulness([{"supported": True}, {"supported": False}]) == 0.5
    assert context_precision({1, 3}, 4) == pytest.approx((1 / 1 + 2 / 3) / 2)
    assert context_precision(set(), 4) == 0.0


def test_score_row(embedder):
    reply = json.dumps({"claims": [{"claim": "20 days", "supported": True}], "relevant_passages": [1],
                        "questions": ["how many leave days", "how many leave days"]})
    row = {"query": "how many leave days", "answer": "20 days", "contexts": ["Leave is 20 days"]}
    r = score_row(row, llm=lambda p: reply, embed=embedder.embed_documents)
    assert (r["faithfulness"], r["context_precision"], r["answer_relevancy"]) == (1.0, 1.0, pytest.approx(1.0))
    assert score_row({**row, "abstained": True})["faithfulness"] is None


def test_report():
    base = {"config": "full", "error": None, "route": "simple", "label_gold": "simple", "tokens": 100}
    rows = [{**base, "latency_ms": 1000, "answerable": True, "gold": "20", "answer": "20 days", "abstained": False},
            {**base, "latency_ms": 4000, "answerable": False, "gold": "", "answer": "no", "abstained": True}]
    t = summarize(rows)[0]
    assert t["under 3 s"] == 0.5 and t["correct"] == 1.0 and t["declined unanswerable"] == 1.0
    assert t["abstention rate"] == 0.5 and "| full |" in to_markdown([t])


def test_stage_table_and_paired_tests():
    from eval.report import paired_tests, stage_table

    def row(config, i, ms):
        return {"config": config, "id": i, "latency_ms": ms, "tokens": ms, "error": None,
                "stages_ms": {"route": 1, "tool": 2, "ret": 300, "gen": ms, "gate": 5}}

    rows = [row("full", i, 1000 + i) for i in range(6)] + [row("B_agentic", i, 2000 + 3 * i) for i in range(6)]
    assert stage_table(rows)[0]["gen p50/p95 (budget 1.7)"].startswith("1.00")
    t = next(x for x in paired_tests(rows) if x["metric"] == "latency_ms")
    assert t["mean difference"] < -1000 and t["p"] == "0.031"


def test_wilcoxon_matches_known_values():
    from eval.stats import bootstrap_ci, wilcoxon

    # textbook sample (n = 10 differences, W = 18 of 45 after dropping the zero): exact two-sided p = 0.6328
    a = [125, 115, 130, 140, 140, 115, 140, 125, 140, 135]
    b = [110, 122, 125, 120, 140, 124, 123, 137, 135, 145]
    assert wilcoxon(a, b) == pytest.approx(0.6328, abs=0.002)
    assert wilcoxon([1, 2, 3, 4, 5, 6], [0] * 6) == pytest.approx(2 / 64)
    assert wilcoxon([1, 2], [2, 1]) is None
    assert wilcoxon([i + 1 for i in range(40)], [0] * 40) < 1e-6
    low, high = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert 1 <= low < 3 < high <= 5


def test_threshold_sweep():
    from eval.sweep import sweep

    rows = [{"confidence_score": 0.9, "gold": "20", "answer": "20 days"},
            {"confidence_score": 0.7, "gold": "twenty|20", "answer": "no idea"},
            {"confidence_score": 0.4, "gold": "", "answerable": False, "answer": "declined", "draft_answer": "guess"}]
    low, high = sweep(rows, [0.0, 0.8])
    assert low["coverage"] == 1 and low["selective_error"] == pytest.approx(2 / 3)
    assert high["coverage"] == pytest.approx(1 / 3) and high["selective_error"] == 0


def test_routing_errors():
    from eval.router import routing_errors

    probs = [(0.95, 0.05, 0.0), (0.0, 0.8, 0.2), (0.0, 0.92, 0.08), None]
    r = routing_errors(probs, [0, 1, 2, 2], 0.10)
    assert (r["accuracy"], r["over-routed"], r["under-routed"]) == (0.5, 0.25, 0.25)


def test_pilot_summary():
    rows = [{**{f"q{i}": "5" if i % 2 else "1" for i in range(1, 11)}, "relevance": "4.5", "manual_s": "100", "system_s": "40"}]
    assert pilot(rows) == {"SUS": [100.0], "relevance": [4.5], "time saved": [pytest.approx(0.6)]}


def test_sus():
    assert sus_score([5, 1] * 5) == 100 and sus_score([3] * 10) == 50
    with pytest.raises(ValueError):
        sus_score([6] * 10)


def test_evaluation_resumes_and_separates_own_documents(tmp_path, monkeypatch):
    from eval import all as run_all

    calls, broken = [], {"eval.metrics"}
    monkeypatch.setattr(run_all, "run", lambda step, env, log: (
        calls.append((step[0], env["DOCUMENTS_COLLECTION"])), log.write_text("x"), int(step[0] in broken))[-1])
    out = str(tmp_path / "mine")
    with pytest.raises(SystemExit):
        run_all.main(out, "q.jsonl", "docs")
    assert [c[0] for c in calls] == ["eval.seed", "eval.run_eval", "eval.metrics"]
    assert {c[1] for c in calls} == {"eval_mine_documents"}
    broken.clear(), calls.clear()
    run_all.main(out, "q.jsonl", "docs")
    assert [c[0] for c in calls] == ["eval.metrics", "eval.report", "eval.sweep"]


def test_evaluation_waits_until_the_model_calls_fit_into_the_minute(monkeypatch):
    from eval import pace as p
    from secondbrain.rag.llm import gemini_llm

    clock = [1000.0]
    monkeypatch.setattr(p.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(p.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(p, "_sent", p.deque())
    monkeypatch.setattr(gemini_llm, "get_llm", lambda model=None: None)
    monkeypatch.setenv("EVAL_RPM", "15")
    starts = []
    for _ in range(12):  # questions with 3 model calls each that could need 7
        p.pace(7)
        starts.append(clock[0])
        for _ in range(3):
            gemini_llm.get_llm()
            clock[0] += 1
    sent = [t + i for t in starts for i in range(3)]
    assert starts[:3] == [1000, 1003, 1006]  # no waiting while there is room
    assert max(sum(t <= x < t + 60 for x in sent) for t in sent) <= 15
