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


def test_incomplete_judge_reply_is_repeated_and_never_scored_as_zero(embedder):
    row = {"query": "how many leave days", "answer": "20 days", "contexts": ["Leave is 20 days"]}
    good = json.dumps({"claims": [{"claim": "20 days", "supported": True}], "relevant_passages": ["[1]"],
                       "questions": [{"question": "how many leave days"}]})
    replies = iter(["no json", '{"claims": []}', good])
    r = score_row(row, llm=lambda p: next(replies), embed=embedder.embed_documents)
    assert (r["faithfulness"], r["context_precision"], r["answer_relevancy"]) == (1.0, 1.0, pytest.approx(1.0))
    r = score_row(row, llm=lambda p: "no json", embed=embedder.embed_documents)
    assert (r["faithfulness"], r["context_precision"], r["answer_relevancy"]) == (None, None, None)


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


def test_evaluation_runs_the_named_systems():
    from eval.all import plan

    step = [s for s in plan("out/x", "q.jsonl", "docs", "full", "full_no_verify") if s[0] == "eval.run_eval"][0]
    assert step[-2:] == ["full", "full_no_verify"]
    assert [s for s in plan("out/x", "q.jsonl", "docs") if s[0] == "eval.run_eval"][0][-2:] == ["A_naive", "full"]


def test_pilot_skips_people_who_have_not_answered(capsys):
    row = {**{f"q{i}": "4" if i % 2 else "2" for i in range(1, 11)}, "relevance": "4"}
    empty = {**{f"q{i}": "" for i in range(1, 11)}, "relevance": ""}
    assert pilot([row, empty]) == {"SUS": [75.0], "relevance": [4.0]}
    assert pilot([empty]) == {}


def test_development_and_test_questions_do_not_overlap():
    import json

    def rows(name):
        return [json.loads(line) for line in open(f"eval/data/{name}.jsonl", encoding="utf-8")]
    questions = {r["id"]: r for r in rows("manual_queries")}
    assert len(questions) == 100 and {r["split"] for r in questions.values()} == {"dev", "test"}
    ablation = rows("ablation_queries")
    assert len(ablation) == 30 and all(questions[r["id"]] == r and r["split"] == "test" for r in ablation)

    from eval.lomcp_scaling import DEV_PROBES, PROBES, registry
    names = {t.name for t in registry()}
    assert all(tool in names for _, tool in DEV_PROBES + PROBES)
    assert not {q for q, _ in DEV_PROBES} & {q for q, _ in PROBES}
    pairs = [{(r["stored"], r["new"]) for r in rows(n)} for n in ("memory_pairs", "memory_pairs_dev")]
    assert not pairs[0] & pairs[1]


def test_threshold_choice_prefers_the_current_value_on_a_tie():
    from eval.thresholds import choose, grid

    assert grid(0.3, 0.5) == [0.3, 0.35, 0.4, 0.45, 0.5]
    assert choose(grid(0.3, 0.9), 0.60, lambda v: 1.0) == 0.60
    assert choose(grid(0.3, 0.9), 0.60, lambda v: v >= 0.75) == 0.75
    assert choose([(1, 0.3), (3, 0.35)], (3, 0.35), lambda v: 0) == (3, 0.35)


def test_answer_threshold_uses_development_questions_only(tmp_path, monkeypatch, capsys):
    import json

    from eval import thresholds

    def row(i, split, confidence, right, **more):
        return ({"id": i, "split": split},
                {"id": i, "config": "full", "confidence_score": confidence, "answerable": True, "gold": "20",
                 "answer": "20 days" if right else "5 days", "error": None, **more})
    data = [row("d1", "dev", 0.9, True), row("d2", "dev", 0.8, True), row("d3", "dev", 0.65, False),
            row("t1", "test", 0.9, True), row("t2", "test", 0.62, True),
            row("t3", "test", 0.95, False, grounded=False),  # never delivered, whatever its score
            row("t4", "test", 0.1, True, error="rate limit")]
    questions, results = tmp_path / "q.jsonl", tmp_path / "r.jsonl"
    questions.write_text("".join(json.dumps(q) + "\n" for q, _ in data))
    results.write_text("".join(json.dumps(r) + "\n" for _, r in data))
    monkeypatch.setenv("CONF_ACCEPT", "0.60")
    assert thresholds.answer(str(results), str(questions)) == 0.70
    out = capsys.readouterr().out
    assert "3 development and 3 test questions" in out and "change 0.6 to 0.7" in out
    items = thresholds.answer_items([r for _, r in data], {q["id"]: q["split"] for q, _ in data}, "test")
    assert thresholds.answer_scores(items, 0.7) == {"right decisions": pytest.approx(2 / 3), "coverage": pytest.approx(1 / 3),
                                                    "wrong answers delivered": 0}


def test_router_threshold_resumes_and_never_counts_a_failed_call(tmp_path, monkeypatch):
    from eval import pace, router, thresholds
    from secondbrain.routing import classifier

    rows = {"train": [{"query": "zebra", "label": "simple"}, {"query": "yak", "label": "complex"}],
            "test": [{"query": "xerus", "label": "simple"}]}
    asked, broken = [], {"yak"}
    monkeypatch.setattr(router, "load", rows.get)
    monkeypatch.setattr(pace, "pace", lambda calls=1: None)

    def model(query, llm_call=None):
        asked.append(query)
        if query in broken:
            return None
        return (0.0, 0.1, 0.9) if query == "yak" else (0.0, 0.92, 0.08)
    monkeypatch.setattr(classifier, "llm_probabilities", model)
    cache = str(tmp_path / "probs.jsonl")
    with pytest.raises(SystemExit):
        thresholds.router(cache)
    broken.clear()
    monkeypatch.setenv("ROUTER_EPSILON", "0.10")
    assert thresholds.router(cache) == 0.10  # equally good values: the one in use stays
    assert asked == ["zebra", "yak", "yak", "xerus"]


def test_garbled_text_is_repeatable():
    from eval.thresholds import garble

    text = "The library opens at 9 am on weekdays. " * 5
    assert garble(text, 0) == text and garble(text, 0.25) == garble(text, 0.25) != text
