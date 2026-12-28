import json

import pytest

from eval.metrics import context_precision, faithfulness, score_row
from eval.report import summarize, to_markdown
from eval.sus import sus_score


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
    assert "| full |" in to_markdown([t])


def test_sus():
    assert sus_score([5, 1] * 5) == 100 and sus_score([3] * 10) == 50
    with pytest.raises(ValueError):
        sus_score([6] * 10)
