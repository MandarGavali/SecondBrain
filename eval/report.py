"""Report of an evaluation run: quality, latency (median, 95th percentile, per stage), tokens, routing, abstention,
and paired tests of every configuration against the full system.

Usage: python -m eval.report out/results.scored.jsonl [report.md]     (results.jsonl also works, without quality)
"correct" looks for the gold text in the answer; separate accepted spellings with | ("fifteen|15").
"""
import json
import statistics
import sys
from collections import defaultdict

from eval.stats import bootstrap_ci, wilcoxon
from eval.sweep import is_correct


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def _pct(values, p):
    values = sorted(v for v in values if v is not None)
    return values[min(len(values) - 1, int(p * len(values)))] if values else None


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[r["config"]].append(r)
    table = []
    for config, all_rows in groups.items():
        rs = [r for r in all_rows if not r.get("error")]
        lat = [r["latency_ms"] for r in rs]
        unanswerable = [r for r in rs if not r.get("answerable", True)]
        answerable = [r for r in rs if r.get("answerable", True) and r.get("gold")]
        gold = [r for r in rs if r.get("label_gold")]
        table.append({
            "config": config, "n": len(rs), "errors": len(all_rows) - len(rs),
            "faithfulness": _mean(r.get("faithfulness") for r in rs),
            # share of delivered, scored answers with at least one unsupported claim
            "hallucination rate": _mean(r["faithfulness"] < 1 for r in rs if r.get("faithfulness") is not None),
            "context precision": _mean(r.get("context_precision") for r in rs),
            "answer relevancy": _mean(r.get("answer_relevancy") for r in rs),
            "correct": _mean(is_correct(r["answer"], r["gold"]) for r in answerable),
            "abstention rate": _mean(bool(r["abstained"]) for r in rs),
            "declined unanswerable": _mean(bool(r["abstained"]) for r in unanswerable),
            "p50 s": (_pct(lat, .5) or 0) / 1000, "p95 s": (_pct(lat, .95) or 0) / 1000,
            "under 3 s": _mean(x < 3000 for x in lat),
            "prompt tokens": _mean(r.get("prompt_tokens") for r in rs),
            "completion tokens": _mean(r.get("completion_tokens") for r in rs), "LLM calls": _mean(r.get("llm_calls") for r in rs),
            "tool fallback": _mean(bool(r.get("tool_fallback")) for r in rs),
            "routed right": _mean(r["route"] == r["label_gold"] for r in gold),
        })
    return table


BUDGET_S = {"route": 0.4, "tool": 0.1, "ret": 0.3, "gen": 1.7, "gate": 0.3}  # IEEE paper, Table VI


def stage_table(rows: list[dict]) -> list[dict]:
    """Measured stage latencies next to the nominal budget."""
    table = []
    for config in dict.fromkeys(r["config"] for r in rows):
        rs = [r for r in rows if r["config"] == config and not r.get("error") and r.get("stages_ms")]
        if rs:
            table.append({"config": config, **{f"{s} p50/p95 (budget {b})": " / ".join(
                f"{(_pct([r['stages_ms'][s] for r in rs], p) or 0) / 1000:.2f}" for p in (.5, .95))
                for s, b in BUDGET_S.items()}})
    return table


def paired_tests(rows: list[dict], reference: str = "full") -> list[dict]:
    """Difference (reference - other) on the same questions, 95% interval and Wilcoxon p-value."""
    by = defaultdict(dict)
    for r in rows:
        if not r.get("error"):
            by[r["config"]][r["id"]] = r
    table = []
    for config in by:
        if config == reference or reference not in by:
            continue
        for metric in ("latency_ms", "tokens", "faithfulness", "context_precision", "answer_relevancy"):
            pairs = [(by[reference][i][metric], by[config][i][metric]) for i in by[config] if i in by[reference]
                     and by[reference][i].get(metric) is not None and by[config][i].get(metric) is not None]
            if len(pairs) < 2:
                continue
            a, b = zip(*pairs)
            diffs = [x - y for x, y in pairs]
            low, high = bootstrap_ci(diffs)
            p = wilcoxon(a, b)
            table.append({"full compared with": config, "metric": metric, "pairs": len(pairs),
                          "mean difference": statistics.fmean(diffs), "95% interval": f"{low:.2f} to {high:.2f}",
                          "p": "too few" if p is None else f"{p:.3f}"})
    return table


def to_markdown(table: list[dict]) -> str:
    def cell(v):
        if v is None:
            return "–"
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    if not table:
        return "(no data)"
    cols = list(table[0])
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols),
                      *("| " + " | ".join(cell(r[c]) for c in cols) + " |" for r in table)])


if __name__ == "__main__":
    data = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
    text = "\n\n".join(["## Systems", to_markdown(summarize(data)), "## Stage latencies in seconds",
                        to_markdown(stage_table(data)), "## Paired tests", to_markdown(paired_tests(data))])
    print(text)
    if len(sys.argv) > 2:
        open(sys.argv[2], "w", encoding="utf-8").write(text + "\n")
