"""Summary table per configuration: quality, latency (median and 95th percentile), tokens, routing, abstention.

Usage: python -m eval.report out/results.scored.jsonl [report.md]     (results.jsonl also works, without quality)
"correct" looks for the gold text in the answer; separate accepted spellings with | ("fifteen|15").
"""
import json
import statistics
import sys
from collections import defaultdict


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
            "context precision": _mean(r.get("context_precision") for r in rs),
            "answer relevancy": _mean(r.get("answer_relevancy") for r in rs),
            "correct": _mean(any(g in r["answer"].lower() for g in r["gold"].lower().split("|")) for r in answerable),
            "declined unanswerable": _mean(bool(r["abstained"]) for r in unanswerable),
            "p50 s": (_pct(lat, .5) or 0) / 1000, "p95 s": (_pct(lat, .95) or 0) / 1000,
            "under 3 s": _mean(x < 3000 for x in lat),
            "tokens": _mean(r.get("tokens") for r in rs), "LLM calls": _mean(r.get("llm_calls") for r in rs),
            "routed right": _mean(r["route"] == r["label_gold"] for r in gold),
        })
    return table


def to_markdown(table: list[dict]) -> str:
    def cell(v):
        if v is None:
            return "–"
        return f"{v:.2f}" if isinstance(v, float) else str(v)

    cols = list(table[0])
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols),
                      *("| " + " | ".join(cell(r[c]) for c in cols) + " |" for r in table)])


if __name__ == "__main__":
    text = to_markdown(summarize([json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]))
    print(text)
    if len(sys.argv) > 2:
        open(sys.argv[2], "w", encoding="utf-8").write(text + "\n")
