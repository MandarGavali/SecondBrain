"""Coverage against selective error for different values of theta_2 (IEEE paper, evaluation of P4).

coverage(theta) = share of questions with C >= theta; selective error = share of those that should not have been
delivered: the gold text is missing, or the documents do not contain the answer. Uses the last draft answer, so
abstained questions count too. Answerable questions without a gold text and small talk are left out.

Usage: python -m eval.sweep out/results.jsonl [config]        (config: default full)
"""
import json
import sys

THETAS = [0.0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9]


def is_correct(answer: str, gold: str) -> bool:
    return any(g in (answer or "").lower() for g in gold.lower().split("|"))


def sweep(rows: list[dict], thetas=THETAS) -> list[dict]:
    items = []
    for r in rows:
        if r.get("error") or r.get("confidence_score") is None:
            continue
        if r.get("answerable", True):
            if r.get("gold"):
                items.append((r["confidence_score"], is_correct(r.get("draft_answer") or r["answer"], r["gold"])))
        else:
            items.append((r["confidence_score"], False))
    out = []
    for t in thetas:
        covered = [ok for c, ok in items if c >= t]
        out.append({"theta_2": t, "coverage": len(covered) / len(items) if items else None,
                    "selective_error": covered.count(False) / len(covered) if covered else None})
    return out


if __name__ == "__main__":
    config = sys.argv[2] if len(sys.argv) > 2 else "full"
    rows = [r for r in map(json.loads, open(sys.argv[1], encoding="utf-8")) if r["config"] == config]
    print("theta_2  coverage  selective error")
    for p in sweep(rows):
        err = "-" if p["selective_error"] is None else f"{p['selective_error']:.2f}"
        print(f"{p['theta_2']:.2f}     {p['coverage'] or 0:.2f}      {err}")
