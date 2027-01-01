"""P1: train the encoder router and compare the router variants.

    python -m eval.router train                      embeds the training questions and writes routing/encoder_head.json
    python -m eval.router compare [variant ...]      heuristic, hybrid, llm, encoder (default: hybrid encoder)

For each epsilon: accuracy, under-routing (a cheaper level than needed, the costly mistake) and over-routing.
The questions in eval/data/router_questions.jsonl are synthetic; replace them with logged ones when there are enough.
"""
import json
import os
import sys

from dotenv import load_dotenv
load_dotenv()

DATA = "eval/data/router_questions.jsonl"
EPSILONS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]


def load(split: str) -> list[dict]:
    return [r for r in map(json.loads, open(DATA, encoding="utf-8")) if r["split"] == split]


def routing_errors(probs: list, gold: list[int], epsilon: float) -> dict:
    from secondbrain.routing.classifier import LEVELS, choose_level

    chosen = [LEVELS.index(choose_level(p, epsilon)) if p else 2 for p in probs]
    n = len(gold)
    return {"epsilon": epsilon, "accuracy": sum(c == g for c, g in zip(chosen, gold)) / n,
            "under-routed": sum(c < g for c, g in zip(chosen, gold)) / n,
            "over-routed": sum(c > g for c, g in zip(chosen, gold)) / n}


def train() -> None:
    from secondbrain.config import settings
    from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model
    from secondbrain.routing.classifier import LEVELS
    from secondbrain.routing.encoder_router import HEAD, calibrate, train_head

    rows = load("train")
    vectors = get_embedding_model().embed_documents([r["query"] for r in rows])
    labels = [LEVELS.index(r["label"]) for r in rows]
    w, b = train_head(vectors, labels)
    factor = calibrate(vectors, labels)
    w, b = factor * w, factor * b
    HEAD.write_text(json.dumps({"model": settings.embedding_model, "dim": settings.embedding_dim, "trained_on": len(rows),
                                "w": [[round(float(x), 4) for x in row] for row in w],
                                "b": [round(float(x), 4) for x in b]}), encoding="utf-8")
    print(f"Trained on {len(rows)} questions, calibration factor {factor} -> {HEAD}")


def compare(variants: list[str]) -> None:
    from eval.pace import pace
    from eval.report import to_markdown
    from secondbrain.routing.classifier import LEVELS, classify_query

    rows = load("test")
    gold = [LEVELS.index(r["label"]) for r in rows]
    table = []
    for variant in variants:
        os.environ["ROUTER_MODE"] = variant
        probs = [(pace(), classify_query(r["query"])["probs"])[1] for r in rows]
        table += [{"router": variant, **routing_errors(probs, gold, e)} for e in EPSILONS]
    print(to_markdown(table))


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        train()
    else:
        compare(sys.argv[2:] or ["hybrid", "encoder"])
