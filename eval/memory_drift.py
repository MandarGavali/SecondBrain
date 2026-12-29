"""P3 experiments of the IEEE paper.

    python -m eval.memory_drift recall [aam|decay|none ...]   outdated facts after an update (default: all three)
    python -m eval.memory_drift detect                        precision, recall and F1 of conflict detection

recall: one user has facts that later change and facts that stay valid. Each question is asked before and after the
update. Systems: AAM; age decay s' = s * exp(-lambda * days) without conflict handling; no drift handling.
  ORR              obsolete retrieval rate, mean of |top-k and obsolete| / k   (k = 5, lower is better)
  current first    the new fact is ranked first
  valid first      an old fact that is still true is ranked first (age decay can lose these)
detect: hand-labelled pairs; a pair counts as detected if sim >= tau and the judge says CONTRADICTS.
Uses its own memory collection, so stored memories are not touched.
"""
import json
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone

from dotenv import load_dotenv
load_dotenv()
os.environ["MEMORIES_COLLECTION"] = os.getenv("EVAL_MEMORIES_COLLECTION", "eval_memories")

K, DECAY = 5, 0.01  # lambda = 0.01 per day halves a score after about 70 days
STABLE = [
    ("I study Artificial Intelligence and Data Science.", "What do I study?"),
    ("The project group has four members.", "How many members does the project group have?"),
    ("My roll number is A-58.", "What is my roll number?"),
    ("I am allergic to peanuts.", "What am I allergic to?"),
    ("The lab is in building C.", "In which building is the lab?"),
]


def _rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def _save(memory, user: str, fact: str, days_old: float) -> str:
    from secondbrain.rag.llm.gemini_llm import execute_with_retry

    at = (datetime.now(timezone.utc) - timedelta(days=days_old)).isoformat()
    r = execute_with_retry(memory.save_memory, user_id=user, messages=[{"role": "user", "content": fact}],
                           metadata={"created_at": at}, infer=False)
    return r["results"][0]["id"]


def recall(system: str) -> dict:
    from eval.pace import pace
    from secondbrain.memory.memory_manager import get_memory_manager
    from secondbrain.memory.reflection import filter_active, reconcile_facts
    from secondbrain.rag.llm.gemini_llm import execute_with_retry

    os.environ["ENABLE_AAM"] = "1" if system == "aam" else "0"
    os.environ["MEMORY_DECAY"] = str(DECAY) if system == "decay" else "0"
    memory, user = get_memory_manager().long_term, f"drift-{system}-{uuid.uuid4().hex[:8]}"
    pairs = _rows("eval/data/memory_conflicts.jsonl")

    def ask(question):
        found = execute_with_retry(memory.search_memory, user_id=user, query=question, limit=K)
        return filter_active(found, user)["results"]

    for fact, _ in STABLE:
        _save(memory, user, fact, days_old=200)
    old_ids = {p["id"]: _save(memory, user, p["old"], days_old=120) for p in pairs}
    before = sum(bool(r := ask(p["probe"])) and r[0]["id"] == old_ids[p["id"]] for p in pairs)
    for p in pairs:
        if system == "aam":
            pace(2)
            execute_with_retry(reconcile_facts, user, [p["new"]])
        else:
            _save(memory, user, p["new"], days_old=1)
    obsolete = set(old_ids.values())
    after = [ask(p["probe"]) for p in pairs]
    n = len(pairs)
    return {
        "system": system, "right before update": before / n,
        "ORR": sum(sum(m["id"] in obsolete for m in r) / K for r in after) / n,
        "current first": sum(bool(r) and p["new_value"].lower() in r[0]["memory"].lower() for p, r in zip(pairs, after)) / n,
        "valid first": sum(bool(r := ask(q)) and r[0]["memory"].lower() == f.lower() for f, q in STABLE) / len(STABLE),
    }


def f1(predicted: list[bool], actual: list[bool]) -> dict:
    tp = sum(p and a for p, a in zip(predicted, actual))
    precision = tp / sum(predicted) if any(predicted) else 0.0
    rec = tp / sum(actual) if any(actual) else 0.0
    return {"precision": precision, "recall": rec, "F1": 2 * precision * rec / (precision + rec) if tp else 0.0}


def detect() -> dict:
    from eval.pace import pace
    from secondbrain.config import settings
    from secondbrain.lomcp.predictor import cosine
    from secondbrain.memory.reflection import judge_conflicts
    from secondbrain.rag.embeddings.gemini_embeddings import get_embedding_model

    pairs = _rows("eval/data/memory_pairs.jsonl")
    model = get_embedding_model()
    stored, new = model.embed_documents([p["stored"] for p in pairs]), model.embed_documents([p["new"] for p in pairs])
    predicted = []
    for p, a, b in zip(pairs, stored, new):
        sim = cosine(a, b)
        label = "below tau"
        if sim >= settings.aam_sim_threshold:
            pace()
            label = judge_conflicts(p["new"], [{"memory": p["stored"]}]).get(0, "unreadable")
        predicted.append(label == "CONTRADICTS")
        if (label == "CONTRADICTS") != (p["label"] == "CONTRADICTS"):
            print(f"  wrong: {p['label']} judged {label} (sim {sim:.2f}): {p['stored']} / {p['new']}")
    return {"pairs": len(pairs), **f1(predicted, [p["label"] == "CONTRADICTS" for p in pairs])}


if __name__ == "__main__":
    from eval.report import to_markdown

    if sys.argv[1:2] == ["detect"]:
        print(to_markdown([detect()]))
    else:
        print(to_markdown([recall(s) for s in (sys.argv[2:] or ["aam", "decay", "none"])]))
