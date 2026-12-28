"""Run the whole evaluation: python -m eval.all [out folder]

Needs the databases and about 600 embeddings and 200 model calls (the free tier allows 1000 embeddings a day). It uses its
own collections, so your documents and memories are not touched. If a limit stops it, start it again: answered
questions are kept.
"""
import os
import subprocess
import sys
from pathlib import Path

QUERIES = "eval/data/sample_queries.jsonl"
CONFIGS = ["A_naive", "B_agentic", "full", "full_encoder_router"]


def main(out: str = "out") -> None:
    Path(out).mkdir(exist_ok=True)
    results, scored = f"{out}/results.jsonl", f"{out}/results.scored.jsonl"
    seeded = Path(out) / "seeded"
    env = {**os.environ, "DOCUMENTS_COLLECTION": "eval_documents", "MEMORIES_COLLECTION": "eval_memories",
           "MONGO_DB": "secondbrain_eval", "CHECKPOINT_DB": "secondbrain_eval_checkpoints",
           "LLM_FALLBACK_MODEL": "none", "EVAL_PAUSE_S": "2", "PYTHONUTF8": "1"}
    steps = [["eval.router", "train"], ["eval.router", "compare", "hybrid", "encoder"]]
    if not seeded.exists():
        steps.append(["eval.seed", "eval/data/sample_corpus"])
    steps += [["eval.run_eval", QUERIES, results, *CONFIGS], ["eval.run_eval", QUERIES, results, *CONFIGS],
              ["eval.metrics", results], ["eval.report", scored, f"{out}/report.md"], ["eval.sweep", results],
              ["eval.lomcp_scaling", f"{out}/lomcp.csv"], ["eval.memory_drift", "detect"], ["eval.memory_drift", "recall"]]
    for step in steps:
        print(f"\n=== {' '.join(step)}", flush=True)
        if subprocess.run([sys.executable, "-W", "ignore", "-m", *step], env=env).returncode:
            sys.exit(f"Stopped at: {' '.join(step)}. Start eval.all again to continue.")
        if step[0] == "eval.seed":
            seeded.touch()


if __name__ == "__main__":
    main(*sys.argv[1:2])
