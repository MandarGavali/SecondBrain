"""Run the evaluation: python -m eval.all [out folder] [questions.jsonl] [documents folder] [system ...]

Without questions and documents: the sample data plus the router, tool and memory experiments (about 450 embeddings and
200 model calls; the free tier allows 1000 embeddings a day). With them: naive RAG against the full system on your data,
or the systems you name (eval/run_eval.py lists them).
Every run uses its own collections, so your documents and memories are not touched. If a limit stops it, start it again
with the same arguments: finished steps and answered questions are kept. The output of each step is saved in the out folder.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

SAMPLE = ("eval/data/sample_queries.jsonl", "eval/data/sample_corpus")
CONFIGS = ["A_naive", "B_agentic", "full", "full_encoder_router"]


def plan(out: str, queries: str | None = None, corpus: str | None = None, *systems: str) -> list[list[str]]:
    own = bool(queries and corpus)
    queries, corpus = (queries, corpus) if own else SAMPLE
    results = f"{out}/results.jsonl"
    before = [] if own else [["eval.router", "train"], ["eval.router", "compare", "hybrid", "encoder"]]
    after = [] if own else [["eval.lomcp_scaling", f"{out}/lomcp.csv"], ["eval.memory_drift", "detect"],
                            ["eval.memory_drift", "recall"]]
    return [*before, ["eval.seed", corpus], ["eval.run_eval", queries, results, *(systems or (["A_naive", "full"] if own else CONFIGS))],
            ["eval.metrics", results], ["eval.report", f"{out}/results.scored.jsonl", f"{out}/report.md"],
            ["eval.sweep", results], *after]


def run(step: list[str], env: dict, log: Path) -> int:
    """Run one step, show its output and save it."""
    if step[0] == "eval.run_eval":
        time.sleep(61)  # the model calls of earlier steps still count for a minute and would slow the first answers
    with open(log, "a", encoding="utf-8") as fh, subprocess.Popen(
            [sys.executable, "-u", "-W", "ignore", "-m", *step], env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as p:
        for line in p.stdout:
            print(line, end="", flush=True)
            fh.write(line)
    return p.returncode


def main(out: str = "out", queries: str | None = None, corpus: str | None = None, *systems: str) -> None:
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "DOCUMENTS_COLLECTION": f"eval_{folder.name}_documents", "MEMORIES_COLLECTION": "eval_memories",
           "MONGO_DB": "secondbrain_eval", "CHECKPOINT_DB": "secondbrain_eval_checkpoints", "LLM_FALLBACK_MODEL": "none",
           "PYTHONUTF8": "1"}
    for i, step in enumerate(plan(out, queries, corpus, *systems), start=1):
        name = step[0].removeprefix("eval.")
        done, part = folder / f"{i:02}_{name}.txt", folder / f"{i:02}_{name}.part"
        if done.exists():
            continue
        print(f"\n=== {' '.join(step)}", flush=True)
        # meant as a judge that did not write the answers; on 1 January 2027 Gemini counted calls of gemini-2.5-flash in
        # the limit of this model, so it may be the same one (docs/TRACEABILITY.md): compare with another judge
        step_env = {**env, "LLM_MODEL": "gemini-3.5-flash-lite", "EMBEDDING_MODEL": "models/gemini-embedding-001"} \
            if name == "metrics" else env
        code = run(step, step_env, part)
        if code and name == "run_eval":  # failed questions once more
            code = run(step, step_env, part)
        if code:
            sys.exit(f"Stopped at: {' '.join(step)}. Start eval.all again to continue.")
        part.replace(done)


if __name__ == "__main__":
    main(*sys.argv[1:])
