"""Run the baselines, the full system and the four ablations.

Usage: python -m eval.run_eval eval/data/queries.jsonl out/results.jsonl [config ...]
Then:  python -m eval.metrics out/results.jsonl && python -m eval.report out/results.scored.jsonl
Answered rows are skipped and failed ones repeated, so a run stopped by the API quota can simply be started again.
Set LLM_FALLBACK_MODEL=none, otherwise some answers may come from the fallback model, and EVAL_PAUSE_S to stay
below a per-minute limit.
"""
import json
import os
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

OFF = {"GRAPH_MODE": "adaptive", "ROUTER_MODE": "hybrid", "ENABLE_VERIFY": "0", "ENABLE_LOMCP": "0", "ENABLE_AAM": "0", "ENABLE_MEMORY": "0"}
FULL = {"GRAPH_MODE": "adaptive", "FORCE_ROUTE": "", "ENABLE_ROUTER": "1", "ROUTER_MODE": "hybrid", "ENABLE_VERIFY": "1",
        "ENABLE_LOMCP": "1", "ENABLE_AAM": "1", "ENABLE_MEMORY": "1"}
CONFIGS = {
    "A_naive": {**OFF, "FORCE_ROUTE": "simple"},      # question -> top-k search -> Gemini -> answer
    "B_agentic": {**OFF, "FORCE_ROUTE": "complex"},   # question -> agent -> tools -> answer
    "full": FULL,
    "full_no_router": {**FULL, "FORCE_ROUTE": "complex"},
    "full_no_lomcp": {**FULL, "ENABLE_LOMCP": "0"},
    "full_no_verify": {**FULL, "ENABLE_VERIFY": "0"},
    "full_no_aam": {**FULL, "ENABLE_AAM": "0"},
    "full_encoder_router": {**FULL, "ROUTER_MODE": "encoder"},  # second router variant (P1)
}


def main(queries_path, out_path, names):
    from secondbrain.agent.service import run_turn   # import after dotenv so settings see the env
    from secondbrain.storage.sessions import stage_latencies

    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        sys.exit(f"Unknown config(s): {unknown}. Choose from {list(CONFIGS)}")

    rows = [json.loads(l) for l in open(queries_path, encoding="utf-8") if l.strip()]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        good = [r for r in map(json.loads, open(out, encoding="utf-8")) if not r["error"]]
        done = {(r["config"], r["id"]) for r in good}
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in good), encoding="utf-8")
    with open(out, "a", encoding="utf-8") as fh:
        for name in names:
            os.environ.update(CONFIGS[name])
            for i, row in enumerate(rows, start=1):
                if (name, row["id"]) in done:
                    continue
                print(f"[{name}] {i}/{len(rows)} {row['id']}", flush=True)
                # fresh thread per query so conversation history never leaks between runs
                try:
                    r, error = run_turn(row["query"], thread_id=f"eval-{name}-{uuid.uuid4().hex[:8]}",
                                        user_id=f"eval-{name}", with_evidence=True), None
                except Exception as e:  # one failing query must not lose the whole run
                    r, error = {}, f"{type(e).__name__}: {e}"[:300]
                m = r.get("metrics", {})
                fh.write(json.dumps({
                    "config": name, "id": row["id"], "query": row["query"], "label_gold": row.get("label"),
                    "answerable": row.get("answerable", True), "gold": row.get("gold", ""),
                    "route": r.get("route"), "answer": r.get("answer", ""), "confidence": r.get("confidence"),
                    "confidence_score": r.get("confidence_score"), "abstained": r.get("abstained"),
                    "grounded": r.get("grounded"), "draft_answer": r.get("draft_answer"), "contexts": [e["text"] for e in r.get("evidence", [])],
                    "sources": [f"{s['document']}, p. {s['page']}" for s in r.get("sources", [])],
                    "latency_ms": m.get("latency_ms"), "stages_ms": stage_latencies(m), "tokens": m.get("tokens"),
                    "prompt_tokens": m.get("prompt_tokens"), "completion_tokens": m.get("completion_tokens"), "llm_calls": m.get("llm_calls"),
                    "retries": m.get("retries"), "tools": m.get("tools_selected"),
                    "tool_fallback": bool(m.get("tool_fallback")), "step_confidence": m.get("step_confidence"),
                    "posterior": m.get("route_probs"),
                    "schema_tokens_full": m.get("schema_tokens_full"),
                    "schema_tokens_selected": m.get("schema_tokens_selected"), "error": error,
                }, ensure_ascii=False) + "\n")
                fh.flush()
                time.sleep(float(os.getenv("EVAL_PAUSE_S", "0")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or list(CONFIGS))
