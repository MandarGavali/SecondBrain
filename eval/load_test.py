"""SRS 6.4.3: many users ask at the same moment, with the real model.

Usage: python -m eval.load_test questions.jsonl [users] [API address]     (default: 20 users, http://127.0.0.1:8000)
Every user sends a different simple question with a known answer, so a mixed-up answer would show as "wrong".
"""
import json
import sys
import threading
import time
import uuid

import httpx

from eval.report import _pct
from eval.sweep import is_correct


def main(path: str, users: int = 20, api: str = "http://127.0.0.1:8000") -> None:
    rows = [r for r in map(json.loads, open(path, encoding="utf-8")) if r["label"] == "simple" and r["gold"]][:users]
    gate, results = threading.Barrier(len(rows)), []

    def ask(row):
        run = uuid.uuid4().hex[:8]
        with httpx.Client(timeout=120) as client:
            gate.wait()
            start = time.perf_counter()
            try:
                r = client.post(f"{api}/chat", json={"query": row["query"], "thread_id": f"load-{run}", "user_id": f"load-{run}"})
                status, answer = r.status_code, r.json().get("answer", "") if r.status_code == 200 else ""
            except httpx.HTTPError as e:
                status, answer = type(e).__name__, ""
        results.append((time.perf_counter() - start, status, bool(answer) and is_correct(answer, row["gold"])))

    threads = [threading.Thread(target=ask, args=(r,)) for r in rows]
    [t.start() for t in threads]
    [t.join() for t in threads]
    times = [t for t, status, _ in results if status == 200]
    print(f"{len(rows)} users at once: {len(times)} answered, {sum(ok for *_, ok in results)} correct")
    print("status codes:", {s: sum(x[1] == s for x in results) for s in {x[1] for x in results}})
    if times:
        print(f"seconds: median {_pct(times, .5):.1f}, 95th percentile {_pct(times, .95):.1f}, slowest {max(times):.1f}; "
              f"{sum(t < 3 for t in times)} of {len(rows)} under 3 s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 20, *sys.argv[3:4])
