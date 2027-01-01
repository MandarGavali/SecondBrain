"""Results of the user pilot (targets: SUS >= 75, human relevance >= 4.0 of 5, at least 40% less search time).

Input CSV, one row per user: q1..q10 (System Usability Scale, 1 to 5). Optional columns: relevance (mean rating of the
answers, 1 to 5), manual_s and system_s (mean seconds to find an answer by hand and with the system). Rows without any
SUS answer are skipped, so a results sheet with empty lines can be used as it is.
Usage: python -m eval.pilot pilot.csv
"""
import csv
import statistics
import sys

from eval.stats import bootstrap_ci


def sus_score(answers: list[int]) -> float:
    if len(answers) != 10 or not all(1 <= a <= 5 for a in answers):
        raise ValueError("SUS needs ten answers between 1 and 5")
    return 2.5 * sum(a - 1 if i % 2 == 0 else 5 - a for i, a in enumerate(answers))


def summarize(rows: list[dict]) -> dict[str, list[float]]:
    rows = [r for r in rows if any((r.get(f"q{i}") or "").strip() for i in range(1, 11))]
    if not rows:
        return {}
    out = {"SUS": [sus_score([int(r[f"q{i}"]) for i in range(1, 11)]) for r in rows]}
    if all(r.get("relevance") for r in rows):
        out["relevance"] = [float(r["relevance"]) for r in rows]
    if all(r.get("manual_s") and r.get("system_s") for r in rows):
        out["time saved"] = [1 - float(r["system_s"]) / float(r["manual_s"]) for r in rows]
    return out


if __name__ == "__main__":
    targets = {"SUS": 75, "relevance": 4.0, "time saved": 0.40}
    results = summarize(list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))))
    if not results:
        sys.exit("No participant has filled in the questionnaire yet.")
    for name, values in results.items():
        mean, ci = statistics.fmean(values), bootstrap_ci(values)
        interval = f", 95% interval {ci[0]:.2f} to {ci[1]:.2f}" if ci else ""
        print(f"{name}: {mean:.2f} (target {targets[name]}, {'met' if mean >= targets[name] else 'not met'}; "
              f"{len(values)} users{interval})")
