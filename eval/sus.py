"""System Usability Scale score for the pilot (target: at least 75).

Input CSV: one row per user with columns q1..q10, answers 1 (strongly disagree) to 5 (strongly agree).
Usage: python -m eval.sus pilot.csv
"""
import csv
import statistics
import sys


def sus_score(answers: list[int]) -> float:
    if len(answers) != 10 or not all(1 <= a <= 5 for a in answers):
        raise ValueError("SUS needs ten answers between 1 and 5")
    return 2.5 * sum(a - 1 if i % 2 == 0 else 5 - a for i, a in enumerate(answers))


if __name__ == "__main__":
    scores = [sus_score([int(row[f"q{i}"]) for i in range(1, 11)])
              for row in csv.DictReader(open(sys.argv[1], encoding="utf-8-sig"))]
    print(f"users={len(scores)}  mean SUS={statistics.mean(scores):.1f}  min={min(scores)}  max={max(scores)}")
