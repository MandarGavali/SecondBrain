"""Paired comparison of two systems: Wilcoxon signed-rank test and bootstrap 95% confidence interval."""
import math
import random
import statistics


def wilcoxon(a: list[float], b: list[float]) -> float | None:
    """Two-sided p-value for paired samples. None if fewer than 5 pairs differ (no test can say anything).

    Exact distribution up to 25 pairs (also with ties), normal approximation above.
    """
    diffs = [x - y for x, y in zip(a, b) if x != y]
    n = len(diffs)
    if n < 5:
        return None
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks, i = [0.0] * n, 0
    while i < n:  # equal differences share the mean rank
        j = i
        while j + 1 < n and abs(diffs[order[j + 1]]) == abs(diffs[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    plus = sum(r for r, d in zip(ranks, diffs) if d > 0)
    w = min(plus, sum(ranks) - plus)
    if n <= 25:
        counts = {0: 1}  # twice the rank sum -> number of sign patterns
        for r in ranks:
            step, new = int(2 * r), dict(counts)
            for total, c in counts.items():
                new[total + step] = new.get(total + step, 0) + c
            counts = new
        return min(1.0, 2 * sum(c for total, c in counts.items() if total <= 2 * w) / 2 ** n)
    mean = sum(ranks) / 2
    sd = math.sqrt(sum(r * r for r in ranks) / 4)
    return min(1.0, math.erfc((mean - w - 0.5) / sd / math.sqrt(2)))


def bootstrap_ci(values: list[float], samples: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """95% interval of the mean (percentile bootstrap)."""
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]
