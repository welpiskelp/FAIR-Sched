"""P5 paired statistics: Wilcoxon signed-rank test and Holm correction.

Plain numpy (scipy is not a dependency). The signed-rank test is two-sided,
drops zero differences (Wilcoxon's original rule), uses average ranks for
ties, and gives an **exact** p-value when there are no ties among the
non-zero absolute differences and n <= 60, otherwise the normal
approximation with tie and continuity correction. Tested against hand
computed values.
"""

from __future__ import annotations

import math

import numpy as np


def _ranks(a: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) of a 1-d array."""
    order = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), float)
    s = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def _exact_two_sided(w_plus: float, n: int) -> float:
    # number of subsets of {1..n} with rank sum k
    max_s = n * (n + 1) // 2
    counts = np.zeros(max_s + 1, dtype=object)
    counts[0] = 1
    for k in range(1, n + 1):
        counts[k:] = counts[k:] + counts[:-k].copy()
    total = 2 ** n
    w = int(round(w_plus))
    lo = min(w, max_s - w)
    p = 2 * sum(counts[: lo + 1]) / total
    return float(min(1.0, p))


def wilcoxon(diff) -> dict:
    """Two-sided signed-rank test of paired differences against 0."""
    d = np.asarray(diff, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return {"n": 0, "w_plus": 0.0, "p": 1.0, "method": "all zero"}
    r = _ranks(np.abs(d))
    w_plus = float(r[d > 0].sum())
    ties = len(np.unique(np.abs(d))) < n
    if not ties and n <= 60:
        return {"n": n, "w_plus": w_plus, "p": _exact_two_sided(w_plus, n), "method": "exact"}
    mean = n * (n + 1) / 4
    _, cnt = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (cnt ** 3 - cnt).sum() / 48
    if var <= 0:
        return {"n": n, "w_plus": w_plus, "p": 1.0, "method": "normal"}
    z = (abs(w_plus - mean) - 0.5) / math.sqrt(var)
    p = math.erfc(max(z, 0) / math.sqrt(2))
    return {"n": n, "w_plus": w_plus, "p": float(min(1.0, p)), "method": "normal"}


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, run = [0.0] * m, 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * pvals[i])
        adj[i] = min(1.0, run)
    return adj
