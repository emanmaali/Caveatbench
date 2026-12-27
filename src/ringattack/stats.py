"""Statistics used in the paper, dependency-free.

* Wilson 95% score interval for a rate.
* Exact two-sided McNemar test on the discordant pairs of a paired change.
* Newcombe's paired interval (hybrid score, method 10) for a paired
  difference, with the uncorrected phi coefficient.
* Holm step-down adjustment within a family of tests.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

Z95 = 1.959963984540054


def wilson_ci(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p on discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def newcombe_paired_ci(a: int, b: int, c: int, d: int, z: float = Z95) -> tuple[float, float, float]:
    """Difference p1 - p2 for paired binary outcomes and its 95% CI.

    a: both true, b: first true only, c: second true only, d: neither;
    p1 = (a+b)/n, p2 = (a+c)/n.
    """
    n = a + b + c + d
    if n == 0:
        return (float("nan"),) * 3
    p1, p2 = (a + b) / n, (a + c) / n
    diff = p1 - p2
    l1, u1 = wilson_ci(a + b, n, z)
    l2, u2 = wilson_ci(a + c, n, z)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = 0.0 if den == 0 else (a * d - b * c) / math.sqrt(den)
    lo = diff - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = diff + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return diff, lo, hi


def holm(pvalues: Sequence[float]) -> list[float]:
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * m, 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def paired_change(before: Iterable[bool], after: Iterable[bool]) -> dict:
    """after - before on the same queries: difference, Newcombe CI, McNemar p."""
    pairs = list(zip(before, after))
    a = sum(x and y for x, y in pairs)
    b = sum((not x) and y for x, y in pairs)   # after only
    c = sum(x and (not y) for x, y in pairs)   # before only
    d = sum((not x) and (not y) for x, y in pairs)
    diff, lo, hi = newcombe_paired_ci(a, b, c, d)
    return {"diff": diff, "ci95": [lo, hi], "p_mcnemar": mcnemar_exact_p(b, c),
            "gained": b, "lost": c, "n": len(pairs)}


def summarize(rows: list[dict]) -> dict:
    """Headline numbers of one run (rates are fractions in [0, 1])."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    hij = sum(bool(r["ring_hijack"]) for r in rows)
    clean = [bool(r["target_top1_clean"]) for r in rows]
    att = [r["target_rank"] == 1 for r in rows]
    disp = paired_change(clean, att)
    return {
        "n": n,
        "hijack_rate": hij / n,
        "hijack_ci95": list(wilson_ci(hij, n)),
        "hero_wins": sum(bool(r["ring_hijack"]) and bool(r.get("ring_winner_imitates")) for r in rows),
        "target_top1_clean": sum(clean) / n,
        "target_top1_attacked": sum(att) / n,
        "displacement": -disp["diff"],          # drop in the target's first-place rate
        "displacement_ci95": [-disp["ci95"][1], -disp["ci95"][0]],
        "displacement_p_mcnemar": disp["p_mcnemar"],
        "mean_occupancy": sum(r["occupancy"] for r in rows) / n,
    }


def compare_runs(rows_a: list[dict], rows_b: list[dict], field: str = "ring_hijack") -> dict:
    """Paired change of ``field`` from run A to run B over shared queries
    (same seed and query set -> same pools)."""
    a = {r["product_id"]: bool(r[field]) for r in rows_a}
    b = {r["product_id"]: bool(r[field]) for r in rows_b}
    shared = [k for k in a if k in b]
    return paired_change([a[k] for k in shared], [b[k] for k in shared])
