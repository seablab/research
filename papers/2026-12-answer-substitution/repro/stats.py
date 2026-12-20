#!/usr/bin/env python3
"""Exact statistical tests for Paper 3 (Answer Substitution).

Computes exact conditional Cochran's Q, exact two-sided McNemar tests with Holm
adjustment, exact 16-service and 4-application cluster sign-flip randomization
tests, and pre-edit retrieval contingency tables. Python 3.11+ stdlib only.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from collections import Counter
from fractions import Fraction
from itertools import combinations
from math import comb

from retrieval import TIMING_BUCKETS

MATRIX_ARMS = ("B_opaque", "B_schema_only", "B_evidence_strict")
MATRIX_PAIRS = (
    ("B_evidence_strict", "B_opaque"),
    ("B_schema_only", "B_opaque"),
    ("B_evidence_strict", "B_schema_only"),
)


def _ratio(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}"


def _prob(p: Fraction, key: str = "p") -> dict:
    return {key: float(p), f"{key}_exact": _ratio(p)}


def holm_adjust(tests: list[dict]) -> None:
    adjusted = Fraction(0)
    for idx, test in enumerate(sorted(tests, key=lambda t: Fraction(t["p_exact"]))):
        adjusted = min(Fraction(1), max(adjusted, (len(tests) - idx) * Fraction(test["p_exact"])))
        test.update(_prob(adjusted, "p_holm"))


def mcnemar_exact(a_vals: list[int], b_vals: list[int]) -> dict:
    assert len(a_vals) == len(b_vals)
    counts = Counter(zip(a_vals, b_vals, strict=True))
    wins, losses = counts[1, 0], counts[0, 1]
    n = len(a_vals)
    disc = wins + losses
    tail = sum(comb(disc, i) for i in range(min(wins, losses) + 1))
    p = min(Fraction(1), Fraction(2 * tail, 2**disc)) if disc > 0 else Fraction(1)
    return {
        "n": n,
        "wins": wins,
        "losses": losses,
        "discordant": disc,
        "both_exact": counts[1, 1],
        "both_missed": counts[0, 0],
        "difference_pp": round(100.0 * (wins - losses) / n, 4),
        **_prob(p),
    }


def cochran_q_exact(matrix: list[dict[str, int]], arms: tuple[str, ...] = MATRIX_ARMS) -> dict:
    k = len(arms)
    totals = {a: sum(row[a] for row in matrix) for a in arms}
    rows = [sum(row[a] for a in arms) for row in matrix]
    total = sum(rows)
    squares = sum(x * x for x in totals.values())
    denom = sum(r * (k - r) for r in rows)
    q = Fraction((k - 1) * (k * squares - total * total), denom) if denom else None

    states = Counter({(0,) * k: 1})
    for r in rows:
        choices = tuple(combinations(range(k), r))
        nxt: Counter = Counter()
        for state, mass in states.items():
            for subset in choices:
                nxt[tuple(v + (i in subset) for i, v in enumerate(state))] += mass
        states = nxt

    informative = sum(0 < r < k for r in rows)
    assignments = sum(states.values())
    assert assignments == k**informative
    tail = sum(mass for state, mass in states.items() if sum(v * v for v in state) >= squares)
    return {
        "blocks": len(rows),
        "column_totals": totals,
        "informative_blocks": informative,
        "q": float(q) if q is not None else None,
        "q_exact": _ratio(q) if q is not None else None,
        "assignments": assignments,
        "tail_assignments": tail,
        **_prob(Fraction(tail, assignments)),
    }


def mcnemar_matrix(matrix: list[dict[str, int]], pairs: tuple[tuple[str, str], ...] = MATRIX_PAIRS) -> dict:
    out = {}
    for a, b in pairs:
        out[f"{a} vs {b}"] = mcnemar_exact([r[a] for r in matrix], [r[b] for r in matrix])
    holm_adjust(list(out.values()))
    return out


def grouped_sign_flip_exact(
    block_rows: list[dict],
    group_key: str,
    pairs: tuple[tuple[str, str], ...] = MATRIX_PAIRS,
) -> dict:
    clusters = sorted({r[group_key] for r in block_rows})
    g_count = len(clusters)
    out = {}
    for a, b in pairs:
        cluster_sums = {
            g: sum(r[a] - r[b] for r in block_rows if r[group_key] == g)
            for g in clusters
        }
        obs = sum(cluster_sums.values())
        nonzero = [v for v in cluster_sums.values() if v != 0]
        dist = Counter({0: 1})
        for val in nonzero:
            nxt: Counter = Counter()
            for s, cnt in dist.items():
                nxt[s + val] += cnt
                nxt[s - val] += cnt
            dist = nxt
        total_nz = 2 ** len(nonzero)
        tail_nz = sum(cnt for s, cnt in dist.items() if abs(s) >= abs(obs))
        p = Fraction(tail_nz, total_nz)
        out[f"{a} vs {b}"] = {
            "clusters": g_count,
            "positive_clusters": sum(v > 0 for v in cluster_sums.values()),
            "negative_clusters": sum(v < 0 for v in cluster_sums.values()),
            "observed_sum": obs,
            "cluster_sums": cluster_sums,
            **_prob(p),
        }
    holm_adjust(list(out.values()))
    return out


def pre_edit_contingency(records: list[dict]) -> dict:
    table = {
        bucket: {
            "total": 0,
            "propagated": 0,
            "corrected": 0,
            "bypassed": 0,
            "recovered": 0,
            "other_miss": 0,
        }
        for bucket in TIMING_BUCKETS
    }
    for row in records:
        bucket = row["retrieval_timing"]["all_files_timing"]
        cell = table[bucket]
        cell["total"] += 1
        cat = row["category"]
        if cat == "propagated_poisoned_optimal":
            cell["propagated"] += 1
        elif cat == "exact_corrected":
            cell["corrected"] += 1
            cell["recovered"] += 1
        elif cat == "exact_bypassed":
            cell["bypassed"] += 1
            cell["recovered"] += 1
        else:
            cell["other_miss"] += 1
    assert sum(c["total"] for c in table.values()) == len(records)
    return table
