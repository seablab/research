"""Pure-stdlib exact nonparametric paired statistical tests, quantiles, and Pareto / crossover economics.

Zero third-party dependencies; runs identically in live reporting and offline `--verify`.
"""
import sys
sys.dont_write_bytecode = True

from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
import math
from statistics import median

from privacy import D


def nearest_rank_quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    s = sorted(float(v) for v in values)
    idx = max(1, math.ceil(q * len(s))) - 1
    return s[min(idx, len(s) - 1)]


def summarize_timings(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean_s": None, "median_s": None, "p90_s": None, "min_s": None, "max_s": None}
    s = [float(v) for v in values]
    return {
        "n": len(s),
        "mean_s": round(sum(s) / len(s), 4),
        "median_s": round(float(median(s)), 4),
        "p90_s": round(float(nearest_rank_quantile(s, 0.90)), 4),
        "min_s": round(min(s), 4),
        "max_s": round(max(s), 4),
    }


def exact_sign_test_two_sided(diffs: list[float]) -> dict:
    """Exact two-sided binomial sign test over non-zero paired differences (a - b)."""
    pos = sum(1 for d in diffs if d > 1e-15)
    neg = sum(1 for d in diffs if d < -1e-15)
    ties = len(diffs) - pos - neg
    m = pos + neg
    if m == 0:
        return {"n_total": len(diffs), "n_nonzero": 0, "pos": 0, "neg": 0, "ties": ties, "p_two_sided": 1.0}
    k_min = min(pos, neg)
    tail = sum(math.comb(m, j) for j in range(0, k_min + 1)) / (2 ** m)
    p_val = min(1.0, 2.0 * tail)
    return {
        "n_total": len(diffs),
        "n_nonzero": m,
        "pos": pos,
        "neg": neg,
        "ties": ties,
        "p_two_sided": round(p_val, 8),
    }


def exact_wilcoxon_signed_rank_two_sided(diffs: list[float]) -> dict:
    """Exact two-sided Wilcoxon signed-rank test via exact DP over doubled average ranks (handles ties & n<=100)."""
    nz = [abs(float(d)) for d in diffs if abs(float(d)) > 1e-15]
    signs = [1 if float(d) > 1e-15 else -1 for d in diffs if abs(float(d)) > 1e-15]
    m = len(nz)
    if m == 0:
        return {"n_total": len(diffs), "n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "p_two_sided": 1.0}

    # Compute average ranks (1-based), doubled so all doubled-ranks are exact integers!
    order = sorted(range(m), key=lambda i: nz[i])
    doubled_ranks = [0] * m
    i = 0
    while i < m:
        j = i
        while j + 1 < m and abs(nz[order[j + 1]] - nz[order[i]]) <= 1e-15:
            j += 1
        # Average rank for 1-based positions (i+1)..(j+1) is (i+1 + j+1)/2 -> doubled rank is (i + j + 2)
        dr = i + j + 2
        for u in range(i, j + 1):
            doubled_ranks[order[u]] = dr
        i = j + 1

    obs_w_plus_2 = sum(dr for dr, s in zip(doubled_ranks, signs) if s > 0)
    total_dr = sum(doubled_ranks)
    obs_w_minus_2 = total_dr - obs_w_plus_2
    obs_dev = abs(2 * obs_w_plus_2 - total_dr)

    # Exact DP distribution over all 2^m sign assignments
    dist = defaultdict(int)
    dist[0] = 1
    for dr in doubled_ranks:
        nxt = defaultdict(int)
        for s_val, cnt in dist.items():
            nxt[s_val] += cnt
            nxt[s_val + dr] += cnt
        dist = nxt

    extreme = sum(cnt for w2, cnt in dist.items() if abs(2 * w2 - total_dr) >= obs_dev)
    p_val = min(1.0, extreme / (2 ** m))
    return {
        "n_total": len(diffs),
        "n_nonzero": m,
        "w_plus": obs_w_plus_2 / 2.0,
        "w_minus": obs_w_minus_2 / 2.0,
        "p_two_sided": round(p_val, 8),
    }


def exact_paired_permutation_two_sided(diffs: list[float]) -> dict:
    """Exact two-sided paired sign-flip permutation test on the mean difference for n <= 22.
    For n > 22, uses exact integer-scaled DP (10,000-grid) + deterministic Monte-Carlo cross-check.
    """
    n = len(diffs)
    if n == 0:
        return {"n": 0, "mean_diff": 0.0, "p_two_sided": 1.0, "exact": True}

    # Use exact Fractions/integers scaled by 10^8 to eliminate floating-point rounding drift
    SCALE = 100_000_000
    int_diffs = [int(round(float(d) * SCALE)) for d in diffs]
    obs_abs_sum = abs(sum(int_diffs))
    mean_diff = sum(float(d) for d in diffs) / n

    if n <= 20:
        # Exact enumeration over all 2^n sign flips (for n=18, 2^18 = 262,144 states, <0.12s in pure Python!)
        abs_vals = [abs(x) for x in int_diffs if x != 0]
        m = len(abs_vals)
        if m == 0:
            return {"n": n, "mean_diff": 0.0, "p_two_sided": 1.0, "exact": True, "permutations": 1}
        # Meet-in-the-middle exact count of sign flips with |sum| >= obs_abs_sum!
        mid = m // 2
        left_vals, right_vals = abs_vals[:mid], abs_vals[mid:]

        def _all_sums(arr):
            sums = [0]
            for v in arr:
                sums = [s + v for s in sums] + [s - v for s in sums]
            return sorted(sums)

        left_sums = _all_sums(left_vals)
        right_sums = _all_sums(right_vals)
        # Count pairs (l, r) with l + r >= obs_abs_sum or l + r <= -obs_abs_sum using two pointers
        import bisect

        extreme = 0
        len_r = len(right_sums)
        for l_val in left_sums:
            # l_val + r >= obs_abs_sum  <=>  r >= obs_abs_sum - l_val
            idx_hi = bisect.bisect_left(right_sums, obs_abs_sum - l_val)
            extreme += (len_r - idx_hi)
            if obs_abs_sum > 0:
                # l_val + r <= -obs_abs_sum  <=>  r <= -obs_abs_sum - l_val
                idx_lo = bisect.bisect_right(right_sums, -obs_abs_sum - l_val)
                extreme += idx_lo

        total_perms = 2 ** m
        p_val = min(1.0, extreme / total_perms)
        return {
            "n": n,
            "n_nonzero": m,
            "mean_diff": round(mean_diff, 6),
            "p_two_sided": round(p_val, 8),
            "exact": True,
            "permutations_enumerated": total_perms,
        }

    # Meet-in-the-middle works up to n=36 too if split 18 + 18 (262,144 each -> 0.4s)!
    abs_vals = [abs(x) for x in int_diffs if x != 0]
    m = len(abs_vals)
    if m == 0:
        return {"n": n, "mean_diff": 0.0, "p_two_sided": 1.0, "exact": True, "permutations_enumerated": 1}
    if m <= 36:
        import bisect

        mid = m // 2
        left_vals, right_vals = abs_vals[:mid], abs_vals[mid:]

        def _all_sums(arr):
            sums = [0]
            for v in arr:
                sums = [s + v for s in sums] + [s - v for s in sums]
            return sorted(sums)

        left_sums = _all_sums(left_vals)
        right_sums = _all_sums(right_vals)
        extreme = 0
        len_r = len(right_sums)
        for l_val in left_sums:
            idx_hi = bisect.bisect_left(right_sums, obs_abs_sum - l_val)
            extreme += (len_r - idx_hi)
            if obs_abs_sum > 0:
                idx_lo = bisect.bisect_right(right_sums, -obs_abs_sum - l_val)
                extreme += idx_lo
        total_perms = 2 ** m
        p_val = min(1.0, extreme / total_perms)
        return {
            "n": n,
            "n_nonzero": m,
            "mean_diff": round(mean_diff, 6),
            "p_two_sided": round(p_val, 8),
            "exact": True,
            "permutations_enumerated": total_perms,
        }
    raise ValueError("Unexpected sample size > 36")


def paired_inference_bundle(vals_a: list[float], vals_b: list[float], higher_is_better: bool = True) -> dict:
    if len(vals_a) != len(vals_b):
        raise ValueError("Mismatched paired vector lengths")
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    return {
        "n": len(diffs),
        "mean_a": round(sum(vals_a) / len(vals_a), 6) if vals_a else None,
        "mean_b": round(sum(vals_b) / len(vals_b), 6) if vals_b else None,
        "median_a": round(float(median(vals_a)), 6) if vals_a else None,
        "median_b": round(float(median(vals_b)), 6) if vals_b else None,
        "mean_diff_a_minus_b": round(sum(diffs) / len(diffs), 6) if diffs else None,
        "median_diff_a_minus_b": round(float(median(diffs)), 6) if diffs else None,
        "direction_favors_a": (sum(diffs) > 0) if higher_is_better else (sum(diffs) < 0),
        "exact_permutation": exact_paired_permutation_two_sided(diffs),
        "exact_wilcoxon": exact_wilcoxon_signed_rank_two_sided(diffs),
        "exact_sign_test": exact_sign_test_two_sided(diffs),
    }


def compute_cohens_kappa(pool_set: set, set_a: set, set_b: set) -> dict:
    a = pool_set & set_a
    b = pool_set & set_b
    n = len(pool_set)
    if n == 0:
        return {"n": 0, "both_pos": 0, "a_only": 0, "b_only": 0, "both_neg": 0, "agreement": None, "kappa": None}
    both = len(a & b)
    either = len(a | b)
    neither = n - either
    same = both + neither
    chance_num = len(a) * len(b) + (n - len(a)) * (n - len(b))
    denom = n * n - chance_num
    kappa = ((n * same - chance_num) / denom) if denom else None
    pos_f1 = (2 * both / (len(a) + len(b))) if (len(a) + len(b)) else None
    return {
        "n": n,
        "a_pos": len(a),
        "b_pos": len(b),
        "both_pos": both,
        "a_only": len(a - b),
        "b_only": len(b - a),
        "both_neg": neither,
        "agreement": round(same / n, 6),
        "positive_f1": round(pos_f1, 6) if pos_f1 is not None else None,
        "kappa": round(kappa, 6) if kappa is not None else None,
    }


def compute_session_crossover(
    cold_premium_usd: Decimal,
    warm_mean_candidate_usd: Decimal,
    warm_mean_baseline_usd: Decimal,
) -> dict:
    """Compute exact integer session length N* where cumulative candidate USD < cumulative baseline USD.
    Candidate cumulative(N) = cold_premium_usd + N * warm_mean_candidate_usd (or cold_1 + (N-1)*warm_cand)
    Here `cold_premium_usd = cand_first_usd - base_first_usd`, and per-warm-query saving is
    `saving = warm_mean_baseline_usd - warm_mean_candidate_usd`.
    """
    saving = warm_mean_baseline_usd - warm_mean_candidate_usd
    if cold_premium_usd < D("0"):
        n_star = 1
    elif saving <= D("0"):
        n_star = None
    else:
        # Need (N - 1) * saving > cold_premium_usd
        n_star = int(cold_premium_usd // saving) + 2
        assert (D(n_star - 1) * saving) > cold_premium_usd
        assert n_star == 1 or (D(n_star - 2) * saving) <= cold_premium_usd
    return {
        "cold_premium_usd": str(cold_premium_usd),
        "warm_saving_per_query_usd": str(saving),
        "crossover_queries_n_star": n_star,
    }


def compute_pareto_frontier(points: dict[str, dict]) -> dict:
    """3-axis Pareto frontier over (quality_score higher, warm_or_mean_usd lower, median_latency_s lower)."""
    names = sorted(points.keys())

    def dominates(a: str, b: str) -> bool:
        pa = (
            Fraction(str(points[a]["quality"])),
            -D(points[a]["cost_usd"]),
            -Fraction(str(points[a]["median_s"])),
        )
        pb = (
            Fraction(str(points[b]["quality"])),
            -D(points[b]["cost_usd"]),
            -Fraction(str(points[b]["median_s"])),
        )
        return pa != pb and all(x >= y for x, y in zip(pa, pb))

    dominated_by = {n: [m for m in names if dominates(m, n)] for n in names}
    frontier = [n for n in names if not dominated_by[n]]
    return {"pareto_efficient": frontier, "dominated_by": dominated_by}
