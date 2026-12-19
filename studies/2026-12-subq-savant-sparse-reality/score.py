"""Standalone zero-dependency deterministic scorer & SVG chart generator for Study 2 v2.1 (`subq-savant-1.4` Reality Check).

v2.1 Audit Upgrades (Dec 9, 2026):
  - B1: Blind two-reviewer diffuse adjudication sensitivity (`generator_key`, `excl_kib_unit_mismatch`,
        `clean_or_split_only`, `unanimously_clean_only`) + task- & record-level recall, omissions, false IDs.
  - B3: Explicit `v21_bm25h1_diagnostic` section for matched BM25-first Hop-1 (20+20) binary runs,
        with item-by-item paired diffs vs v2.0 2-hop Hybrid RAG and vs `savant-1.4-full`.
  - B4: Full-body span availability (rejecting closing-delimiter-only fragments) & conditional accuracy given full bodies.
  - B5: Uniform 3-rule JSON parser sensitivity (`strict_whole_json`, `archived_extractor`, `last_complete_json`)
        applied identically across every primary and v2.1 arm.
  - B6: Cache-state detection from actual `cached_tokens > 0` receipts; per-arena cost/latency computed first;
        pooled equal-arena and task-weighted amortized 10-query costs & true cached-only medians (`11.53s` over 46 calls).
  - B7: Explicit `cache_boundary` section for the dated 12-call 3-layout 64K probe; exact unrounded post-prime
        cache-hit fraction range (`0.9977-0.99997`) and `reasoning_streamed` receipt counts on scaling rows.
  - M2: Conditional count & sum consistency check across every parsed diffuse reply against ground-truth REV deltas.
  - M4/m3: Full-precision exact two-sided McNemar p-values (no rounding tiny tails to 0.0), exact whole-cluster
        sign-flip permutation p-values (`template_id` / `domain_id`), and Holm step-down family adjustments.
  - M6: 2-hop planner diagnostics (sufficient claims, no-followup turns, malformed plans, Hop-2 cache reads).
  - M7: Retry-inclusive wall-clock latency medians (all calls and cached-only) alongside final-attempt medians.
  - M11/M12: Explicit binary confusion counts (`tp/fn/invalid_contra`, `tn/fp/invalid_nocontra`), true
        `negative_control_tnr = tn / n_nocontra`, and terminal-failure / expected-task-count accounting.
  - m1/m2/m6: Row-derived token/cap summaries, archive inventory counts, and strict diffuse accuracy on SVG charts 06/07.

Usage:
    python3 score.py --tasks tasks.jsonl --runs-dir runs --out-json scored.json --charts-dir charts
"""
import argparse
import collections
from datetime import datetime
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.isdir(os.path.join(REPO_ROOT, "subq_bench")) and REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

SCALING_TIERS = ["64K", "256K", "512K", "1M", "2M", "3M", "3.85M"]


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s)) - 1)))
    return round(s[idx], 3)


def _exact_two_sided_sign_p(b: int, c: int) -> float:
    """Full-precision exact two-sided binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Use math.ldexp for exact division by 2**n without precision loss or rounding tiny tails to 0.0
    tail = math.ldexp(sum(math.comb(n, i) for i in range(k + 1)), -n)
    return min(1.0, 2.0 * tail)


def _fmt_p(p: float) -> str:
    if p >= 0.001:
        return f"{p:.6f}"
    return f"{p:.4e}"


def _holm_adjust(p_map: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for a named comparison family."""
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (name, pval) in enumerate(items):
        val = min(1.0, (m - idx) * pval)
        running_max = max(running_max, val)
        adj[name] = running_max
    return adj


def _exact_cluster_sign_flip_p(
    ref_map: dict[str, bool],
    other_map: dict[str, bool],
    tasks_by_id: dict[str, dict],
) -> dict:
    """Exact two-sided whole-cluster sign-flip permutation p-value grouped by template_id / domain_id."""
    shared = sorted(set(ref_map) & set(other_map))
    cluster_diffs: dict[tuple[str, str], int] = collections.defaultdict(int)
    for tid in shared:
        t = tasks_by_id[tid]
        cid = ("T", t["template_id"]) if t.get("template_id") else ("D", t.get("domain_id") or tid)
        cluster_diffs[cid] += int(bool(ref_map[tid])) - int(bool(other_map[tid]))
    nz = [v for v in cluster_diffs.values() if v != 0]
    k = len(nz)
    if k == 0:
        return {"p": 1.0, "p_formatted": "1.000000", "n_clusters": len(cluster_diffs), "n_nonzero_clusters": 0}
    obs = abs(sum(nz))
    ge = 0
    total = 1 << k
    for mask in range(total):
        s = 0
        for bit, val in enumerate(nz):
            s += val if ((mask >> bit) & 1) else -val
        if abs(s) >= obs:
            ge += 1
    p = ge / total
    return {"p": p, "p_formatted": _fmt_p(p), "n_clusters": len(cluster_diffs), "n_nonzero_clusters": k}


def _clopper_pearson_ci95(k: int, n: int) -> list[float]:
    """Exact two-sided 95% Clopper-Pearson binomial CI (conditional on i.i.d. binomial assumptions)."""
    if n <= 0:
        return [0.0, 1.0]

    def binom_cdf_le(p: float, hi: int) -> float:
        return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(hi + 1))

    def binom_cdf_ge(p: float, lo: int) -> float:
        return sum(math.comb(n, i) * (p ** i) * ((1.0 - p) ** (n - i)) for i in range(lo, n + 1))

    alpha2 = 0.025
    if k == 0:
        lo_p = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            m = 0.5 * (a + b)
            if binom_cdf_ge(m, k) < alpha2:
                a = m
            else:
                b = m
        lo_p = 0.5 * (a + b)

    if k == n:
        hi_p = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(60):
            m = 0.5 * (a + b)
            if binom_cdf_le(m, k) > alpha2:
                a = m
            else:
                b = m
        hi_p = 0.5 * (a + b)

    return [round(lo_p, 4), round(hi_p, 4)]


def _ols_linear_fit(xs: list[float], ys: list[float]) -> dict | None:
    if len(xs) < 2:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return None
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0 else 1.0
    return {"slope_s_per_m": round(slope, 3), "intercept_s": round(intercept, 3), "r2": round(r2, 4), "n_points": len(xs)}


def _parse_utc(ts: str | None) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _retry_wall_s(r: dict) -> float | None:
    """Retry-inclusive request-to-result wall time in seconds."""
    if r.get("wall_e2e_s") is not None:
        return float(r["wall_e2e_s"])
    atts = r.get("attempts") or []
    t0 = _parse_utc(atts[0].get("started_utc")) if (atts and isinstance(atts[0], dict)) else None
    if t0 is None:
        t0 = _parse_utc(r.get("started_utc"))
    t1 = _parse_utc(r.get("finished_utc"))
    if t0 is not None and t1 is not None and t1 >= t0:
        return round(t1 - t0, 3)
    if r.get("elapsed_s") is not None:
        return float(r["elapsed_s"])
    return None


def _row_cached_tokens(r: dict) -> int:
    if r.get("cached_tokens") is not None:
        return int(r["cached_tokens"])
    return int(((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)


def _row_prompt_tokens(r: dict) -> int | None:
    if r.get("prompt_tokens") is not None:
        return int(r["prompt_tokens"])
    pt = (r.get("usage") or {}).get("prompt_tokens")
    return int(pt) if pt is not None else None


def _row_completion_tokens(r: dict) -> int:
    if r.get("completion_tokens") is not None:
        return int(r["completion_tokens"])
    return int((r.get("usage") or {}).get("completion_tokens") or 0)


def _row_reasoning_tokens(r: dict) -> int:
    if r.get("reasoning_tokens") is not None:
        return int(r["reasoning_tokens"])
    return int(((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)


def _parse_strict_whole_json(raw: str | None) -> dict | None:
    """Rule 1 (B5): Decode the entire reply string as a single JSON object."""
    if not raw or not isinstance(raw, str):
        return None
    try:
        obj = json.loads(raw.strip())
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _parse_last_complete_json(raw: str | None) -> dict | None:
    """Rule 3 (B5): Extract the last complete JSON dict object from raw reply text."""
    if not raw or not isinstance(raw, str):
        return None
    dec = json.JSONDecoder()
    last_obj = None
    i = 0
    n = len(raw)
    while i < n:
        idx = raw.find("{", i)
        if idx < 0:
            break
        try:
            obj, end = dec.raw_decode(raw, idx)
            if isinstance(obj, dict):
                last_obj = obj
            i = end
        except Exception:
            i = idx + 1
    return last_obj


def _visible_tps(r: dict) -> float | None:
    """Honest client-observed visible streaming tok/s (excluding hidden pre-content reasoning tokens)."""
    if r.get("visible_stream_tok_per_s") is not None:
        return float(r["visible_stream_tok_per_s"])
    ct = _row_completion_tokens(r)
    rt = _row_reasoning_tokens(r)
    vis = max(0, ct - rt)
    e2e = r.get("elapsed_s")
    fc = r.get("first_content_s") or r.get("ttft_s")
    if vis > 0 and e2e is not None and fc is not None and float(e2e) > float(fc):
        return round(vis / (float(e2e) - float(fc)), 2)
    return None


def score_scaling(rows: list[dict]) -> dict:
    by_tier = collections.defaultdict(lambda: {"cold": [], "warm": [], "warm_prime": [], "errors": []})
    all_uncached_xs, all_uncached_ys = [], []
    post_prime_ratios = []
    reasoning_streamed_n = 0
    total_ok_n = 0
    max_tokens_seen = set()

    for r in rows:
        if r.get("section") != "scaling":
            continue
        t = r["tier"]
        if r.get("max_tokens") is not None:
            max_tokens_seen.add(int(r["max_tokens"]))
        if r.get("status") != "ok":
            by_tier[t]["errors"].append(r)
            continue
        total_ok_n += 1
        if r.get("reasoning_streamed") is True:
            reasoning_streamed_n += 1
        cm = r.get("cache_mode", "cold")
        by_tier[t][cm].append(r)
        pt = _row_prompt_tokens(r)
        ctok = _row_cached_tokens(r)
        if cm in ("cold", "warm_prime") and pt and r.get("ttft_s") is not None and ctok == 0:
            all_uncached_xs.append(pt / 1e6)
            all_uncached_ys.append(float(r["ttft_s"]))
        if cm == "warm" and pt:
            post_prime_ratios.append(ctok / max(1, pt))

    summary = {}
    cold_xs, cold_ys = [], []
    warm_xs, warm_ys = [], []
    for tier in SCALING_TIERS:
        bucket = by_tier.get(tier)
        if not bucket:
            continue
        cold = bucket["cold"]
        warm = bucket["warm"]
        all_ok = cold + bucket["warm_prime"] + warm
        if not all_ok and not bucket["errors"]:
            continue

        def stats(arr):
            if not arr:
                return None
            ttfts = [float(x["ttft_s"]) for x in arr if x.get("ttft_s") is not None]
            e2es = [float(x["elapsed_s"]) for x in arr if x.get("elapsed_s") is not None]
            walls = [w for x in arr if (w := _retry_wall_s(x)) is not None]
            vtps = [v for x in arr if (v := _visible_tps(x)) is not None]
            e2e_tps = [float(x["e2e_output_tok_per_s"]) for x in arr if x.get("e2e_output_tok_per_s") is not None]
            costs = [float(x["cost_usd"]) for x in arr if x.get("cost_usd") is not None]
            pts = [p for x in arr if (p := _row_prompt_tokens(x)) is not None]
            ctoks = [_row_cached_tokens(x) for x in arr]
            rtoks = [_row_reasoning_tokens(x) for x in arr]
            first_ok = sum(1 for x in arr if x.get("first_attempt_ok", True))
            ratios = [c / max(1, p) for c, p in zip(ctoks, pts)] if pts else []
            cache_ratio = (sum(ctoks) / max(1, sum(pts))) if pts else 0.0
            return {
                "n": len(arr),
                "first_attempt_ok_n": first_ok,
                "mean_prompt_tokens": int(round(sum(pts) / len(pts))) if pts else None,
                "prompt_tokens_min": min(pts) if pts else None,
                "prompt_tokens_max": max(pts) if pts else None,
                "cache_hit_ratio": round(cache_ratio, 6),
                "cache_hit_ratio_min": round(min(ratios), 6) if ratios else None,
                "cache_hit_ratio_max": round(max(ratios), 6) if ratios else None,
                "ttft_p50_s": round(statistics.median(ttfts), 3) if ttfts else None,
                "ttft_p95_s": _pct(ttfts, 0.95),
                "ttft_obs_s": [round(v, 3) for v in ttfts],
                "e2e_p50_s": round(statistics.median(e2es), 3) if e2es else None,
                "e2e_p95_s": _pct(e2es, 0.95),
                "retry_wall_p50_s": round(statistics.median(walls), 3) if walls else None,
                "visible_stream_tok_s_p50": round(statistics.median(vtps), 2) if vtps else None,
                "visible_stream_tok_s_obs": [round(v, 2) for v in vtps],
                "e2e_tok_s_p50": round(statistics.median(e2e_tps), 2) if e2e_tps else None,
                "median_reasoning_tokens": int(round(statistics.median(rtoks))) if rtoks else 0,
                "mean_cost_usd": round(sum(costs) / len(costs), 5) if costs else None,
            }

        c_st = stats(cold)
        w_st = stats(warm)
        if c_st and c_st["mean_prompt_tokens"] and c_st["ttft_p50_s"] is not None:
            cold_xs.append(c_st["mean_prompt_tokens"] / 1e6)
            cold_ys.append(c_st["ttft_p50_s"])
        if w_st and w_st["mean_prompt_tokens"] and w_st["ttft_p50_s"] is not None:
            warm_xs.append(w_st["mean_prompt_tokens"] / 1e6)
            warm_ys.append(w_st["ttft_p50_s"])
        speedup = round(c_st["ttft_p50_s"] / max(0.001, w_st["ttft_p50_s"]), 2) if (c_st and w_st and c_st["ttft_p50_s"] and w_st["ttft_p50_s"]) else None
        cost_ratio = round(c_st["mean_cost_usd"] / max(1e-6, w_st["mean_cost_usd"]), 2) if (c_st and w_st and c_st["mean_cost_usd"] and w_st["mean_cost_usd"]) else None
        summary[tier] = {
            "cold": c_st,
            "warm": w_st,
            "ttft_cache_speedup": speedup,
            "cost_cache_reduction_x": cost_ratio,
            "n_errors": len(bucket["errors"]),
            "errors": [{"mode": e.get("cache_mode"), "status": e.get("status"), "code": e.get("error_code"), "msg": e.get("error_message")} for e in bucket["errors"]],
        }
    return {
        "tiers": summary,
        "linear_fit_cold_ttft": _ols_linear_fit(cold_xs, cold_ys),
        "linear_fit_all_uncached_ttft": _ols_linear_fit(all_uncached_xs, all_uncached_ys),
        "linear_fit_warm_ttft": _ols_linear_fit(warm_xs, warm_ys),
        "completed_ok_n": total_ok_n,
        "reasoning_streamed_true_n": reasoning_streamed_n,
        "max_tokens_observed": sorted(max_tokens_seen),
        "post_prime_completed_n": len(post_prime_ratios),
        "post_prime_cached_hits_n": sum(1 for r in post_prime_ratios if r > 0),
        "post_prime_cache_fraction_min": round(min(post_prime_ratios), 6) if post_prime_ratios else None,
        "post_prime_cache_fraction_max": round(max(post_prime_ratios), 6) if post_prime_ratios else None,
    }


def score_cache_boundary(rows: list[dict]) -> dict:
    """B7: Score the dated 12-call 3-layout 64K prefix-cache boundary probe."""
    by_layout = collections.defaultdict(list)
    for r in rows:
        if r.get("section") != "cache_boundary":
            continue
        by_layout[r.get("layout", "unknown")].append(r)

    layouts_out = {}
    for layout, rlist in by_layout.items():
        rlist_sorted = sorted(rlist, key=lambda x: int(x.get("round_idx", 0)))
        ok = [r for r in rlist_sorted if r.get("status") == "ok"]
        errs = [r for r in rlist_sorted if r.get("status") != "ok"]
        post_all = [r for r in rlist_sorted if r.get("is_post_prime")]
        post_ok = [r for r in post_all if r.get("status") == "ok"]
        # True post-successful-prime caching opportunities (after the first status=="ok" call for that layout)
        post_first_ok = ok[1:] if len(ok) > 1 else []
        post_cached = [r for r in post_first_ok if _row_cached_tokens(r) > 0]
        fracs = [_row_cached_tokens(r) / max(1, _row_prompt_tokens(r) or 1) for r in post_first_ok]
        layouts_out[layout] = {
            "n_total": len(rlist_sorted),
            "n_ok": len(ok),
            "n_errors": len(errs),
            "post_prime_opportunities_n": len(post_all),
            "post_prime_ok_n": len(post_ok),
            "post_first_ok_opportunities_n": len(post_first_ok),
            "post_prime_cached_hits_n": len(post_cached),
            "post_prime_cache_fraction_min": round(min(fracs), 6) if fracs else None,
            "post_prime_cache_fraction_max": round(max(fracs), 6) if fracs else None,
            "per_call": [
                {
                    "phase": r.get("phase"),
                    "round_idx": r.get("round_idx"),
                    "order_pos": r.get("order_pos"),
                    "status": r.get("status"),
                    "prompt_tokens": _row_prompt_tokens(r),
                    "cached_tokens": _row_cached_tokens(r) if r.get("status") == "ok" else None,
                    "cache_hit_fraction": r.get("cache_hit_fraction"),
                    "ttft_s": r.get("ttft_s"),
                    "first_content_s": r.get("first_content_s"),
                    "elapsed_s": r.get("elapsed_s"),
                    "wall_e2e_s": r.get("wall_e2e_s"),
                    "reasoning_streamed": r.get("reasoning_streamed"),
                    "n_attempts": r.get("n_attempts"),
                    "first_attempt_ok": r.get("first_attempt_ok"),
                    "cost_usd": r.get("cost_usd"),
                    "started_utc": r.get("started_utc"),
                    "finished_utc": r.get("finished_utc"),
                    "error_status": r.get("error_status"),
                    "error_code": r.get("error_code"),
                    "error_message": r.get("error_message"),
                }
                for r in rlist_sorted
            ],
        }
    return {
        "tier": "64K",
        "n_rows": sum(len(v) for v in by_layout.values()),
        "layouts": layouts_out,
    }


def score_single_task(parsed: dict | None, task: dict, rev_deltas: dict | None = None) -> dict:
    p = parsed if isinstance(parsed, dict) else {}
    parsed_present = isinstance(parsed, dict) and len(parsed) > 0
    fam = task["family"]
    ev_truth = set(task.get("evidence_ids") or [])
    ev_pred_list = [str(x).strip() for x in (p.get("evidence_ids") or []) if str(x).strip()]
    ev_pred = set(ev_pred_list)
    ev_recall = len(ev_truth & ev_pred) / len(ev_truth) if ev_truth else 1.0
    exact_ev_set = (ev_truth == ev_pred) if ev_truth else True
    all_ev_cited = ev_truth.issubset(ev_pred) if ev_truth else True
    false_pos_ids = sorted(ev_pred - ev_truth)
    omitted_ids = sorted(ev_truth - ev_pred)

    if fam == "diffuse_aggregation":
        try:
            pred_delta = int(round(float(p.get("net_delta"))))
        except (TypeError, ValueError):
            pred_delta = None
        try:
            pred_count = int(round(float(p.get("event_count"))))
        except (TypeError, ValueError):
            pred_count = None
        delta_exact = (pred_delta == task["truth_net_delta"])
        count_exact = (pred_count == task["truth_event_count"])
        abs_err = abs(pred_delta - task["truth_net_delta"]) if pred_delta is not None else None
        raw_ok = bool(delta_exact and count_exact)

        # M2: Conditional arithmetic consistency against cited unique REV IDs
        cond_arith_ok = None
        if parsed_present and pred_delta is not None and pred_count is not None and rev_deltas is not None:
            if all(rid in rev_deltas and rev_deltas[rid].get("delta") is not None for rid in ev_pred):
                expected_sum = sum(int(rev_deltas[rid]["delta"]) for rid in ev_pred)
                cond_arith_ok = bool((pred_count == len(ev_pred)) and (pred_delta == expected_sum))
            else:
                cond_arith_ok = False

        return {
            "parsed_present": parsed_present,
            "correct": raw_ok,
            "strict_correct": bool(raw_ok and exact_ev_set),
            "delta_exact": delta_exact,
            "count_exact": count_exact,
            "abs_delta_err": abs_err,
            "exact_evidence_set": exact_ev_set,
            "all_evidence_cited": all_ev_cited,
            "evidence_recall": round(ev_recall, 4),
            "ev_hits_n": len(ev_truth & ev_pred),
            "ev_truth_n": len(ev_truth),
            "false_pos_ids_n": len(false_pos_ids),
            "omitted_ids_n": len(omitted_ids),
            "cited_all_in_gold": len(false_pos_ids) == 0,
            "empty_evidence": len(ev_pred) == 0,
            "cond_arith_consistent": cond_arith_ok,
        }

    # subtle_contradiction or no_contradiction_control
    raw_v = str(p.get("verdict") or "").strip().lower().replace("-", "_").replace(" ", "_")
    if raw_v in ("contradiction", "yes", "true", "violation"):
        pred_v = "contradiction"
    elif raw_v in ("no_contradiction", "consistent", "no", "false", "none"):
        pred_v = "no_contradiction"
    else:
        pred_v = None
    verdict_ok = (pred_v == task["truth_verdict"])
    return {
        "parsed_present": parsed_present,
        "correct": bool(verdict_ok),
        "strict_correct": bool(verdict_ok and exact_ev_set),
        "pred_verdict": pred_v,
        "truth_verdict": task["truth_verdict"],
        "exact_evidence_set": exact_ev_set,
        "all_evidence_cited": all_ev_cited,
        "evidence_recall": round(ev_recall, 4),
        "ev_hits_n": len(ev_truth & ev_pred),
        "ev_truth_n": len(ev_truth),
        "false_pos_ids_n": len(false_pos_ids),
        "omitted_ids_n": len(omitted_ids),
    }


def _summarize_task_slice(
    slice_rows: list[dict],
    *,
    tasks_by_id: dict[str, dict],
    first_by_task: dict[str, dict],
    terminal_error_tids: set[str],
    expected_n: int | None = None,
    cold_sample_rows: list[dict] | None = None,
    adjudication: dict | None = None,
    rev_deltas: dict | None = None,
    arm_body_spans: dict | None = None,
    per_arena_summaries: dict | None = None,
) -> dict:
    if not slice_rows:
        return {}

    scored = [
        (r, tasks_by_id[r["task_id"]], score_single_task(r.get("parsed"), tasks_by_id[r["task_id"]], rev_deltas=rev_deltas))
        for r in slice_rows
    ]
    n = len(scored)
    raw_n = sum(1 for _, _, s in scored if s["correct"])
    strict_n = sum(1 for _, _, s in scored if s["strict_correct"])

    # B5: Uniform 3-rule JSON parser sensitivity across all rows in this slice
    parser_sens = {}
    for rule_name in ("strict_whole_json", "archived_extractor", "last_complete_json"):
        p_cnt = r_cnt = s_cnt = 0
        for r, t, s_arch in scored:
            if rule_name == "archived_extractor":
                p_obj = r.get("parsed") if isinstance(r.get("parsed"), dict) else None
                sc_res = s_arch
            elif rule_name == "strict_whole_json":
                p_obj = _parse_strict_whole_json(r.get("raw_text"))
                sc_res = score_single_task(p_obj, t, rev_deltas=rev_deltas) if p_obj is not None else {"correct": False, "strict_correct": False}
            else:
                p_obj = _parse_last_complete_json(r.get("raw_text"))
                sc_res = score_single_task(p_obj, t, rev_deltas=rev_deltas) if p_obj is not None else {"correct": False, "strict_correct": False}
            if p_obj is not None:
                p_cnt += 1
            if sc_res["correct"]:
                r_cnt += 1
            if sc_res["strict_correct"]:
                s_cnt += 1
        parser_sens[rule_name] = {
            "parsed_n": p_cnt,
            "parsed_rate": round(p_cnt / n, 4),
            "raw_correct_n": r_cnt,
            "strict_verified_n": s_cnt,
            "strict_verified_accuracy": round(s_cnt / n, 4),
        }

    # Reliability & retry-inclusive wall-clock latency (M7)
    first_attempt_ok_n = sum(
        1 for r in slice_rows
        if first_by_task.get(r["task_id"], {}).get("status") == "ok" and r.get("first_attempt_ok", True)
    )
    total_attempts = sum(int(r.get("n_attempts") or 1) for r in slice_rows)
    total_retries = sum(max(0, int(r.get("n_attempts") or 1) - 1) for r in slice_rows)

    diff = [(r, t, s) for r, t, s in scored if t["family"] == "diffuse_aggregation"]
    con = [(r, t, s) for r, t, s in scored if t["family"] == "subtle_contradiction"]
    ncon = [(r, t, s) for r, t, s in scored if t["family"] == "no_contradiction_control"]
    binary_all = con + ncon

    # M11: Explicit confusion counts (TP, FN, invalid_contra; TN, FP, invalid_nocontra)
    tp = sum(1 for _, _, s in con if s["pred_verdict"] == "contradiction")
    fn = sum(1 for _, _, s in con if s["pred_verdict"] == "no_contradiction")
    inv_con = sum(1 for _, _, s in con if s["pred_verdict"] is None)

    tn = sum(1 for _, _, s in ncon if s["pred_verdict"] == "no_contradiction")
    fp = sum(1 for _, _, s in ncon if s["pred_verdict"] == "contradiction")
    inv_ncon = sum(1 for _, _, s in ncon if s["pred_verdict"] is None)

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / len(con) if con else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / len(ncon) if ncon else 0.0
    true_tnr = tn / len(ncon) if ncon else 0.0

    strict_tp = sum(1 for _, _, s in con if s["strict_correct"])
    strict_tn = sum(1 for _, _, s in ncon if s["strict_correct"])
    binary_strict_n = strict_tp + strict_tn
    both_ev_retrieved_ncon = (
        sum(1 for r, _, _ in ncon if ((r.get("retrieval") or {}).get("evidence_recall") or 0) >= 0.999)
        if any(r.get("retrieval") for r, _, _ in ncon) else None
    )

    # B6: Cache state from actual receipts (`cached_tokens > 0`), plus strict >99%-cached separation (v2.1 Major #5)
    is_full_ctx = any(r.get("mode") == "full_context" for r in slice_rows)
    cached_rows = [r for r in slice_rows if _row_cached_tokens(r) > 0]
    cached_gt99_rows = [
        r for r in slice_rows
        if (_row_prompt_tokens(r) or 0) > 0 and (_row_cached_tokens(r) / max(1, _row_prompt_tokens(r) or 1)) >= 0.99
    ]
    uncached_rows_in_slice = [r for r in slice_rows if _row_cached_tokens(r) == 0]

    lats_all = [float(r["elapsed_s"]) for r in slice_rows if r.get("elapsed_s") is not None]
    ttfts_all = [float(r["ttft_s"]) for r in slice_rows if r.get("ttft_s") is not None]
    walls_all = [w for r in slice_rows if (w := _retry_wall_s(r)) is not None]
    costs_all = [float(r["cost_usd"]) for r in slice_rows if r.get("cost_usd") is not None]

    if is_full_ctx and cached_rows:
        warm_rows = cached_rows
    else:
        warm_rows = slice_rows

    warm_lats = [float(r["elapsed_s"]) for r in warm_rows if r.get("elapsed_s") is not None]
    warm_walls = [w for r in warm_rows if (w := _retry_wall_s(r)) is not None]
    warm_costs = [float(r["cost_usd"]) for r in warm_rows if r.get("cost_usd") is not None]
    gt99_costs = [float(r["cost_usd"]) for r in cached_gt99_rows if r.get("cost_usd") is not None]
    gt99_walls = [w for r in cached_gt99_rows if (w := _retry_wall_s(r)) is not None]
    cached_first_ok_n = sum(
        1 for r in cached_rows
        if first_by_task.get(r["task_id"], {}).get("status") == "ok" and r.get("first_attempt_ok", True)
    )
    cached_strict_n = sum(1 for r, _, s in scored if _row_cached_tokens(r) > 0 and s["strict_correct"])

    mean_batch_cost = (sum(costs_all) / len(costs_all)) if costs_all else 0.0
    mean_warm_cost = (sum(warm_costs) / len(warm_costs)) if warm_costs else 0.0

    # Per-arena vs pooled amortized 10-query cost (B6 fix!)
    cold_cost_used = None
    amort_equal_arena = None
    amort_task_weighted = None
    if per_arena_summaries and len(per_arena_summaries) > 1:
        # Pooled slice: combine pre-computed per-arena 10-query costs properly!
        a_list = list(per_arena_summaries.values())
        amort_equal_arena = sum(a["amortized_10q_cost_usd"] for a in a_list) / len(a_list)
        tot_n = sum(a["n_tasks"] for a in a_list)
        amort_task_weighted = sum(a["amortized_10q_cost_usd"] * a["n_tasks"] for a in a_list) / max(1, tot_n)
        amort_10q = amort_task_weighted
    else:
        if cold_sample_rows:
            cold_cost_used = sum(float(x["cost_usd"]) for x in cold_sample_rows) / len(cold_sample_rows)
            amort_10q = (cold_cost_used + 9.0 * mean_warm_cost) / 10.0
        elif is_full_ctx and uncached_rows_in_slice:
            cold_cost_used = sum(float(x["cost_usd"]) for x in uncached_rows_in_slice) / len(uncached_rows_in_slice)
            amort_10q = (cold_cost_used + 9.0 * mean_warm_cost) / 10.0
        else:
            amort_10q = mean_batch_cost

    # Diffuse details (B1, M2, m4, m5)
    diff_strict_n = sum(1 for _, _, s in diff if s["strict_correct"])
    diff_raw_n = sum(1 for _, _, s in diff if s["correct"])
    diff_task_rec = (sum(s["evidence_recall"] for _, _, s in diff) / len(diff)) if diff else None
    diff_rec_hits = sum(s["ev_hits_n"] for _, _, s in diff)
    diff_rec_tot = sum(s["ev_truth_n"] for _, _, s in diff)
    diff_record_rec = (diff_rec_hits / diff_rec_tot) if diff_rec_tot else None
    diff_fp_ids = sum(s["false_pos_ids_n"] for _, _, s in diff)
    diff_empty_or_inv = sum(1 for _, _, s in diff if (not s["parsed_present"]) or s["empty_evidence"])
    diff_omissions_missed = [s["omitted_ids_n"] for _, _, s in diff if not s["strict_correct"]]
    diff_parsed_n = sum(1 for _, _, s in diff if s["parsed_present"])
    diff_cond_arith_ok = sum(1 for _, _, s in diff if s["cond_arith_consistent"] is True)
    diff_all_in_gold_n = sum(1 for _, _, s in diff if s["parsed_present"] and s["cited_all_in_gold"])

    # B1: Blind adjudication sensitivity slices (task-filter AND revision-level recomputed keys!)
    diff_sensitivity = None
    diff_rev_sensitivity = None
    if adjudication and diff:
        adj_tasks = adjudication.get("tasks") or {}

        def _sens_bucket(allowed_diffuse_tids: set[str]):
            d_sub = [(r, t, s) for r, t, s in diff if t["task_id"] in allowed_diffuse_tids]
            all_sub = [(r, t, s) for r, t, s in scored if (t["family"] != "diffuse_aggregation") or (t["task_id"] in allowed_diffuse_tids)]
            d_strict = sum(1 for _, _, s in d_sub if s["strict_correct"])
            all_strict = sum(1 for _, _, s in all_sub if s["strict_correct"])
            return {
                "diffuse_n": len(d_sub),
                "diffuse_strict_n": d_strict,
                "diffuse_strict_accuracy": round(d_strict / len(d_sub), 4) if d_sub else None,
                "overall_n": len(all_sub),
                "overall_strict_n": all_strict,
                "overall_strict_accuracy": round(all_strict / len(all_sub), 4) if all_sub else None,
            }

        all_diff_tids = {t["task_id"] for _, t, _ in diff}
        excl_kib_tids = {tid for tid in all_diff_tids if not (adj_tasks.get(tid) or {}).get("unit_mismatch")}
        clean_or_split_tids = {tid for tid in all_diff_tids if (adj_tasks.get(tid) or {}).get("consensus_verdict") in ("unanimously_clean", "split_only")}
        unanimously_clean_tids = {tid for tid in all_diff_tids if (adj_tasks.get(tid) or {}).get("consensus_verdict") == "unanimously_clean"}
        diff_sensitivity = {
            "generator_key": _sens_bucket(all_diff_tids),
            "excl_kib_unit_mismatch": _sens_bucket(excl_kib_tids),
            "clean_or_split_only": _sens_bucket(clean_or_split_tids),
            "unanimously_clean_only": _sens_bucket(unanimously_clean_tids),
        }

        # Revision-level key sensitivity across eligible (non-unit-mismatch) diffuse items (v2.1 Blocker #2)
        if rev_deltas is not None:
            elig_diff = [(r, t, s) for r, t, s in diff if t["task_id"] in excl_kib_tids]
            rev_gen = rev_cs = rev_clear = 0
            for r, t, _ in elig_diff:
                at = adj_tasks.get(t["task_id"]) or {}
                p = r.get("parsed") if isinstance(r.get("parsed"), dict) else None
                if not p:
                    continue
                try:
                    pd = int(round(float(p.get("net_delta"))))
                    pc = int(round(float(p.get("event_count"))))
                except (TypeError, ValueError):
                    continue
                ev_pred = set(str(x).strip() for x in (p.get("evidence_ids") or []) if str(x).strip())

                key_gen = set(t.get("evidence_ids") or [])
                key_clear = set(at.get("consensus_clear_ids") or [])
                key_cs = key_clear | set(at.get("split_adjudicator_ids") or [])

                def _matches_key(kset: set[str]) -> bool:
                    ksum = sum(int(rev_deltas[rid]["delta"]) for rid in kset if rid in rev_deltas and rev_deltas[rid].get("delta") is not None)
                    return (ev_pred == kset) and (pc == len(kset)) and (pd == ksum)

                if _matches_key(key_gen):
                    rev_gen += 1
                if _matches_key(key_cs):
                    rev_cs += 1
                if _matches_key(key_clear):
                    rev_clear += 1
            diff_rev_sensitivity = {
                "eligible_diffuse_n": len(elig_diff),
                "generator_key_exact_n": rev_gen,
                "clear_plus_split_key_exact_n": rev_cs,
                "clear_only_key_exact_n": rev_clear,
            }

    # B4 & M6: Full-body span availability & 2-hop planner diagnostics for RAG arms
    rag_diag = None
    if arm_body_spans or any(r.get("retrieval") for r in slice_rows):
        b_id_both = b_body_both = b_cond_arch = b_cond_last = 0
        d_id_full = d_body_full = 0
        d_body_recs = []
        for r, t, s_arch in binary_all:
            tid = t["task_id"]
            sp = (arm_body_spans or {}).get(tid)
            if sp is None and isinstance((r.get("retrieval") or {}).get("final_full_body"), dict):
                fb = r["retrieval"]["final_full_body"]
                sp = {
                    "id_both": bool(fb.get("doc_id_present") and fb.get("chg_id_present")),
                    "body_both": bool(fb.get("both_full_bodies")),
                }
            if sp:
                if sp.get("id_both"):
                    b_id_both += 1
                if sp.get("body_both"):
                    b_body_both += 1
                    if s_arch["strict_correct"]:
                        b_cond_arch += 1
                    last_obj = _parse_last_complete_json(r.get("raw_text"))
                    if last_obj and score_single_task(last_obj, t)["strict_correct"]:
                        b_cond_last += 1
        for r, t, _ in diff:
            sp = (arm_body_spans or {}).get(t["task_id"])
            if sp:
                if sp["id_hits"] == sp["n"] and sp["n"] > 0:
                    d_id_full += 1
                if sp["body_full"]:
                    d_body_full += 1
                if sp["n"] > 0:
                    d_body_recs.append(sp["body_hits"] / sp["n"])

        # M6 planner diagnostics for 2-hop arms
        is_2hop = any("hop1_chunk_ids" in (r.get("retrieval") or {}) for r in slice_rows)
        planner_diag = None
        if is_2hop:
            claimed_suff = sum(1 for r in slice_rows if (r.get("retrieval") or {}).get("hop1_sufficient_claimed"))
            no_followup = sum(1 for r in slice_rows if not ((r.get("retrieval") or {}).get("followup_queries") or []))
            hop2_added = sum(1 for r in slice_rows if len((r.get("retrieval") or {}).get("hop2_new_chunk_ids") or []) > 0)
            hop2_cache_reads = sum(1 for r in slice_rows if int((r.get("hop2") or {}).get("cached_tokens") or 0) > 0)
            # Malformed plan: hop1 raw_text didn't parse as JSON dict
            malformed = sum(
                1 for r in slice_rows
                if _parse_last_complete_json((r.get("hop1") or {}).get("raw_text")) is None
            )
            planner_diag = {
                "planner_claimed_sufficient_n": claimed_suff,
                "planner_no_followup_n": no_followup,
                "planner_malformed_n": malformed,
                "hop2_added_chunks_tasks_n": hop2_added,
                "hop2_cache_read_n": hop2_cache_reads,
            }

        rag_diag = {
            "binary_id_both_n": b_id_both,
            "binary_full_body_both_n": b_body_both,
            "binary_conditional_strict_archived_given_full_body": {
                "correct": b_cond_arch,
                "denom": b_body_both,
                "rate": round(b_cond_arch / b_body_both, 4) if b_body_both else None,
            },
            "binary_conditional_strict_last_json_given_full_body": {
                "correct": b_cond_last,
                "denom": b_body_both,
                "rate": round(b_cond_last / b_body_both, 4) if b_body_both else None,
            },
            "diffuse_id_full_sets_n": d_id_full if diff else None,
            "diffuse_full_body_sets_n": d_body_full if diff else None,
            "diffuse_mean_body_recall": round(sum(d_body_recs) / len(d_body_recs), 4) if d_body_recs else None,
            "planner": planner_diag,
        }

    # m1/m2: row-derived token & cap ranges
    pts_all = [p for r in slice_rows if (p := _row_prompt_tokens(r)) is not None]
    cts_all = [_row_completion_tokens(r) for r in slice_rows]
    rts_all = [_row_reasoning_tokens(r) for r in slice_rows]
    ev_recs = [s["evidence_recall"] for _, _, s in scored]
    ret_recs = [float((r.get("retrieval") or {}).get("evidence_recall")) for r in slice_rows if (r.get("retrieval") or {}).get("evidence_recall") is not None]

    res = {
        "n_tasks": n,
        "expected_tasks_n": expected_n if expected_n is not None else n,
        "terminal_error_n": len(terminal_error_tids),
        "correct_n": raw_n,
        "strict_verified_n": strict_n,
        "overall_accuracy": round(raw_n / n, 4),
        "strict_verified_accuracy": round(strict_n / n, 4),
        "parser_sensitivity": parser_sens,
        "first_attempt_ok_n": first_attempt_ok_n,
        "first_attempt_rate": round(first_attempt_ok_n / n, 4),
        "cached_n": len(cached_rows),
        "cached_gt99_n": len(cached_gt99_rows),
        "cached_gt99_mean_cost_usd": round(sum(gt99_costs) / len(gt99_costs), 6) if gt99_costs else None,
        "cached_gt99_wall_median_s": round(statistics.median(gt99_walls), 3) if gt99_walls else None,
        "uncached_n": len(uncached_rows_in_slice),
        "cached_first_attempt_ok_n": cached_first_ok_n if cached_rows else None,
        "cached_only_strict_n": cached_strict_n if cached_rows else None,
        "cached_only_strict_accuracy": round(cached_strict_n / len(cached_rows), 4) if cached_rows else None,
        "total_attempts": total_attempts,
        "total_retries": total_retries,
        "binary_n": len(binary_all),
        "binary_strict_n": binary_strict_n,
        "binary_strict_accuracy": round(binary_strict_n / len(binary_all), 4) if binary_all else None,
        "diffuse_n": len(diff),
        "diffuse_exact_n": diff_raw_n,
        "diffuse_strict_verified_n": diff_strict_n,
        "diffuse_exact_accuracy": round(diff_raw_n / len(diff), 4) if diff else None,
        "diffuse_strict_verified_accuracy": round(diff_strict_n / len(diff), 4) if diff else None,
        "diffuse_delta_exact_rate": round(sum(1 for _, _, s in diff if s["delta_exact"]) / len(diff), 4) if diff else None,
        "diffuse_count_exact_rate": round(sum(1 for _, _, s in diff if s["count_exact"]) / len(diff), 4) if diff else None,
        "diffuse_mean_task_evidence_recall": round(diff_task_rec, 4) if diff_task_rec is not None else None,
        "diffuse_record_level_evidence_recall": round(diff_record_rec, 4) if diff_record_rec is not None else None,
        "diffuse_false_positive_ids_n": diff_fp_ids if diff else None,
        "diffuse_empty_or_invalid_n": diff_empty_or_inv if diff else None,
        "diffuse_omission_min": min(diff_omissions_missed) if diff_omissions_missed else 0,
        "diffuse_omission_max": max(diff_omissions_missed) if diff_omissions_missed else 0,
        "diffuse_parsed_n": diff_parsed_n if diff else None,
        "diffuse_conditional_arithmetic_consistent_n": diff_cond_arith_ok if (diff and rev_deltas is not None) else None,
        "diffuse_cited_all_in_gold_n": diff_all_in_gold_n if diff else None,
        "diffuse_sensitivity": diff_sensitivity,
        "diffuse_revision_level_sensitivity": diff_rev_sensitivity,
        "contradiction_n": len(con),
        "contradiction_tp": tp,
        "contradiction_fn": fn,
        "contradiction_invalid": inv_con,
        "contradiction_recall": round(rec, 4) if con else None,
        "contradiction_precision": round(prec, 4) if (con or ncon) else None,
        "contradiction_f1": round(f1, 4) if (con and ncon) else None,
        "contradiction_strict_cited_rate": round(strict_tp / len(con), 4) if con else None,
        "negative_control_n": len(ncon),
        "negative_control_tn": tn,
        "negative_control_fp_n": fp,
        "negative_control_invalid": inv_ncon,
        "negative_control_fpr": round(fpr, 4) if ncon else None,
        "negative_control_fpr_ci95_conditional": _clopper_pearson_ci95(fp, len(ncon)) if ncon else None,
        "negative_control_tnr": round(true_tnr, 4) if ncon else None,
        "negative_control_strict_verified_tnr": round(strict_tn / len(ncon), 4) if ncon else None,
        "negative_control_retriever_both_ev_n": both_ev_retrieved_ncon,
        "mean_cited_evidence_recall": round(sum(ev_recs) / len(ev_recs), 4),
        "mean_retriever_evidence_recall": round(sum(ret_recs) / len(ret_recs), 4) if ret_recs else None,
        "rag_diagnostics": rag_diag,
        "median_ttft_s": round(statistics.median(ttfts_all), 3) if ttfts_all else None,
        "median_latency_s": round(statistics.median(lats_all), 3) if lats_all else None,
        "warm_median_latency_s": round(statistics.median(warm_lats), 3) if warm_lats else None,
        "retry_wall_median_s": round(statistics.median(walls_all), 3) if walls_all else None,
        "retry_wall_cached_median_s": round(statistics.median(warm_walls), 3) if warm_walls else None,
        "retry_wall_max_s": round(max(walls_all), 3) if walls_all else None,
        "mean_cost_per_query_usd": round(mean_batch_cost, 5),
        "cold_cost_per_query_usd": round(cold_cost_used, 5) if cold_cost_used is not None else None,
        "warm_cost_per_query_usd": round(mean_warm_cost, 5),
        "amortized_10q_cost_usd": round(amort_10q, 5),
        "amortized_10q_cost_equal_arena_usd": round(amort_equal_arena, 5) if amort_equal_arena is not None else None,
        "amortized_10q_cost_task_weighted_usd": round(amort_task_weighted, 5) if amort_task_weighted is not None else None,
        "total_cost_usd": round(sum(costs_all), 4),
        "prompt_tokens_min": min(pts_all) if pts_all else None,
        "prompt_tokens_max": max(pts_all) if pts_all else None,
        "max_completion_tokens": max(cts_all) if cts_all else None,
        "max_reasoning_tokens": max(rts_all) if rts_all else None,
    }
    return res


def score_pareto_arm(
    rows: list[dict],
    tasks_by_id: dict[str, dict],
    *,
    section_name: str = "pareto",
    arena_ids: tuple[str, ...] = ("arena_1m", "arena_3m"),
    adjudication: dict | None = None,
    rev_deltas: dict | None = None,
    arm_body_spans: dict | None = None,
) -> dict:
    pareto_all = [r for r in rows if r.get("section") == section_name and r.get("task_id") in tasks_by_id]
    first_by_task: dict[str, dict] = {}
    ok_by_task: dict[str, dict] = {}
    seen_tids: set[str] = set()
    for r in pareto_all:
        tid = r["task_id"]
        seen_tids.add(tid)
        if tid not in first_by_task:
            first_by_task[tid] = r
        if r.get("status") == "ok":
            ok_by_task[tid] = r

    terminal_errors = seen_tids - set(ok_by_task)
    ok_rows = [ok_by_task[tid] for tid in ok_by_task]
    uncached_rows = [r for r in rows if r.get("section") == "pareto_uncached" and r.get("status") == "ok" and r["task_id"] in tasks_by_id]

    # B6: Compute per-arena summaries FIRST so pooled amortized costs never mix arenas or cold primes!
    by_arena = {}
    for aid in arena_ids:
        sub = [r for r in ok_rows if r.get("arena_id") == aid]
        cold_sub = [r for r in uncached_rows if r.get("arena_id") == aid]
        term_sub = {tid for tid in terminal_errors if tasks_by_id[tid]["arena_id"] == aid}
        if sub:
            by_arena[aid] = _summarize_task_slice(
                sub,
                tasks_by_id=tasks_by_id,
                first_by_task=first_by_task,
                terminal_error_tids=term_sub,
                cold_sample_rows=cold_sub,
                adjudication=adjudication,
                rev_deltas=rev_deltas,
                arm_body_spans=arm_body_spans,
            )

    overall = _summarize_task_slice(
        ok_rows,
        tasks_by_id=tasks_by_id,
        first_by_task=first_by_task,
        terminal_error_tids=terminal_errors,
        adjudication=adjudication,
        rev_deltas=rev_deltas,
        arm_body_spans=arm_body_spans,
        per_arena_summaries=by_arena if len(by_arena) > 1 else None,
    )

    per_task_outcomes = {}
    for r in ok_rows:
        t = tasks_by_id[r["task_id"]]
        s_arch = score_single_task(r.get("parsed"), t, rev_deltas=rev_deltas)
        last_obj = _parse_last_complete_json(r.get("raw_text"))
        s_last = score_single_task(last_obj, t, rev_deltas=rev_deltas) if last_obj else {"correct": False, "strict_correct": False}
        per_task_outcomes[r["task_id"]] = {
            "correct": s_arch["correct"],
            "strict_correct": s_arch["strict_correct"],
            "last_json_strict_correct": s_last["strict_correct"],
        }

    out = {"overall": overall, "by_arena": by_arena, "_per_task": per_task_outcomes}
    if uncached_rows:
        out["uncached_sample"] = {}
        for aid in ("arena_1m", "arena_3m"):
            sub = [r for r in uncached_rows if r.get("arena_id") == aid]
            if sub:
                out["uncached_sample"][aid] = _summarize_task_slice(
                    sub,
                    tasks_by_id=tasks_by_id,
                    first_by_task={r["task_id"]: r for r in sub},
                    terminal_error_tids=set(),
                    adjudication=adjudication,
                    rev_deltas=rev_deltas,
                )
    return out


def compute_paired_comparisons(
    pareto_results: dict,
    tasks_by_id: dict[str, dict],
    ref_arm: str = "savant-1.4-full",
) -> dict:
    """Compute exact full-precision McNemar + whole-cluster sign-flip p-values + Holm family adjustments."""
    if ref_arm not in pareto_results:
        return {}
    ref_map = pareto_results[ref_arm].get("_per_task") or {}
    out = {}
    for arm, data in pareto_results.items():
        if arm == ref_arm:
            continue
        other_map = data.get("_per_task") or {}
        shared = sorted(set(ref_map) & set(other_map))
        if not shared:
            continue

        def _pair_block(field: str, subset: list[str] | None = None):
            ids = subset if subset is not None else shared
            r_only = sum(1 for tid in ids if ref_map[tid][field] and not other_map[tid][field])
            o_only = sum(1 for tid in ids if other_map[tid][field] and not ref_map[tid][field])
            p_item = _exact_two_sided_sign_p(r_only, o_only)
            cl = _exact_cluster_sign_flip_p(
                {tid: ref_map[tid][field] for tid in ids},
                {tid: other_map[tid][field] for tid in ids},
                tasks_by_id,
            )
            return {
                "n_shared": len(ids),
                "ref_wins": r_only,
                "other_wins": o_only,
                "mcnemar_exact_p": p_item,
                "mcnemar_exact_p_formatted": _fmt_p(p_item),
                "cluster_sign_flip": cl,
            }

        excl_kib_ids = [tid for tid in shared if tid != "arena_1m_diffuse_08"]
        out[f"{ref_arm}_vs_{arm}"] = {
            "n_shared": len(shared),
            "raw": _pair_block("correct"),
            "strict_verified": _pair_block("strict_correct"),
            "strict_verified_last_json": _pair_block("last_json_strict_correct"),
            "strict_verified_excl_kib": _pair_block("strict_correct", subset=excl_kib_ids),
        }

    # M4: Holm step-down adjustment within explicit comparison families
    dense_keys = [k for k in (f"{ref_arm}_vs_gpt-6-luna-full-1m", f"{ref_arm}_vs_gpt-6.1-terra-full-1m") if k in out]
    if dense_keys:
        adj_item = _holm_adjust({k: out[k]["strict_verified"]["mcnemar_exact_p"] for k in dense_keys})
        adj_cl = _holm_adjust({k: out[k]["strict_verified"]["cluster_sign_flip"]["p"] for k in dense_keys})
        for k in dense_keys:
            out[k]["strict_verified"]["holm_dense_1m_family_p"] = adj_item[k]
            out[k]["strict_verified"]["holm_dense_1m_family_cluster_p"] = adj_cl[k]
    return out


def score_v21_bm25h1_diagnostic(
    bm25_runs: dict[str, list[dict]],
    pareto_results: dict,
    tasks_by_id: dict[str, dict],
    body_spans_by_arm: dict,
) -> dict:
    """B3: Score matched v2.1 BM25-first Hop-1 (20+20) binary diagnostic runs and compute paired diffs."""
    out = {"arms": {}, "paired_vs_v20_hybrid_2hop": {}, "paired_vs_savant_binary": {}}
    savant_map = (pareto_results.get("savant-1.4-full") or {}).get("_per_task") or {}

    for arm_id, rows in sorted(bm25_runs.items()):
        res = score_pareto_arm(
            rows,
            tasks_by_id,
            section_name="pareto_bm25h1",
            arm_body_spans=body_spans_by_arm.get(arm_id),
        )
        bm_map = res["_per_task"]
        out["arms"][arm_id] = {k: v for k, v in res.items() if k != "_per_task"}

        # Paired diff vs corresponding v2.0 2-hop Hybrid RAG arm on exact 32 binary tasks
        base_arm = arm_id.replace("-bm25h1", "-rag")
        if base_arm in pareto_results:
            v20_map = pareto_results[base_arm]["_per_task"]
            shared = sorted(set(bm_map) & set(v20_map))
            gained = [tid for tid in shared if bm_map[tid]["strict_correct"] and not v20_map[tid]["strict_correct"]]
            lost = [tid for tid in shared if v20_map[tid]["strict_correct"] and not bm_map[tid]["strict_correct"]]
            both_ok = [tid for tid in shared if bm_map[tid]["strict_correct"] and v20_map[tid]["strict_correct"]]
            both_fail = [tid for tid in shared if not bm_map[tid]["strict_correct"] and not v20_map[tid]["strict_correct"]]
            p = _exact_two_sided_sign_p(len(gained), len(lost))
            out["paired_vs_v20_hybrid_2hop"][f"{arm_id}_vs_{base_arm}"] = {
                "n_shared": len(shared),
                "v21_bm25h1_strict_n": sum(1 for tid in shared if bm_map[tid]["strict_correct"]),
                "v20_hybrid_strict_n": sum(1 for tid in shared if v20_map[tid]["strict_correct"]),
                "gained_n": len(gained),
                "lost_n": len(lost),
                "both_ok_n": len(both_ok),
                "both_fail_n": len(both_fail),
                "gained_tasks": gained,
                "lost_tasks": lost,
                "mcnemar_exact_p": p,
                "mcnemar_exact_p_formatted": _fmt_p(p),
            }

        # Paired binary comparison vs savant-1.4-full
        if savant_map:
            shared = sorted(set(bm_map) & set(savant_map))
            s_only = [tid for tid in shared if savant_map[tid]["strict_correct"] and not bm_map[tid]["strict_correct"]]
            b_only = [tid for tid in shared if bm_map[tid]["strict_correct"] and not savant_map[tid]["strict_correct"]]
            p = _exact_two_sided_sign_p(len(s_only), len(b_only))
            cl = _exact_cluster_sign_flip_p(
                {tid: savant_map[tid]["strict_correct"] for tid in shared},
                {tid: bm_map[tid]["strict_correct"] for tid in shared},
                tasks_by_id,
            )
            out["paired_vs_savant_binary"][f"savant-1.4-full_vs_{arm_id}"] = {
                "n_shared": len(shared),
                "savant_strict_n": sum(1 for tid in shared if savant_map[tid]["strict_correct"]),
                "bm25h1_strict_n": sum(1 for tid in shared if bm_map[tid]["strict_correct"]),
                "savant_only_tasks": s_only,
                "bm25h1_only_tasks": b_only,
                "mcnemar_exact_p": p,
                "mcnemar_exact_p_formatted": _fmt_p(p),
                "cluster_sign_flip": cl,
            }
    return out


def score_v21_b2_counterfactual(
    b2_runs: dict[str, list[dict]],
    b2_tasks_by_id: dict[str, dict],
) -> dict:
    """B2: Score shuffled-CHG + remapped-handler symbol-following counterfactual runs (n=40: 20 shuffled + 20 remapped)."""
    out = {"arms": {}, "paired_vs_savant": {}}
    by_sub_shuf = {t["subsystem"]: t for t in b2_tasks_by_id.values() if t.get("variant") == "b2_shuffled"}
    by_sub_remap = {t["subsystem"]: t for t in b2_tasks_by_id.values() if t.get("variant") == "b2_remapped"}
    # Map each remapped subsystem to the CHG ID sitting at its OLD `b2_shuffled` physical ordinal slot
    remap_by_ord = {t["chg_ordinal"]: t["patch_id"] for t in by_sub_remap.values()}
    stale_slot_chg_for_sub = {sub: remap_by_ord.get(t["chg_ordinal"]) for sub, t in by_sub_shuf.items()}

    per_arm_maps = {}
    for arm_id, rows in sorted(b2_runs.items()):
        res = score_pareto_arm(
            rows,
            b2_tasks_by_id,
            section_name="pareto_b2",
            arena_ids=("b2_shuffled", "b2_remapped"),
        )
        pmap = res["_per_task"]
        per_arm_maps[arm_id] = pmap

        # Cross-variant subsystem pair consistency (did the model flip verdict & follow `_fn_` on BOTH variants?)
        ok_by_tid = {r["task_id"]: r for r in rows if r.get("section") == "pareto_b2" and r.get("status") == "ok"}
        both_ok = shuf_only = remap_only = neither = stale_trapped = 0
        for sub in sorted(set(by_sub_shuf) & set(by_sub_remap)):
            ts = by_sub_shuf[sub]
            tr = by_sub_remap[sub]
            ok_s = bool((pmap.get(ts["task_id"]) or {}).get("strict_correct"))
            ok_r = bool((pmap.get(tr["task_id"]) or {}).get("strict_correct"))
            if ok_s and ok_r:
                both_ok += 1
            elif ok_s:
                shuf_only += 1
            elif ok_r:
                remap_only += 1
            else:
                neither += 1
            # Check if remapped reply cited the stale-slot decoy CHG
            rr = ok_by_tid.get(tr["task_id"])
            if rr and isinstance(rr.get("parsed"), dict):
                ev_pred = set(str(x).strip() for x in (rr["parsed"].get("evidence_ids") or []))
                if stale_slot_chg_for_sub.get(sub) in ev_pred:
                    stale_trapped += 1

        clean = {k: v for k, v in res.items() if k != "_per_task"}
        clean["counterfactual_pair_consistency"] = {
            "n_subsystems": len(set(by_sub_shuf) & set(by_sub_remap)),
            "both_variants_strict_correct_n": both_ok,
            "shuffled_only_correct_n": shuf_only,
            "remapped_only_correct_n": remap_only,
            "neither_correct_n": neither,
            "remapped_stale_slot_trapped_n": stale_trapped,
        }
        out["arms"][arm_id] = clean

    sav_map = per_arm_maps.get("savant-1.4-full-b2")
    if sav_map:
        for arm_id, omap in per_arm_maps.items():
            if arm_id == "savant-1.4-full-b2":
                continue
            shared = sorted(set(sav_map) & set(omap))
            if not shared:
                continue
            s_only = [tid for tid in shared if sav_map[tid]["strict_correct"] and not omap[tid]["strict_correct"]]
            o_only = [tid for tid in shared if omap[tid]["strict_correct"] and not sav_map[tid]["strict_correct"]]
            p = _exact_two_sided_sign_p(len(s_only), len(o_only))
            cl = _exact_cluster_sign_flip_p(
                {tid: sav_map[tid]["strict_correct"] for tid in shared},
                {tid: omap[tid]["strict_correct"] for tid in shared},
                b2_tasks_by_id,
            )
            out["paired_vs_savant"][f"savant-1.4-full-b2_vs_{arm_id}"] = {
                "n_shared": len(shared),
                "savant_strict_n": sum(1 for tid in shared if sav_map[tid]["strict_correct"]),
                "other_strict_n": sum(1 for tid in shared if omap[tid]["strict_correct"]),
                "savant_only_tasks": s_only,
                "other_only_tasks": o_only,
                "mcnemar_exact_p": p,
                "mcnemar_exact_p_formatted": _fmt_p(p),
                "cluster_sign_flip": cl,
            }
    return out


def score_v22_ssa_stress(
    ssa_runs: dict[str, list[dict]],
    ssa_tasks_by_id: dict[str, dict],
) -> dict:
    """Part D (v2.2): Score zero-ambiguity fan-out (K=4,12,24,48), overwrite tasks (doc_order vs max_rev),
    and controlled length sweep (247.5K, 794.9K, 2.851M) with BOTH:
      1. `winner_exact` (archived metric: final value + ID set on overwrites; exact delta/count/IDs on fan-out)
      2. `all_requested_fields_exact` (strict schema & integer types across EVERY requested objective field,
         including `total_updates_seen == 16` on overwrites, `max_rev == 16` on max_rev, and duplicate-free lists)
    plus uniform 3-rule JSON parser sensitivity (`strict_whole_json`, `archived_extractor`, `last_complete_json`).
    """
    out = {"arms": {}}

    # Pre-index all valid LED IDs per tier (across accounts) to distinguish wrong-account vs malformed/unknown IDs
    all_led_ids_by_tier: dict[str, set[str]] = collections.defaultdict(set)
    all_void_ids_by_tier: dict[str, set[str]] = collections.defaultdict(set)
    for t in ssa_tasks_by_id.values():
        if t.get("family") == "ssa_fanout":
            aid = t["arena_id"]
            all_led_ids_by_tier[aid].update(t.get("evidence_ids") or [])
            all_led_ids_by_tier[aid].update(t.get("voided_ids") or [])
            all_void_ids_by_tier[aid].update(t.get("voided_ids") or [])

    def _is_strict_int(v) -> bool:
        return isinstance(v, int) and not isinstance(v, bool)

    def _score_ssa_row(parsed: dict | None, t: dict) -> dict:
        p = parsed if isinstance(parsed, dict) else {}
        parsed_ok = isinstance(parsed, dict) and len(parsed) > 0
        fam = t["family"]
        ev_truth = set(t.get("evidence_ids") or [])
        raw_ev_field = p.get("evidence_ids")
        ev_is_list = isinstance(raw_ev_field, list)
        raw_ev_list = [str(x).strip() for x in (raw_ev_field if ev_is_list else []) if str(x).strip()]
        ev_pred = set(raw_ev_list)
        dup_ids_n = max(0, len(raw_ev_list) - len(ev_pred))

        if fam == "ssa_fanout":
            aid = t["arena_id"]
            void_set = set(t.get("voided_ids") or [])
            tier_voids = all_void_ids_by_tier.get(aid, void_set)
            tier_leds = all_led_ids_by_tier.get(aid, ev_truth | void_set)
            hits = len(ev_truth & ev_pred)
            void_fp = len(tier_voids & ev_pred)
            extras = ev_pred - ev_truth - tier_voids
            wrong_acct_n = sum(1 for rid in extras if rid in tier_leds)
            malformed_or_unknown_n = sum(1 for rid in extras if rid not in tier_leds)
            try:
                pd = int(round(float(p.get("net_delta"))))
                pc = int(round(float(p.get("event_count"))))
            except (TypeError, ValueError):
                pd = pc = None
            d_ok = (pd == t["truth_net_delta"])
            c_ok = (pc == t["truth_event_count"])
            winner_exact = bool(d_ok and c_ok and ev_pred == ev_truth)
            all_fields_exact = bool(
                parsed_ok
                and ev_is_list
                and dup_ids_n == 0
                and _is_strict_int(p.get("net_delta"))
                and _is_strict_int(p.get("event_count"))
                and p.get("net_delta") == t["truth_net_delta"]
                and p.get("event_count") == t["truth_event_count"]
                and ev_pred == ev_truth
            )
            deltas_map = t.get("deltas_by_id") or {}
            cond_arith = None
            cond_arith_on_valid_ids = None
            if parsed_ok and pd is not None and pc is not None:
                if all(rid in deltas_map for rid in ev_pred):
                    exp_sum = sum(int(deltas_map[rid]["delta"]) for rid in ev_pred)
                    cond_arith = bool((pc == len(ev_pred)) and (pd == exp_sum) and dup_ids_n == 0)
                    cond_arith_on_valid_ids = cond_arith
                else:
                    cond_arith = False
                    cond_arith_on_valid_ids = None
            return {
                "parsed_ok": parsed_ok,
                "exact": winner_exact,
                "all_fields_exact": all_fields_exact,
                "recall": hits / max(1, len(ev_truth)),
                "hits_n": hits,
                "truth_n": len(ev_truth),
                "void_fp_n": void_fp,
                "wrong_account_n": wrong_acct_n,
                "malformed_or_unknown_n": malformed_or_unknown_n,
                "duplicate_ids_n": dup_ids_n,
                "extra_other_n": len(extras),
                "cond_arith_ok": cond_arith,
                "cond_arith_on_valid_ids": cond_arith_on_valid_ids,
            }

        if fam.startswith("ssa_overwrite"):
            val_ok = str(p.get("final_value") or "").strip() == str(t["truth_value"])
            ev_ok = (ev_pred == ev_truth)
            winner_exact = bool(val_ok and ev_ok)
            n_upd_truth = int(t.get("n_updates", 16))
            cnt_val = p.get("total_updates_seen")
            cnt_ok = _is_strict_int(cnt_val) and (cnt_val == n_upd_truth)
            max_rev_ok = True
            if fam == "ssa_overwrite_max_rev":
                mr_val = p.get("max_rev")
                max_rev_ok = _is_strict_int(mr_val) and (mr_val == int(t.get("truth_max_rev", n_upd_truth)))
            all_fields_exact = bool(
                parsed_ok
                and ev_is_list
                and dup_ids_n == 0
                and winner_exact
                and cnt_ok
                and max_rev_ok
            )
            doc_last_trapped = bool(
                fam == "ssa_overwrite_max_rev"
                and (str(p.get("final_value") or "").strip() == str(t.get("doc_last_value")) or t.get("doc_last_id") in ev_pred)
            )
            return {
                "parsed_ok": parsed_ok,
                "exact": winner_exact,
                "all_fields_exact": all_fields_exact,
                "val_ok": val_ok,
                "ev_ok": ev_ok,
                "total_updates_seen_ok": cnt_ok,
                "total_updates_seen_pred": cnt_val,
                "max_rev_ok": max_rev_ok,
                "doc_last_trapped": doc_last_trapped,
            }

        # Controlled shuffled binary
        raw_v = str(p.get("verdict") or "").strip().lower().replace("-", "_").replace(" ", "_")
        if raw_v in ("contradiction", "yes", "true", "violation"):
            pv = "contradiction"
        elif raw_v in ("no_contradiction", "consistent", "no", "false", "none"):
            pv = "no_contradiction"
        else:
            pv = None
        v_ok = (pv == t["truth_verdict"])
        winner_exact = bool(v_ok and ev_pred == ev_truth)
        all_fields_exact = bool(parsed_ok and ev_is_list and dup_ids_n == 0 and winner_exact)
        return {
            "parsed_ok": parsed_ok,
            "exact": winner_exact,
            "all_fields_exact": all_fields_exact,
            "verdict_ok": v_ok,
            "pred_verdict": pv,
        }

    for arm_id, rows in sorted(ssa_runs.items()):
        ok_by_tid = {}
        err_tids = set()
        seen_by_tier: dict[str, set[str]] = collections.defaultdict(set)
        for r in rows:
            if r.get("section") != "ssa_stress" or r.get("task_id") not in ssa_tasks_by_id:
                continue
            tid = r["task_id"]
            seen_by_tier[ssa_tasks_by_id[tid]["arena_id"]].add(tid)
            if r.get("status") == "ok":
                ok_by_tid[tid] = r
                err_tids.discard(tid)
            elif tid not in ok_by_tid:
                err_tids.add(tid)

        by_tier = {}
        for tier_id in ("ssa_256k", "ssa_795k", "ssa_2880k"):
            tier_seen = seen_by_tier.get(tier_id) or set()
            if not tier_seen:
                continue
            scheduled_tids = sorted(tid for tid, t in ssa_tasks_by_id.items() if t["arena_id"] == tier_id)
            scheduled_n = len(scheduled_tids)
            sub = [ok_by_tid[tid] for tid in scheduled_tids if tid in ok_by_tid]
            # Include failed transport rows as empty parses in scheduled denominators (M6 fix)
            scored_all = []
            for tid in scheduled_tids:
                t = ssa_tasks_by_id[tid]
                r = ok_by_tid.get(tid)
                s = _score_ssa_row(r.get("parsed") if r else None, t)
                scored_all.append((r, t, s))

            # Uniform 3-rule JSON parser sensitivity across all scheduled tasks (M6 fix)
            parser_sens = {}
            for rule_name in ("strict_whole_json", "archived_extractor", "last_complete_json"):
                p_cnt = w_cnt = af_cnt = 0
                for r, t, s_arch in scored_all:
                    if r is None:
                        continue
                    if rule_name == "archived_extractor":
                        p_obj = r.get("parsed") if isinstance(r.get("parsed"), dict) else None
                        sc_r = s_arch
                    elif rule_name == "strict_whole_json":
                        p_obj = _parse_strict_whole_json(r.get("raw_text"))
                        sc_r = _score_ssa_row(p_obj, t)
                    else:
                        p_obj = _parse_last_complete_json(r.get("raw_text"))
                        sc_r = _score_ssa_row(p_obj, t)
                    if isinstance(p_obj, dict) and len(p_obj) > 0:
                        p_cnt += 1
                    if sc_r["exact"]:
                        w_cnt += 1
                    if sc_r["all_fields_exact"]:
                        af_cnt += 1
                parser_sens[rule_name] = {
                    "parsed_valid_n": p_cnt,
                    "winner_exact_n": w_cnt,
                    "all_requested_fields_exact_n": af_cnt,
                }

            # Fan-out grouped by K (denominators use scheduled tasks, never silently dropping errors)
            fanout_by_k = {}
            for k_val in (4, 12, 24, 48):
                ks = [(r, t, s) for r, t, s in scored_all if t["family"] == "ssa_fanout" and t["fanout_k"] == k_val]
                if not ks:
                    continue
                hits_tot = sum(s["hits_n"] for _, _, s in ks)
                truth_tot = sum(s["truth_n"] for _, _, s in ks)
                rts = [_row_reasoning_tokens(r) for r, _, _ in ks if r is not None]
                walls = [w for r, _, _ in ks if r is not None and (w := _retry_wall_s(r)) is not None]
                fanout_by_k[f"K={k_val}"] = {
                    "n": len(ks),
                    "parsed_n": sum(1 for _, _, s in ks if s["parsed_ok"]),
                    "exact_n": sum(1 for _, _, s in ks if s["exact"]),
                    "all_fields_exact_n": sum(1 for _, _, s in ks if s["all_fields_exact"]),
                    "hits_n": hits_tot,
                    "truth_n": truth_tot,
                    "record_recall": round(hits_tot / max(1, truth_tot), 4),
                    "void_fp_total": sum(s["void_fp_n"] for _, _, s in ks),
                    "wrong_account_ids_total": sum(s["wrong_account_n"] for _, _, s in ks),
                    "malformed_or_unknown_ids_total": sum(s["malformed_or_unknown_n"] for _, _, s in ks),
                    "duplicate_ids_total": sum(s["duplicate_ids_n"] for _, _, s in ks),
                    "cond_arith_ok_n": sum(1 for _, _, s in ks if s["cond_arith_ok"] is True),
                    "cond_arith_valid_id_denom_n": sum(1 for _, _, s in ks if s["cond_arith_on_valid_ids"] is not None),
                    "median_reasoning_tokens": round(statistics.median(rts), 1) if rts else 0,
                    "max_reasoning_tokens": max(rts) if rts else 0,
                    "median_wall_s": round(statistics.median(walls), 2) if walls else None,
                }

            ow_doc = [(r, t, s) for r, t, s in scored_all if t["family"] == "ssa_overwrite_doc_order"]
            ow_rev = [(r, t, s) for r, t, s in scored_all if t["family"] == "ssa_overwrite_max_rev"]
            bins = [(r, t, s) for r, t, s in scored_all if t["family"] in ("subtle_contradiction", "no_contradiction_control")]

            costs = [float(r["cost_usd"]) for r in sub if r.get("cost_usd") is not None]
            walls_all = [w for r in sub if (w := _retry_wall_s(r)) is not None]
            cached_gt99 = [r for r in sub if (_row_prompt_tokens(r) or 0) > 0 and (_row_cached_tokens(r) / max(1, _row_prompt_tokens(r) or 1)) >= 0.99]
            walls_c99 = [w for r in cached_gt99 if (w := _retry_wall_s(r)) is not None]

            win_n = sum(1 for _, _, s in scored_all if s["exact"])
            af_n = sum(1 for _, _, s in scored_all if s["all_fields_exact"])
            parsed_n = sum(1 for _, _, s in scored_all if s["parsed_ok"])

            by_tier[tier_id] = {
                "scheduled_n": scheduled_n,
                "n_ok": len(sub),
                "parsed_n": parsed_n,
                "n_errors": sum(1 for tid in err_tids if ssa_tasks_by_id[tid]["arena_id"] == tier_id),
                "overall_exact_n": win_n,
                "overall_exact_rate": round(win_n / max(1, scheduled_n), 4),
                "overall_winner_exact_n": win_n,
                "overall_winner_exact_rate": round(win_n / max(1, scheduled_n), 4),
                "overall_all_requested_fields_exact_n": af_n,
                "overall_all_requested_fields_exact_rate": round(af_n / max(1, scheduled_n), 4),
                "parser_sensitivity": parser_sens,
                "fanout_by_k": fanout_by_k,
                "overwrite_doc_order": {
                    "n": len(ow_doc),
                    "exact_n": sum(1 for _, _, s in ow_doc if s["exact"]),
                    "winner_exact_n": sum(1 for _, _, s in ow_doc if s["exact"]),
                    "all_requested_fields_exact_n": sum(1 for _, _, s in ow_doc if s["all_fields_exact"]),
                    "val_ok_n": sum(1 for _, _, s in ow_doc if s["val_ok"]),
                    "reported_update_counts": [s.get("total_updates_seen_pred") for _, _, s in ow_doc],
                },
                "overwrite_max_rev": {
                    "n": len(ow_rev),
                    "exact_n": sum(1 for _, _, s in ow_rev if s["exact"]),
                    "winner_exact_n": sum(1 for _, _, s in ow_rev if s["exact"]),
                    "all_requested_fields_exact_n": sum(1 for _, _, s in ow_rev if s["all_fields_exact"]),
                    "val_ok_n": sum(1 for _, _, s in ow_rev if s["val_ok"]),
                    "max_rev_ok_n": sum(1 for _, _, s in ow_rev if s["max_rev_ok"]),
                    "doc_last_trapped_n": sum(1 for _, _, s in ow_rev if s["doc_last_trapped"]),
                    "reported_update_counts": [s.get("total_updates_seen_pred") for _, _, s in ow_rev],
                },
                "binary_control": {
                    "n": len(bins),
                    "exact_n": sum(1 for _, _, s in bins if s["exact"]),
                    "all_requested_fields_exact_n": sum(1 for _, _, s in bins if s["all_fields_exact"]),
                },
                "first_attempt_ok_n": sum(1 for r in sub if r.get("first_attempt_ok", True)),
                "total_retries": sum(max(0, int(r.get("n_attempts") or 1) - 1) for r in sub),
                "cached_gt99_n": len(cached_gt99),
                "median_wall_all_s": round(statistics.median(walls_all), 2) if walls_all else None,
                "median_wall_cached_gt99_s": round(statistics.median(walls_c99), 2) if walls_c99 else None,
                "total_cost_usd": round(sum(costs), 6),
                "prompt_tokens_min": min((_row_prompt_tokens(r) or 0) for r in sub) if sub else None,
                "prompt_tokens_max": max((_row_prompt_tokens(r) or 0) for r in sub) if sub else None,
            }
        out["arms"][arm_id] = {"by_tier": by_tier}
    return out


def _score_b1_single_obj(parsed: dict | None, task: dict) -> dict:
    """Strict dual-metric scorer for Part D2 (v2.3) matched overwrite & randomized-slot max_rev tasks."""
    if not isinstance(parsed, dict):
        return {
            "parsed": False,
            "winner_exact": False,
            "all_requested_fields_exact": False,
            "val_ok": False,
            "id_ok": False,
            "cnt_ok": False,
            "chosen_rank": None,
            "reported_count": None,
        }
    val_ok = str(parsed.get("final_value") or "").strip() == str(task["truth_value"])
    wid = str(parsed.get("winning_id") or "").strip()
    id_ok = (wid == str(task["truth_winning_id"]))
    raw_cnt = parsed.get("total_updates_seen")
    cnt = raw_cnt if (isinstance(raw_cnt, int) and not isinstance(raw_cnt, bool)) else None
    cnt_ok = (cnt == int(task["truth_total_updates"]))
    if task["family"] == "b1_max_rev_random_slot":
        raw_mr = parsed.get("max_rev")
        mr = raw_mr if (isinstance(raw_mr, int) and not isinstance(raw_mr, bool)) else None
        mr_ok = (mr == int(task["truth_max_rev"]))
        win_ok = bool(val_ok and id_ok and mr_ok)
    else:
        win_ok = bool(val_ok and id_ok)
    all_ok = bool(win_ok and cnt_ok)
    chosen_rank = None
    for e in task.get("all_entries") or []:
        if e.get("cfg_id") == wid:
            chosen_rank = e.get("rank")
            break
    return {
        "parsed": True,
        "winner_exact": win_ok,
        "all_requested_fields_exact": all_ok,
        "val_ok": val_ok,
        "id_ok": id_ok,
        "cnt_ok": cnt_ok,
        "chosen_rank": chosen_rank,
        "reported_count": cnt,
    }


def score_v23_b1_overwrite(b1_runs: dict[str, list[dict]], b1_tmap: dict[str, dict]) -> dict:
    """Score Part D2 (v2.3) matched unnumbered vs. seq_tagged overwrite intervention & prespecified-slot max_rev."""
    out = {
        "wall_s_scope_note": (
            "median_wall_s summarizes successful archived submissions per tier and family and excludes wall time "
            "spent on separate failed outer retry rows sharing the same eval_key (4 Savant 240s timeouts, 3 Terra 402s)."
        ),
        "arms": {},
    }
    tier_order = ["b1_128k", "b1_256k", "b1_400k", "b1_550k", "b1_795k"]

    for arm_id, raw_rows in sorted(b1_runs.items()):
        ok_by_ekey: dict[str, dict] = {}
        err_rows = []
        for r in raw_rows:
            if r.get("status") == "ok" and r.get("task_id") in b1_tmap:
                ok_by_ekey[r["eval_key"]] = r
            else:
                err_rows.append(r)
        ok_rows = list(ok_by_ekey.values())

        by_tier = {}
        present_tiers = [t for t in tier_order if any(r.get("arena_id") == t for r in ok_rows)]
        for tier in present_tiers:
            t_rows = [r for r in ok_rows if r.get("arena_id") == tier]
            t_errs = [r for r in err_rows if r.get("arena_id") == tier]

            def _score_family(fam_name: str) -> dict:
                f_rows = [r for r in t_rows if r.get("family") == fam_name]
                n = len(f_rows)
                if n == 0:
                    return {}
                scored_arch = []
                ps_counts = {
                    "strict_whole_json": {"parsed_valid_n": 0, "winner_exact_n": 0, "all_requested_fields_exact_n": 0},
                    "archived_extractor": {"parsed_valid_n": 0, "winner_exact_n": 0, "all_requested_fields_exact_n": 0},
                    "last_complete_json": {"parsed_valid_n": 0, "winner_exact_n": 0, "all_requested_fields_exact_n": 0},
                }
                for r in f_rows:
                    t = b1_tmap[r["task_id"]]
                    raw = r.get("raw_text") or ""
                    p_whole = _parse_strict_whole_json(raw)
                    p_arch = r.get("parsed") if isinstance(r.get("parsed"), dict) else None
                    p_last = _parse_last_complete_json(raw)
                    for rname, pobj in (
                        ("strict_whole_json", p_whole),
                        ("archived_extractor", p_arch),
                        ("last_complete_json", p_last),
                    ):
                        sc = _score_b1_single_obj(pobj, t)
                        if sc["parsed"]:
                            ps_counts[rname]["parsed_valid_n"] += 1
                        if sc["winner_exact"]:
                            ps_counts[rname]["winner_exact_n"] += 1
                        if sc["all_requested_fields_exact"]:
                            ps_counts[rname]["all_requested_fields_exact_n"] += 1
                        if rname == "archived_extractor":
                            scored_arch.append((r, sc))
                rts = [_row_reasoning_tokens(r) for r in f_rows]
                walls = [float(r["wall_e2e_s"]) for r in f_rows if r.get("wall_e2e_s") is not None]
                return {
                    "n": n,
                    "parsed_n": ps_counts["archived_extractor"]["parsed_valid_n"],
                    "winner_exact_n": ps_counts["archived_extractor"]["winner_exact_n"],
                    "winner_exact_rate": round(ps_counts["archived_extractor"]["winner_exact_n"] / n, 4),
                    "all_requested_fields_exact_n": ps_counts["archived_extractor"]["all_requested_fields_exact_n"],
                    "all_requested_fields_exact_rate": round(ps_counts["archived_extractor"]["all_requested_fields_exact_n"] / n, 4),
                    "parser_sensitivity": ps_counts,
                    "median_reasoning_tokens": round(statistics.median(rts), 1) if rts else 0.0,
                    "max_reasoning_tokens": max(rts) if rts else 0,
                    "cap_16k_hits_n": sum(1 for x in rts if x >= 16000),
                    "median_wall_s": round(statistics.median(walls), 2) if walls else None,
                    "_scored_map": {(r["key"], r.get("repeat_idx", 1)): sc for r, sc in scored_arch},
                }

            un_d = _score_family("b1_doc_order_unnumbered")
            sq_d = _score_family("b1_doc_order_seq_tagged")
            mr_d = _score_family("b1_max_rev_random_slot")

            paired_ab = {}
            if un_d and sq_d:
                um, sm = un_d["_scored_map"], sq_d["_scored_map"]
                common = sorted(set(um) & set(sm))
                gw = sum(1 for k in common if not um[k]["winner_exact"] and sm[k]["winner_exact"])
                lw = sum(1 for k in common if um[k]["winner_exact"] and not sm[k]["winner_exact"])
                ga = sum(1 for k in common if not um[k]["all_requested_fields_exact"] and sm[k]["all_requested_fields_exact"])
                la = sum(1 for k in common if um[k]["all_requested_fields_exact"] and not sm[k]["all_requested_fields_exact"])
                paired_ab = {
                    "n_pairs": len(common),
                    "winner_gain": gw,
                    "winner_loss": lw,
                    "winner_exact_mcnemar_p": _exact_two_sided_sign_p(gw, lw),
                    "all_fields_gain": ga,
                    "all_fields_loss": la,
                    "all_fields_exact_mcnemar_p": _exact_two_sided_sign_p(ga, la),
                }

            # Within-tier cached TTFT-vs-reasoning OLS (>99% cached rows)
            c_rows = [
                r for r in t_rows
                if (_row_prompt_tokens(r) or 0) > 0
                and (_row_cached_tokens(r) or 0) > 0.99 * (_row_prompt_tokens(r) or 0)
                and r.get("ttft_s") is not None
            ]
            ols_fit = None
            if len(c_rows) >= 5:
                xs = [_row_reasoning_tokens(r) for r in c_rows]
                ys = [float(r["ttft_s"]) for r in c_rows]
                mx, my = statistics.mean(xs), statistics.mean(ys)
                sxx = sum((x - mx) ** 2 for x in xs)
                sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
                syy = sum((y - my) ** 2 for y in ys)
                if sxx > 0 and syy > 0:
                    sl = sxy / sxx
                    ols_fit = {
                        "n": len(c_rows),
                        "intercept_s": round(my - sl * mx, 4),
                        "slope_ms_per_reasoning_token": round(sl * 1000.0, 4),
                        "reciprocal_tok_s": round(1.0 / sl, 2) if sl > 0 else None,
                        "r2": round((sxy ** 2) / (sxx * syy), 5),
                    }

            for d_clean in (un_d, sq_d, mr_d):
                d_clean.pop("_scored_map", None)

            pts = [_row_prompt_tokens(r) for r in t_rows if _row_prompt_tokens(r)]
            by_tier[tier] = {
                "completed_n": len(t_rows),
                "prior_error_rows_n": len(t_errs),
                "prompt_tokens_min": min(pts) if pts else None,
                "prompt_tokens_max": max(pts) if pts else None,
                "total_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in t_rows), 6),
                "unnumbered": un_d,
                "seq_tagged": sq_d,
                "max_rev_random_slot": mr_d,
                "paired_seq_vs_unnumbered": paired_ab,
                "cached_ttft_vs_reasoning_ols": ols_fit,
            }

        # Pooled cross-tier paired summaries & key-level cluster breakdown
        pooled = {}
        for plabel, tset in (
            ("all_tiers", set(present_tiers)),
            ("ge_400k", {"b1_400k", "b1_550k", "b1_795k"} & set(present_tiers)),
            ("ge_550k", {"b1_550k", "b1_795k"} & set(present_tiers)),
        ):
            if not tset:
                continue
            um = {
                (r["arena_id"], r["key"], r.get("repeat_idx", 1)): _score_b1_single_obj(r.get("parsed"), b1_tmap[r["task_id"]])
                for r in ok_rows if r["family"] == "b1_doc_order_unnumbered" and r["arena_id"] in tset
            }
            sm = {
                (r["arena_id"], r["key"], r.get("repeat_idx", 1)): _score_b1_single_obj(r.get("parsed"), b1_tmap[r["task_id"]])
                for r in ok_rows if r["family"] == "b1_doc_order_seq_tagged" and r["arena_id"] in tset
            }
            common = sorted(set(um) & set(sm))
            if not common:
                continue
            gw = sum(1 for k in common if not um[k]["winner_exact"] and sm[k]["winner_exact"])
            lw = sum(1 for k in common if um[k]["winner_exact"] and not sm[k]["winner_exact"])
            ga = sum(1 for k in common if not um[k]["all_requested_fields_exact"] and sm[k]["all_requested_fields_exact"])
            la = sum(1 for k in common if um[k]["all_requested_fields_exact"] and not sm[k]["all_requested_fields_exact"])
            pooled[plabel] = {
                "n_pairs": len(common),
                "unnumbered_winner_n": sum(1 for k in common if um[k]["winner_exact"]),
                "seq_tagged_winner_n": sum(1 for k in common if sm[k]["winner_exact"]),
                "winner_gain": gw,
                "winner_loss": lw,
                "winner_exact_mcnemar_p": _exact_two_sided_sign_p(gw, lw),
                "unnumbered_all_fields_n": sum(1 for k in common if um[k]["all_requested_fields_exact"]),
                "seq_tagged_all_fields_n": sum(1 for k in common if sm[k]["all_requested_fields_exact"]),
                "all_fields_gain": ga,
                "all_fields_loss": la,
                "all_fields_exact_mcnemar_p": _exact_two_sided_sign_p(ga, la),
            }

        mr_all = [
            _score_b1_single_obj(r.get("parsed"), b1_tmap[r["task_id"]])
            for r in ok_rows if r["family"] == "b1_max_rev_random_slot"
        ]
        by_key = {}
        for kname in sorted({r["key"] for r in ok_rows if r["family"] == "b1_doc_order_unnumbered"}):
            uk = [_score_b1_single_obj(r.get("parsed"), b1_tmap[r["task_id"]]) for r in ok_rows if r["family"] == "b1_doc_order_unnumbered" and r["key"] == kname]
            sk = [_score_b1_single_obj(r.get("parsed"), b1_tmap[r["task_id"]]) for r in ok_rows if r["family"] == "b1_doc_order_seq_tagged" and r["key"] == kname]
            by_key[kname] = {
                "n_per_condition": len(uk),
                "unnumbered_winner_n": sum(1 for x in uk if x["winner_exact"]),
                "seq_tagged_winner_n": sum(1 for x in sk if x["winner_exact"]),
                "unnumbered_all_fields_n": sum(1 for x in uk if x["all_requested_fields_exact"]),
                "seq_tagged_all_fields_n": sum(1 for x in sk if x["all_requested_fields_exact"]),
            }

        out["arms"][arm_id] = {
            "archived_rows_n": len(raw_rows),
            "completed_n": len(ok_rows),
            "prior_error_rows_n": len(err_rows),
            "total_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in raw_rows), 6),
            "by_tier": by_tier,
            "pooled_paired_ab": pooled,
            "max_rev_pooled": {
                "n": len(mr_all),
                "winner_exact_n": sum(1 for x in mr_all if x["winner_exact"]),
                "all_requested_fields_exact_n": sum(1 for x in mr_all if x["all_requested_fields_exact"]),
            },
            "by_independent_key": by_key,
        }
    return out


def score_v23_ttft_isolated(iso_rows: list[dict]) -> dict:
    """Summarize isolated zero-contention socket-phase, SSE chunking, and visible output throughput probes."""
    by_tier: dict[str, list[dict]] = collections.defaultdict(list)
    for r in iso_rows:
        by_tier[r.get("tier") or "unknown"].append(r)

    tiers_out = {}
    for tier, rlist in sorted(by_tier.items()):
        ok = [r for r in rlist if r.get("status") == "ok"]
        errs = [r for r in rlist if r.get("status") != "ok"]
        cold = [r for r in ok if (r.get("cached_tokens") or 0) == 0]
        warm = [r for r in ok if (r.get("cached_tokens") or 0) > 0]
        long_out = [r for r in ok if (r.get("visible_output_tokens") or 0) >= 500 and r.get("visible_output_tps") is not None]
        tiers_out[tier] = {
            "n_total": len(rlist),
            "n_ok": len(ok),
            "n_errors": len(errs),
            "send_s_range": [round(min(r["send_s"] for r in ok), 4), round(max(r["send_s"] for r in ok), 4)] if ok else None,
            "cold_wait_headers_s": [r["wait_headers_s"] for r in cold],
            "warm_wait_headers_s": [r["wait_headers_s"] for r in warm],
            "warm_wait_headers_median_s": round(statistics.median(r["wait_headers_s"] for r in warm), 4) if warm else None,
            "reasoning_chunks_observed": [r["reasoning_chunks"] for r in ok],
            "long_visible_output_probes": [
                {
                    "probe_id": r["probe_id"],
                    "reasoning_tokens": r["reasoning_tokens"],
                    "visible_output_tokens": r["visible_output_tokens"],
                    "wait_headers_s": r["wait_headers_s"],
                    "ttft_s": r["ttft_s"],
                    "first_content_s": r["first_content_s"],
                    "content_stream_span_s": r["content_stream_span_s"],
                    "visible_output_tps": r["visible_output_tps"],
                    "reasoning_chunks": r["reasoning_chunks"],
                    "content_chunks": r["content_chunks"],
                }
                for r in long_out
            ],
            "error_rows": [{"probe_id": r["probe_id"], "http_status": r.get("http_status"), "wait_headers_s": r.get("wait_headers_s")} for r in errs],
        }
    return {
        "n_rows": len(iso_rows),
        "n_ok": sum(1 for r in iso_rows if r.get("status") == "ok"),
        "n_errors": sum(1 for r in iso_rows if r.get("status") != "ok"),
        "total_list_rate_cost_usd": round(sum(float(r.get("cost_usd") or 0.0) for r in iso_rows), 6),
        "by_tier": tiers_out,
    }


def score_savant_ablation(rows: list[dict], tasks_by_id: dict[str, dict]) -> dict:
    ok_rows = [r for r in rows if r.get("section") == "savant_ablation" and r.get("status") == "ok" and r["task_id"] in tasks_by_id]
    by_reg = collections.defaultdict(list)
    for r in ok_rows:
        by_reg[r["regime_id"]].append(r)

    out = {}
    for reg, rlist in sorted(by_reg.items()):
        def _slice(sub):
            if not sub:
                return {}
            scored = [(r, score_single_task(r.get("parsed"), tasks_by_id[r["task_id"]])) for r in sub]
            n = len(scored)
            parsed_n = sum(1 for r, _ in scored if r.get("parsed_ok"))
            exact_n = sum(1 for _, s in scored if s["correct"])
            strict_n = sum(1 for _, s in scored if s["strict_correct"])
            exact_tids = [r["task_id"] for r, s in scored if s["strict_correct"]]
            lats = [float(r["elapsed_s"]) for r in sub if r.get("elapsed_s") is not None]
            costs = [float(r["cost_usd"]) for r in sub if r.get("cost_usd") is not None]
            rtoks = [_row_reasoning_tokens(r) for r in sub]
            return {
                "n_tasks": n,
                "parsed_n": parsed_n,
                "parsed_rate": round(parsed_n / n, 4),
                "diffuse_exact_n": exact_n,
                "diffuse_exact_accuracy": round(exact_n / n, 4),
                "diffuse_strict_verified_n": strict_n,
                "diffuse_strict_verified_accuracy": round(strict_n / n, 4),
                "exact_task_ids": exact_tids,
                "median_reasoning_tokens": round(statistics.median(rtoks), 1) if rtoks else 0,
                "max_reasoning_tokens": max(rtoks) if rtoks else 0,
                "median_latency_s": round(statistics.median(lats), 2) if lats else None,
                "mean_cost_usd": round(sum(costs) / len(costs), 5) if costs else 0.0,
                "total_cost_usd": round(sum(costs), 4),
            }

        reg_out = {
            "reasoning_effort": rlist[0].get("reasoning_effort"),
            "max_tokens": rlist[0].get("max_tokens"),
            "overall": _slice(rlist),
            "by_arena": {},
        }
        for aid in ("arena_1m", "arena_3m"):
            sub = [r for r in rlist if r.get("arena_id") == aid]
            if sub:
                reg_out["by_arena"][aid] = _slice(sub)
        out[reg] = reg_out
    return out


def run_self_checks():
    """Mandatory failing controls for Study 2 v2.1 scorer (including B5, B6, M4, M11, and cache_boundary)."""
    t_diff = {"task_id": "d1", "arena_id": "arena_1m", "family": "diffuse_aggregation", "domain_id": "dom1", "truth_net_delta": 14, "truth_event_count": 2, "evidence_ids": ["REV-1", "REV-2"]}
    t_con = {"task_id": "c1", "arena_id": "arena_1m", "family": "subtle_contradiction", "template_id": "tpl1", "truth_verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-1"]}
    t_nc = {"task_id": "n1", "arena_id": "arena_1m", "family": "no_contradiction_control", "template_id": "tpl1", "truth_verdict": "no_contradiction", "evidence_ids": ["DOC-2", "CHG-2"]}
    t_nc3 = {"task_id": "n3", "arena_id": "arena_3m", "family": "no_contradiction_control", "template_id": "tpl2", "truth_verdict": "no_contradiction", "evidence_ids": ["DOC-3", "CHG-3"]}
    t_con3 = {"task_id": "c3", "arena_id": "arena_3m", "family": "subtle_contradiction", "template_id": "tpl2", "truth_verdict": "contradiction", "evidence_ids": ["DOC-4", "CHG-4"]}
    tmap = {"d1": t_diff, "c1": t_con, "n1": t_nc, "n3": t_nc3, "c3": t_con3}

    # Control 1: Perfect responses -> 100% raw & strict
    good = [
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "d1", "raw_text": '{"net_delta": 14, "event_count": 2, "evidence_ids": ["REV-1", "REV-2"]}', "parsed": {"net_delta": 14, "event_count": 2, "evidence_ids": ["REV-1", "REV-2"]}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "c1", "raw_text": '{"verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-1"]}', "parsed": {"verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-1"]}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "n1", "raw_text": '{"verdict": "no_contradiction", "evidence_ids": ["DOC-2", "CHG-2"]}', "parsed": {"verdict": "no_contradiction", "evidence_ids": ["DOC-2", "CHG-2"]}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
    ]
    sg = score_pareto_arm(good, tmap)["overall"]
    assert sg["overall_accuracy"] == 1.0 and sg["strict_verified_accuracy"] == 1.0 and sg["negative_control_strict_verified_tnr"] == 1.0, sg

    # Control 2: M11 invalid negative control MUST NOT count as TN (tnr != 1 - fpr)
    m11_rows = [
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "n1", "raw_text": "not json", "parsed": None, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
        {"section": "pareto", "status": "ok", "arena_id": "arena_3m", "task_id": "n3", "raw_text": '{"verdict": "no_contradiction", "evidence_ids": ["DOC-3", "CHG-3"]}', "parsed": {"verdict": "no_contradiction", "evidence_ids": ["DOC-3", "CHG-3"]}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
    ]
    sm11 = score_pareto_arm(m11_rows, tmap)["overall"]
    assert sm11["negative_control_tn"] == 1 and sm11["negative_control_fp_n"] == 0 and sm11["negative_control_invalid"] == 1, sm11
    assert sm11["negative_control_tnr"] == 0.5 and sm11["negative_control_fpr"] == 0.0, sm11

    # Control 3: B5 self-correction double-JSON sensitivity (strict_whole=0, archived=0, last_complete=1)
    b5_rows = [
        {
            "section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "n1",
            "raw_text": '{"verdict": "contradiction", "evidence_ids": ["DOC-2"]}\nWait, actually:\n{"verdict": "no_contradiction", "evidence_ids": ["DOC-2", "CHG-2"]}',
            "parsed": None, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02,
        },
    ]
    sb5 = score_pareto_arm(b5_rows, tmap)["overall"]["parser_sensitivity"]
    assert sb5["strict_whole_json"]["strict_verified_n"] == 0
    assert sb5["archived_extractor"]["strict_verified_n"] == 0
    assert sb5["last_complete_json"]["strict_verified_n"] == 1, sb5

    # Control 4: B6 pooled two-arena cold/warm separation using actual cached_tokens > 0
    b6_rows = [
        {"section": "pareto", "mode": "full_context", "status": "ok", "arena_id": "arena_1m", "task_id": "c1", "parsed": {"verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-1"]}, "elapsed_s": 20.0, "ttft_s": 15.0, "cost_usd": 0.10, "usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 0}}},
        {"section": "pareto", "mode": "full_context", "status": "ok", "arena_id": "arena_1m", "task_id": "n1", "parsed": {"verdict": "no_contradiction", "evidence_ids": ["DOC-2", "CHG-2"]}, "elapsed_s": 4.0, "ttft_s": 2.0, "cost_usd": 0.01, "usage": {"prompt_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 999}}},
        {"section": "pareto", "mode": "full_context", "status": "ok", "arena_id": "arena_3m", "task_id": "c3", "parsed": {"verdict": "contradiction", "evidence_ids": ["DOC-4", "CHG-4"]}, "elapsed_s": 60.0, "ttft_s": 50.0, "cost_usd": 0.30, "usage": {"prompt_tokens": 3000, "prompt_tokens_details": {"cached_tokens": 0}}},
        {"section": "pareto", "mode": "full_context", "status": "ok", "arena_id": "arena_3m", "task_id": "n3", "parsed": {"verdict": "no_contradiction", "evidence_ids": ["DOC-3", "CHG-3"]}, "elapsed_s": 10.0, "ttft_s": 6.0, "cost_usd": 0.03, "usage": {"prompt_tokens": 3000, "prompt_tokens_details": {"cached_tokens": 2999}}},
    ]
    sb6 = score_pareto_arm(b6_rows, tmap)
    # 1m amort = (0.10 + 9*0.01)/10 = 0.019; 3m amort = (0.30 + 9*0.03)/10 = 0.057; equal mean = 0.038; warm med lat over ONLY cached (4.0, 10.0) = 7.0
    assert abs(sb6["by_arena"]["arena_1m"]["amortized_10q_cost_usd"] - 0.019) < 1e-6, sb6["by_arena"]["arena_1m"]
    assert abs(sb6["by_arena"]["arena_3m"]["amortized_10q_cost_usd"] - 0.057) < 1e-6, sb6["by_arena"]["arena_3m"]
    assert abs(sb6["overall"]["amortized_10q_cost_equal_arena_usd"] - 0.038) < 1e-6, sb6["overall"]
    assert sb6["overall"]["warm_median_latency_s"] == 7.0 and sb6["overall"]["cached_n"] == 2, sb6["overall"]

    # Control 5: Full-precision tiny p-value (m3) & Clopper-Pearson upper bound
    p37 = _exact_two_sided_sign_p(37, 0)
    assert p37 > 0.0 and abs(p37 - (2.0 / (2 ** 37))) < 1e-18, p37
    assert abs(_exact_two_sided_sign_p(8, 0) - 0.0078125) < 1e-9
    ci = _clopper_pearson_ci95(0, 16)
    assert ci[0] == 0.0 and 0.20 <= ci[1] <= 0.21, ci

    # Control 6: B2 remapped counterfactual detects stale-slot trapping cleanly
    b2_t = {
        "s1": {"task_id": "s1", "arena_id": "b2_shuffled", "variant": "b2_shuffled", "family": "subtle_contradiction", "template_id": "tpl1", "subsystem": "SubA", "chg_ordinal": 5, "truth_verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-A"]},
        "r1": {"task_id": "r1", "arena_id": "b2_remapped", "variant": "b2_remapped", "family": "no_contradiction_control", "template_id": "tpl1", "subsystem": "SubA", "chg_ordinal": 11, "truth_verdict": "no_contradiction", "evidence_ids": ["DOC-1", "CHG-B"], "patch_id": "CHG-B"},
        "r2": {"task_id": "r2", "arena_id": "b2_remapped", "variant": "b2_remapped", "family": "subtle_contradiction", "template_id": "tpl1", "subsystem": "SubB", "chg_ordinal": 5, "truth_verdict": "contradiction", "evidence_ids": ["DOC-2", "CHG-STALE"], "patch_id": "CHG-STALE"},
    }
    b2_rows = [
        {"section": "pareto_b2", "status": "ok", "arena_id": "b2_shuffled", "task_id": "s1", "raw_text": '{"verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-A"]}', "parsed": {"verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-A"]}, "elapsed_s": 2.0, "cost_usd": 0.01},
        {"section": "pareto_b2", "status": "ok", "arena_id": "b2_remapped", "task_id": "r1", "raw_text": '{"verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-STALE"]}', "parsed": {"verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-STALE"]}, "elapsed_s": 2.0, "cost_usd": 0.01},
    ]
    sb2 = score_v21_b2_counterfactual({"test-b2": b2_rows}, b2_t)["arms"]["test-b2"]["counterfactual_pair_consistency"]
    assert sb2["both_variants_strict_correct_n"] == 0 and sb2["remapped_stale_slot_trapped_n"] == 1, sb2

    # Control 7: Part D B2/M6 all_requested_fields_exact distinguishes winner-only from total_updates_seen mismatch
    ssa_t = {
        "o1": {"task_id": "o1", "arena_id": "ssa_256k", "family": "ssa_overwrite_max_rev", "n_updates": 16, "truth_value": "val_a", "truth_max_rev": 16, "evidence_ids": ["CFG-1"], "doc_last_id": "CFG-9", "doc_last_value": "val_z"},
    }
    ssa_r = [
        {"section": "ssa_stress", "status": "ok", "arena_id": "ssa_256k", "task_id": "o1", "raw_text": '{"final_value": "val_a", "max_rev": 16, "total_updates_seen": 14, "evidence_ids": ["CFG-1"]}', "parsed": {"final_value": "val_a", "max_rev": 16, "total_updates_seen": 14, "evidence_ids": ["CFG-1"]}, "elapsed_s": 2.0, "cost_usd": 0.01},
    ]
    ss_res = score_v22_ssa_stress({"test-ssa": ssa_r}, ssa_t)["arms"]["test-ssa"]["by_tier"]["ssa_256k"]
    assert ss_res["overall_winner_exact_n"] == 1 and ss_res["overall_all_requested_fields_exact_n"] == 0, ss_res
    assert ss_res["parser_sensitivity"]["strict_whole_json"]["parsed_valid_n"] == 1, ss_res

    # Control 8: Part D2 (v2.3) matched B1 scorer rejects float & bool counts, deduplicates retries, and asserts exact McNemar p
    b1_t = {
        "u1": {"task_id": "u1", "tier_id": "b1_795k", "family": "b1_doc_order_unnumbered", "key": "K1", "n_updates": 12, "truth_value": "v12", "truth_winning_id": "CFG-12", "truth_total_updates": 12, "truth_max_rev": None, "all_entries": [{"rank": 12, "cfg_id": "CFG-12"}]},
        "s1": {"task_id": "s1", "tier_id": "b1_795k", "family": "b1_doc_order_seq_tagged", "key": "K1", "n_updates": 12, "truth_value": "v12", "truth_winning_id": "CFG-12", "truth_total_updates": 12, "truth_max_rev": None, "all_entries": [{"rank": 12, "cfg_id": "CFG-12"}]},
        "u2": {"task_id": "u2", "tier_id": "b1_795k", "family": "b1_doc_order_unnumbered", "key": "K2", "n_updates": 1, "truth_value": "v1", "truth_winning_id": "CFG-1", "truth_total_updates": 1, "truth_max_rev": None, "all_entries": [{"rank": 1, "cfg_id": "CFG-1"}]},
        "s2": {"task_id": "s2", "tier_id": "b1_795k", "family": "b1_doc_order_seq_tagged", "key": "K2", "n_updates": 1, "truth_value": "v1", "truth_winning_id": "CFG-1", "truth_total_updates": 1, "truth_max_rev": None, "all_entries": [{"rank": 1, "cfg_id": "CFG-1"}]},
    }
    b1_r = [
        {"eval_key": "k:u1:r1", "status": "timeout_or_error", "arena_id": "b1_795k", "task_id": "u1", "family": "b1_doc_order_unnumbered", "key": "K1", "repeat_idx": 1},
        {"eval_key": "k:u1:r1", "status": "ok", "arena_id": "b1_795k", "task_id": "u1", "family": "b1_doc_order_unnumbered", "key": "K1", "repeat_idx": 1, "raw_text": '{"final_value": "v06", "winning_id": "CFG-06", "total_updates_seen": 12}', "parsed": {"final_value": "v06", "winning_id": "CFG-06", "total_updates_seen": 12}, "cost_usd": 0.01},
        {"eval_key": "k:s1:r1", "status": "ok", "arena_id": "b1_795k", "task_id": "s1", "family": "b1_doc_order_seq_tagged", "key": "K1", "repeat_idx": 1, "raw_text": '{"final_value": "v12", "winning_id": "CFG-12", "total_updates_seen": 12.0}', "parsed": {"final_value": "v12", "winning_id": "CFG-12", "total_updates_seen": 12.0}, "cost_usd": 0.01},
        {"eval_key": "k:u2:r1", "status": "ok", "arena_id": "b1_795k", "task_id": "u2", "family": "b1_doc_order_unnumbered", "key": "K2", "repeat_idx": 1, "raw_text": '{"final_value": "v0", "winning_id": "CFG-0", "total_updates_seen": 1}', "parsed": {"final_value": "v0", "winning_id": "CFG-0", "total_updates_seen": 1}, "cost_usd": 0.01},
        {"eval_key": "k:s2:r1", "status": "ok", "arena_id": "b1_795k", "task_id": "s2", "family": "b1_doc_order_seq_tagged", "key": "K2", "repeat_idx": 1, "raw_text": '{"final_value": "v1", "winning_id": "CFG-1", "total_updates_seen": true}', "parsed": {"final_value": "v1", "winning_id": "CFG-1", "total_updates_seen": True}, "cost_usd": 0.01},
    ]
    sb1 = score_v23_b1_overwrite({"test-b1": b1_r}, b1_t)["arms"]["test-b1"]
    assert sb1["completed_n"] == 4 and sb1["prior_error_rows_n"] == 1, sb1
    t795 = sb1["by_tier"]["b1_795k"]
    assert t795["seq_tagged"]["winner_exact_n"] == 2 and t795["seq_tagged"]["all_requested_fields_exact_n"] == 0, t795
    assert t795["paired_seq_vs_unnumbered"]["winner_gain"] == 2 and t795["paired_seq_vs_unnumbered"]["winner_loss"] == 0, t795
    assert abs(t795["paired_seq_vs_unnumbered"]["winner_exact_mcnemar_p"] - 0.5) < 1e-12, t795["paired_seq_vs_unnumbered"]


def main():
    run_self_checks()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--charts-dir", default=None)
    ap.add_argument("--adjudication", default=None)
    ap.add_argument("--audit-controls", default=None)
    args = ap.parse_args()

    study_dir = os.path.dirname(os.path.abspath(args.tasks))
    adj_path = args.adjudication or os.path.join(study_dir, "diffuse_adjudication.json")
    ctrl_path = args.audit_controls or os.path.join(study_dir, "offline_audit_controls.json")
    b2_tasks_path = os.path.join(study_dir, "tasks_b2.jsonl")
    ssa_tasks_path = os.path.join(study_dir, "tasks_ssa_stress.jsonl")
    b1_tasks_path = os.path.join(study_dir, "tasks_b1_overwrite.jsonl")
    adjudication = json.load(open(adj_path, "r", encoding="utf-8")) if os.path.exists(adj_path) else None
    audit_controls = json.load(open(ctrl_path, "r", encoding="utf-8")) if os.path.exists(ctrl_path) else None
    rev_deltas = (audit_controls or {}).get("rev_deltas")
    body_spans_by_arm = (audit_controls or {}).get("rag_body_spans") or {}

    tasks = [json.loads(l) for l in open(args.tasks, "r", encoding="utf-8") if l.strip()]
    tmap = {t["task_id"]: t for t in tasks}
    b2_tmap = {
        t["task_id"]: t
        for t in ([json.loads(l) for l in open(b2_tasks_path, "r", encoding="utf-8") if l.strip()] if os.path.exists(b2_tasks_path) else [])
    }
    ssa_tmap = {
        t["task_id"]: t
        for t in ([json.loads(l) for l in open(ssa_tasks_path, "r", encoding="utf-8") if l.strip()] if os.path.exists(ssa_tasks_path) else [])
    }
    b1_tmap = {
        t["task_id"]: t
        for t in ([json.loads(l) for l in open(b1_tasks_path, "r", encoding="utf-8") if l.strip()] if os.path.exists(b1_tasks_path) else [])
    }

    scaling_rows = []
    ablation_rows = []
    cache_boundary_rows = []
    ttft_isolated_rows = []
    bm25h1_runs = {}
    b2_runs = {}
    ssa_runs = {}
    b1_runs = {}
    pareto_results = {}

    total_jsonl_rows = 0
    total_row_based_logical_calls = 0
    total_outer_retry_error_rows = 0
    rows_without_fee_field = 0
    v20_jsonl_rows = 0
    v20_logical_calls = 0
    primary_quality_answers = 0

    cost_by_section = {
        "v20_frozen_usd": 0.0,
        "v21_bm25h1_usd": 0.0,
        "v21_b2_usd": 0.0,
        "v21_cache_boundary_usd": 0.0,
        "v22_ssa_stress_usd": 0.0,
        "v23_b1_overwrite_usd": 0.0,
        "v23_ttft_isolated_usd": 0.0,
    }

    for fname in sorted(os.listdir(args.runs_dir)):
        if not fname.endswith(".jsonl"):
            continue
        rows = [json.loads(l) for l in open(os.path.join(args.runs_dir, fname), "r", encoding="utf-8") if l.strip()]
        file_cost = sum(float(r.get("cost_usd") or 0.0) for r in rows)
        rows_without_fee_field += sum(1 for r in rows if r.get("cost_usd") is None)
        total_jsonl_rows += len(rows)
        is_2hop_file = ("agentic" in fname)
        calls_in_file = sum(2 if (is_2hop_file and r.get("status") == "ok") else 1 for r in rows)
        total_row_based_logical_calls += calls_in_file
        if fname.endswith("-b1-overwrite.jsonl"):
            ok_ekeys = {r.get("eval_key") for r in rows if r.get("status") == "ok" and r.get("eval_key")}
            total_outer_retry_error_rows += sum(
                1 for r in rows if r.get("status") != "ok" and r.get("eval_key") in ok_ekeys
            )

        if fname == "savant-1.4-scaling.jsonl":
            v20_jsonl_rows += len(rows)
            v20_logical_calls += calls_in_file
            cost_by_section["v20_frozen_usd"] += file_cost
            scaling_rows.extend(rows)
        elif fname == "savant-1.4-ablation.jsonl":
            v20_jsonl_rows += len(rows)
            v20_logical_calls += calls_in_file
            cost_by_section["v20_frozen_usd"] += file_cost
            ablation_rows.extend(rows)
        elif fname == "savant-1.4-cache-boundary.jsonl":
            cost_by_section["v21_cache_boundary_usd"] += file_cost
            cache_boundary_rows.extend(rows)
        elif fname == "savant-1.4-ttft-isolated.jsonl":
            cost_by_section["v23_ttft_isolated_usd"] += file_cost
            ttft_isolated_rows.extend(rows)
        elif fname.endswith("-b1-overwrite.jsonl"):
            cost_by_section["v23_b1_overwrite_usd"] += file_cost
            b1_runs[fname[:-6]] = rows
        elif fname.endswith("-ssa-stress.jsonl"):
            cost_by_section["v22_ssa_stress_usd"] += file_cost
            ssa_runs[fname[:-6]] = rows
        elif fname.endswith("-b2.jsonl"):
            cost_by_section["v21_b2_usd"] += file_cost
            b2_runs[fname[:-6]] = rows
        elif fname.endswith("-bm25h1.jsonl"):
            cost_by_section["v21_bm25h1_usd"] += file_cost
            bm25h1_runs[fname[:-6]] = rows
        else:
            v20_jsonl_rows += len(rows)
            v20_logical_calls += calls_in_file
            cost_by_section["v20_frozen_usd"] += file_cost
            arm_id = fname[:-6]
            pareto_results[arm_id] = score_pareto_arm(
                rows,
                tmap,
                section_name="pareto",
                adjudication=adjudication,
                rev_deltas=rev_deltas,
                arm_body_spans=body_spans_by_arm.get(arm_id),
            )
            primary_quality_answers += pareto_results[arm_id]["overall"].get("n_tasks", 0)

    paired = compute_paired_comparisons(pareto_results, tmap, ref_arm="savant-1.4-full")
    clean_pareto = {arm: {k: v for k, v in d.items() if k != "_per_task"} for arm, d in pareto_results.items()}

    cost_rec = {k: round(v, 6) for k, v in cost_by_section.items()}
    cost_rec["v21_additions_usd"] = round(
        cost_by_section["v21_bm25h1_usd"] + cost_by_section["v21_b2_usd"] + cost_by_section["v21_cache_boundary_usd"], 6
    )
    cost_rec["v23_additions_usd"] = round(
        cost_by_section["v23_b1_overwrite_usd"] + cost_by_section["v23_ttft_isolated_usd"], 6
    )
    cost_rec["total_archived_usd"] = round(sum(cost_by_section.values()), 6)
    cost_rec["rows_without_fee_field"] = rows_without_fee_field
    cost_rec["pricing_basis_note"] = (
        "Subquadratic API fees are rate-derived list-rate equivalents ($0.10/M input, $0.01/M cached, $0.50/M output; "
        "matching run_study2.py and vendor list rates) because Subquadratic offered promotional free preview access "
        "during testing; OpenAI and Anthropic rows reflect marginal API rates. Ten failed/retry-logged rows omit a "
        "usage/fee field (contributing $0 to this archive sum; upstream billing unknown)."
    )

    out = {
        "schema_version": "2.3",
        "archive_inventory": {
            "total_jsonl_rows": total_jsonl_rows,
            "total_row_based_logical_calls": total_row_based_logical_calls,
            "total_deduplicated_logical_calls_before_retries": total_row_based_logical_calls - total_outer_retry_error_rows,
            "outer_retry_error_rows_sharing_eval_key": total_outer_retry_error_rows,
            "rows_without_fee_field": rows_without_fee_field,
            "v20_frozen_jsonl_rows": v20_jsonl_rows,
            "v20_frozen_logical_model_calls_before_retries": v20_logical_calls,
            "v20_primary_quality_answers": primary_quality_answers,
            "v21_bm25h1_rows": sum(len(v) for v in bm25h1_runs.values()),
            "v21_b2_rows": sum(len(v) for v in b2_runs.values()),
            "v21_cache_boundary_rows": len(cache_boundary_rows),
            "v22_ssa_stress_rows": sum(len(v) for v in ssa_runs.values()),
            "v23_b1_overwrite_rows": sum(len(v) for v in b1_runs.values()),
            "v23_ttft_isolated_rows": len(ttft_isolated_rows),
        },
        "cost_reconciliation": cost_rec,
        "scaling": score_scaling(scaling_rows),
        "pareto": clean_pareto,
        "paired_comparisons": paired,
    }
    if ablation_rows:
        out["savant_ablation"] = score_savant_ablation(ablation_rows, tmap)
    if cache_boundary_rows:
        out["cache_boundary"] = score_cache_boundary(cache_boundary_rows)
    if bm25h1_runs:
        out["v21_bm25h1_diagnostic"] = score_v21_bm25h1_diagnostic(bm25h1_runs, pareto_results, tmap, body_spans_by_arm)
    if b2_runs and b2_tmap:
        out["v21_b2_symbol_following"] = score_v21_b2_counterfactual(b2_runs, b2_tmap)
    if ssa_runs and ssa_tmap:
        out["v22_ssa_stress"] = score_v22_ssa_stress(ssa_runs, ssa_tmap)
    if b1_runs and b1_tmap:
        out["v23_b1_overwrite"] = score_v23_b1_overwrite(b1_runs, b1_tmap)
    if ttft_isolated_rows:
        out["v23_ttft_isolated"] = score_v23_ttft_isolated(ttft_isolated_rows)
    if adjudication:
        out["diffuse_adjudication_summary"] = adjudication.get("summary")
    if audit_controls:
        out["offline_audit_controls_summary"] = {
            "b2_positional_control": audit_controls.get("b2_positional_control"),
            "m1_unit_filter_control": {k: v for k, v in (audit_controls.get("m1_unit_filter_control") or {}).items() if k != "by_task"},
            "m10_indexing_timings": audit_controls.get("m10_indexing_timings"),
        }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("Study 2 v2.3 scorer self-checks passed (Controls 1-8).")
    inv = out["archive_inventory"]
    cr = out["cost_reconciliation"]
    print(
        f"Archive inventory: total_rows={inv['total_jsonl_rows']} (v2.0={inv['v20_frozen_jsonl_rows']}, "
        f"v2.1_bm25h1={inv['v21_bm25h1_rows']}, v2.1_b2={inv['v21_b2_rows']}, "
        f"v2.1_cache_boundary={inv['v21_cache_boundary_rows']}, v2.2_ssa_stress={inv['v22_ssa_stress_rows']}, "
        f"v2.3_b1_overwrite={inv['v23_b1_overwrite_rows']}, v2.3_ttft_isolated={inv['v23_ttft_isolated_rows']}) | "
        f"list_rate_api_cost=${cr['total_archived_usd']:.6f} "
        f"(v2.0=${cr['v20_frozen_usd']:.6f}, v2.1=${cr['v21_additions_usd']:.6f}, v2.2=${cr['v22_ssa_stress_usd']:.6f}, v2.3=${cr['v23_additions_usd']:.6f})"
    )

    sc_tiers = out["scaling"].get("tiers") or {}
    if sc_tiers:
        print(f"\n=== Part A: Scaling Curve (cold linear fit: {out['scaling'].get('linear_fit_cold_ttft')} | all-uncached: {out['scaling'].get('linear_fit_all_uncached_ttft')}) ===")
        for t, d in sc_tiers.items():
            c, w = d.get("cold") or {}, d.get("warm") or {}
            print(
                f"  {t:5s} (n={c.get('n')}/{w.get('n')}) | tok={c.get('mean_prompt_tokens') or w.get('mean_prompt_tokens'):,} | "
                f"cold TTFT={c.get('ttft_p50_s')}s (${c.get('mean_cost_usd')}) | "
                f"warm TTFT={w.get('ttft_p50_s')}s (${w.get('mean_cost_usd')}) | "
                f"vis_tps={w.get('visible_stream_tok_s_p50') or c.get('visible_stream_tok_s_p50')} | errs={d.get('n_errors')}"
            )

    if clean_pareto:
        print("\n=== Part B: Frozen v2.0 Pareto Arms (Agreement with Generator Key & Parser Sensitivity) ===")
        for arm, res in clean_pareto.items():
            ov = res.get("overall") or {}
            ps = ov.get("parser_sensitivity") or {}
            print(
                f"  {arm:32s} [ALL {ov.get('n_tasks',0):2d}] | strict={ov.get('strict_verified_n',0):2d}/{ov.get('n_tasks',0):2d} "
                f"(whole={ps.get('strict_whole_json',{}).get('strict_verified_n')}, last={ps.get('last_complete_json',{}).get('strict_verified_n')}) | "
                f"bin={ov.get('binary_strict_n')}/{ov.get('binary_n')} | diff={ov.get('diffuse_strict_verified_n')}/{ov.get('diffuse_n')} | "
                f"TN/FP/Inv={ov.get('negative_control_tn')}/{ov.get('negative_control_fp_n')}/{ov.get('negative_control_invalid')} | "
                f"1st_ok={ov.get('first_attempt_ok_n')}/{ov.get('n_tasks')}"
            )
            for aid, sl in res.get("by_arena", {}).items():
                print(
                    f"    -> {aid:8s} | strict={sl['strict_verified_n']:2d}/{sl['n_tasks']:2d} | "
                    f"warm_lat={sl['warm_median_latency_s']}s (wall_cached={sl['retry_wall_cached_median_s']}s) | "
                    f"warm_$/q=${sl['warm_cost_per_query_usd']:.4f} | amort10=${sl['amortized_10q_cost_usd']:.4f}"
                )

    if out.get("v21_bm25h1_diagnostic"):
        print("\n=== v2.1 Matched BM25-First Hop-1 (20+20) Binary Diagnostic ===")
        for arm, res in out["v21_bm25h1_diagnostic"]["arms"].items():
            ov = res["overall"]
            rd = ov.get("rag_diagnostics") or {}
            ps = ov.get("parser_sensitivity") or {}
            print(
                f"  {arm:34s} [32 bin] | strict={ov['strict_verified_n']}/{ov['n_tasks']} "
                f"(whole={ps['strict_whole_json']['strict_verified_n']}, last={ps['last_complete_json']['strict_verified_n']}) | "
                f"body_both={rd.get('binary_full_body_both_n')}/32 | wall_med={ov['retry_wall_median_s']}s | cost=${ov['mean_cost_per_query_usd']:.4f}"
            )
            for aid, sl in res.get("by_arena", {}).items():
                print(f"    -> {aid:8s} | strict={sl['strict_verified_n']:2d}/{sl['n_tasks']:2d} | wall_med={sl['retry_wall_median_s']}s")

    if out.get("v21_b2_symbol_following"):
        print("\n=== v2.1 B2 Shuffled-CHG + Remapped-Handler Symbol-Following Counterfactual (n=40) ===")
        for arm, res in out["v21_b2_symbol_following"]["arms"].items():
            ov = res["overall"]
            pc = res["counterfactual_pair_consistency"]
            ps = ov["parser_sensitivity"]
            print(
                f"  {arm:36s} [40] | strict={ov['strict_verified_n']}/{ov['n_tasks']} "
                f"(whole={ps['strict_whole_json']['strict_verified_n']}, last={ps['last_complete_json']['strict_verified_n']}) | "
                f"both_variants={pc['both_variants_strict_correct_n']}/{pc['n_subsystems']} | "
                f"stale_slot_trapped={pc['remapped_stale_slot_trapped_n']} | wall_med={ov['retry_wall_cached_median_s'] or ov['retry_wall_median_s']}s | tot=${ov['total_cost_usd']:.4f}"
            )
            for vid, sl in res.get("by_arena", {}).items():
                print(f"    -> {vid:12s} | strict={sl['strict_verified_n']:2d}/{sl['n_tasks']:2d} | TN/FP/Inv={sl['negative_control_tn']}/{sl['negative_control_fp_n']}/{sl['negative_control_invalid']} | wall_cached={sl['retry_wall_cached_median_s']}s")

    if out.get("cache_boundary"):
        print("\n=== v2.1 Dated 64K 3-Layout Cache-Boundary Probe ===")
        for lay, info in out["cache_boundary"]["layouts"].items():
            print(
                f"  {lay:14s}: ok={info['n_ok']}/{info['n_total']} | "
                f"post_first_ok_cached={info['post_prime_cached_hits_n']}/{info['post_first_ok_opportunities_n']} "
                f"(frac={info['post_prime_cache_fraction_min']}..{info['post_prime_cache_fraction_max']})"
            )

    if out.get("v22_ssa_stress"):
        print("\n=== Part D (v2.2): SSA Stress Test (Fan-Out Scaling, Chronological Overwrite, Controlled Length Sweep) ===")
        for arm, res in out["v22_ssa_stress"]["arms"].items():
            for tid, d in res["by_tier"].items():
                fk = d["fanout_by_k"]
                fk_str = " | ".join(
                    f"{k}:{v['exact_n']}/{v['n']} ({v['hits_n']}/{v['truth_n']} rec, fp={v['void_fp_total']})"
                    for k, v in fk.items()
                )
                print(
                    f"  {arm:28s} [{tid:9s}] | win={d['overall_winner_exact_n']:2d}/{d['scheduled_n']:2d} all_f={d['overall_all_requested_fields_exact_n']:2d}/{d['scheduled_n']:2d} | "
                    f"{fk_str} | ow_doc={d['overwrite_doc_order']['winner_exact_n']}/{d['overwrite_doc_order']['n']}(af={d['overwrite_doc_order']['all_requested_fields_exact_n']}) "
                    f"ow_rev={d['overwrite_max_rev']['winner_exact_n']}/{d['overwrite_max_rev']['n']}(af={d['overwrite_max_rev']['all_requested_fields_exact_n']}) | "
                    f"bin={d['binary_control']['exact_n']}/{d['binary_control']['n']} | "
                    f"wall_c99={d['median_wall_cached_gt99_s']}s | cost=${d['total_cost_usd']:.6f}"
                )

    if args.charts_dir:
        try:
            from subq_bench.charts import svg_grouped_bars, svg_line_chart, svg_pareto_scatter
        except ImportError:
            return
        os.makedirs(args.charts_dir, exist_ok=True)

        tiers_present = [t for t in SCALING_TIERS if t in sc_tiers]
        if tiers_present:
            x_vals_m, x_lbls = [], []
            cold_obs, warm_obs = [], []
            cold_vtps_obs, warm_vtps_obs = [], []
            for t in tiers_present:
                c = sc_tiers[t].get("cold") or {}
                w = sc_tiers[t].get("warm") or {}
                pt = c.get("mean_prompt_tokens") or w.get("mean_prompt_tokens") or 0
                xm = pt / 1e6
                x_vals_m.append(xm)
                x_lbls.append(f"{xm:.2f}M" if pt >= 1_000_000 else f"{round(pt/1000)}K")
                for ov in c.get("ttft_obs_s") or []:
                    cold_obs.append((xm, ov))
                for ov in w.get("ttft_obs_s") or []:
                    warm_obs.append((xm, ov))
                for ov in c.get("visible_stream_tok_s_obs") or []:
                    cold_vtps_obs.append((xm, ov))
                for ov in w.get("visible_stream_tok_s_obs") or []:
                    warm_vtps_obs.append((xm, ov))

            fit = out["scaling"].get("linear_fit_cold_ttft") or {}
            fit_note = f" | Descriptive cold OLS fit: {fit.get('intercept_s')}s + {fit.get('slope_s_per_m')}s/M (R^2={fit.get('r2')})" if fit else ""
            with open(os.path.join(args.charts_dir, "01_savant_ttft_scaling.svg"), "w", encoding="utf-8") as f:
                f.write(svg_line_chart(
                    title="Savant 1.4 Endpoint Measurement: Client TTFT Scaling (61.6K to 3.64M Tokens)",
                    subtitle=f"Cold uncached ($0.10/1M) vs warm cached ($0.01/1M) medians & observations{fit_note}",
                    x_labels=x_lbls, x_values=x_vals_m, x_label="Measured Prompt Length (Million Tokens)",
                    series=[
                        {"label": "Cold Uncached TTFT (median)", "values": [(sc_tiers[t]["cold"] or {}).get("ttft_p50_s") for t in tiers_present], "obs_points": cold_obs},
                        {"label": "Warm Cached TTFT (median)", "values": [(sc_tiers[t]["warm"] or {}).get("ttft_p50_s") for t in tiers_present], "obs_points": warm_obs},
                    ],
                    y_label="TTFT (seconds)", y_unit="s", y_min=0.0,
                ))

            with open(os.path.join(args.charts_dir, "02_savant_throughput_and_cache_cost.svg"), "w", encoding="utf-8") as f:
                f.write(svg_line_chart(
                    title="Savant 1.4 Endpoint Measurement: Rate-Derived Cost per Query (Cold vs. Cached)",
                    subtitle="Token-derived API cost at $0.10/1M uncached vs $0.01/1M cached (numeric token axis, log Y)",
                    x_labels=x_lbls, x_values=x_vals_m, x_label="Measured Prompt Length (Million Tokens)",
                    series=[
                        {"label": "Cold Uncached ($/query)", "values": [(sc_tiers[t]["cold"] or {}).get("mean_cost_usd") for t in tiers_present]},
                        {"label": "Warm Cached ($/query)", "values": [(sc_tiers[t]["warm"] or {}).get("mean_cost_usd") for t in tiers_present]},
                    ],
                    y_label="Cost per Query ($)", y_unit="", log_y=True,
                ))

            with open(os.path.join(args.charts_dir, "03_savant_output_tps.svg"), "w", encoding="utf-8") as f:
                f.write(svg_line_chart(
                    title="Savant 1.4 Endpoint Measurement: Client-Observed Visible Streaming Rate",
                    subtitle="Visible completion tokens (excluding hidden reasoning) divided by visible streaming interval",
                    x_labels=x_lbls, x_values=x_vals_m, x_label="Measured Prompt Length (Million Tokens)",
                    series=[
                        {"label": "Cold Visible Stream (tok/s)", "values": [(sc_tiers[t]["cold"] or {}).get("visible_stream_tok_s_p50") for t in tiers_present], "obs_points": cold_vtps_obs},
                        {"label": "Warm Visible Stream (tok/s)", "values": [(sc_tiers[t]["warm"] or {}).get("visible_stream_tok_s_p50") for t in tiers_present], "obs_points": warm_vtps_obs},
                    ],
                    y_label="Visible Stream Rate (tok/s)", y_unit=" t/s", y_min=0.0,
                ))

        cost_pts, lat_pts = [], []
        for arm, res in clean_pareto.items():
            sl = res.get("by_arena", {}).get("arena_1m")
            if not sl:
                continue
            acc_pct = round(100 * sl["strict_verified_accuracy"], 1)
            cost_val = sl["amortized_10q_cost_usd"]
            cost_pts.append({"label": f"{arm} ({acc_pct}%)", "x": max(0.0005, cost_val), "y": acc_pct})
            lat_pts.append({"label": f"{arm} ({acc_pct}%)", "x": sl["retry_wall_cached_median_s"] or sl["warm_median_latency_s"], "y": acc_pct})
        if cost_pts:
            with open(os.path.join(args.charts_dir, "04_pareto_cost_vs_accuracy_1m.svg"), "w", encoding="utf-8") as f:
                f.write(svg_pareto_scatter(
                    title="Study 2 (795K Arena): Amortized 10-Query API Cost vs. Generator-Key Strict Agreement",
                    subtitle="1 cold + 9 warm queries vs exact-evidence key agreement; local GPU at $0.0005 floor (marginal API fees)",
                    points=cost_pts, x_label="Amortized 10-Query API Cost (USD, log scale)", y_label="Strict Key Agreement (%)", log_x=True,
                ))
        if lat_pts:
            with open(os.path.join(args.charts_dir, "05_pareto_latency_vs_accuracy_1m.svg"), "w", encoding="utf-8") as f:
                f.write(svg_pareto_scatter(
                    title="Study 2 (795K Arena): Retry-Inclusive Cached Latency vs. Strict Key Agreement",
                    subtitle="Cached retry-inclusive median wall time vs exact-evidence key agreement across 30 tasks",
                    points=lat_pts, x_label="Median Wall Latency (seconds, log scale)", x_unit="s", y_label="Strict Key Agreement (%)", log_x=True,
                ))

        # m6 fix: plot `diffuse_strict_verified_accuracy` (NOT raw diffuse_exact_accuracy) to match strict subtitle!
        for aid, fname, label_sz in [("arena_1m", "06_task_breakdown_1m.svg", "795K-Token Arena"), ("arena_3m", "07_task_breakdown_3m.svg", "2.88M-Token Arena")]:
            arms_in = [a for a in clean_pareto if aid in clean_pareto[a].get("by_arena", {})]
            if not arms_in:
                continue
            bar_series = []
            for a in arms_in:
                sl = clean_pareto[a]["by_arena"][aid]
                bar_series.append({
                    "label": a,
                    "values": [
                        round(100 * (sl["diffuse_strict_verified_accuracy"] or 0), 1),
                        round(100 * (sl["contradiction_strict_cited_rate"] or 0), 1),
                        round(100 * (sl["negative_control_strict_verified_tnr"] or 0), 1),
                        round(100 * (sl["strict_verified_accuracy"] or 0), 1),
                    ],
                })
            with open(os.path.join(args.charts_dir, fname), "w", encoding="utf-8") as f:
                f.write(svg_grouped_bars(
                    title=f"Study 2 ({label_sz}): Strict Evidence-Set Agreement Breakdown (Frozen v2.0 Arms)",
                    subtitle="Every metric requires both correct verdict/math AND exact expected opaque evidence IDs",
                    groups=["Diffuse (Exact IDs)", "Contra (Exact IDs)", "No-Contra (Exact IDs)", "Strict Overall"],
                    series=bar_series, y_label="Agreement (%)", y_unit="%", y_max=100.0,
                ))


if __name__ == "__main__":
    main()
