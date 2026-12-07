"""Standalone zero-dependency deterministic scorer & SVG chart generator for Study 2 (`subq-savant-1.4` Reality Check).

Computes:
  - Numeric scaling-curve statistics with OLS linear fit, exact sample counts, first-attempt vs eventual reliability,
    and honest client-observed visible streaming tok/s (excluding hidden pre-content reasoning tokens).
  - Dual scoring across ALL tasks (`overall_accuracy` AND `strict_verified_accuracy` requiring exact opaque evidence IDs
    on contradictions, negative controls, AND diffuse aggregations).
  - Exact two-sided McNemar paired tests, exact Clopper-Pearson 95% binomial CIs, amortized 10-query cost accounting,
    and break-even query counts vs 2-hop RAG.

Usage:
    python3 score.py --tasks tasks.jsonl --runs-dir runs --out-json scored.json --charts-dir charts
"""
import argparse
import collections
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
    """Exact two-sided binomial McNemar p-value for discordant pair counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 6)


def _clopper_pearson_ci95(k: int, n: int) -> list[float]:
    """Exact two-sided 95% Clopper-Pearson binomial CI using bisection on exact binomial CDF (zero dependencies)."""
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
    return {"slope_s_per_m": round(slope, 3), "intercept_s": round(intercept, 3), "r2": round(r2, 4)}


def _visible_tps(r: dict) -> float | None:
    """Honest client-observed visible streaming tok/s (excluding hidden pre-content reasoning tokens)."""
    if r.get("visible_stream_tok_per_s") is not None:
        return float(r["visible_stream_tok_per_s"])
    ct = int(r.get("completion_tokens") or (r.get("usage") or {}).get("completion_tokens") or 0)
    rt = int(r.get("reasoning_tokens") or ((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    vis = max(0, ct - rt)
    e2e = r.get("elapsed_s")
    fc = r.get("first_content_s") or r.get("ttft_s")
    if vis > 0 and e2e is not None and fc is not None and float(e2e) > float(fc):
        return round(vis / (float(e2e) - float(fc)), 2)
    return None


def score_scaling(rows: list[dict]) -> dict:
    by_tier = collections.defaultdict(lambda: {"cold": [], "warm": [], "warm_prime": [], "errors": []})
    for r in rows:
        if r.get("section") != "scaling":
            continue
        t = r["tier"]
        if r.get("status") != "ok":
            by_tier[t]["errors"].append(r)
            continue
        by_tier[t][r.get("cache_mode", "cold")].append(r)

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
            vtps = [v for x in arr if (v := _visible_tps(x)) is not None]
            e2e_tps = [float(x["e2e_output_tok_per_s"]) for x in arr if x.get("e2e_output_tok_per_s") is not None]
            costs = [float(x["cost_usd"]) for x in arr if x.get("cost_usd") is not None]
            pts = [int(x["prompt_tokens"]) for x in arr if x.get("prompt_tokens") is not None]
            ctoks = [int(x["cached_tokens"]) for x in arr if x.get("cached_tokens") is not None]
            rtoks = [int(x.get("reasoning_tokens") or 0) for x in arr]
            first_ok = sum(1 for x in arr if x.get("first_attempt_ok", True))
            cache_ratio = (sum(ctoks) / max(1, sum(pts))) if pts else 0.0
            return {
                "n": len(arr),
                "first_attempt_ok_n": first_ok,
                "mean_prompt_tokens": int(round(sum(pts) / len(pts))) if pts else None,
                "cache_hit_ratio": round(cache_ratio, 4),
                "ttft_p50_s": round(statistics.median(ttfts), 3) if ttfts else None,
                "ttft_p95_s": _pct(ttfts, 0.95),
                "ttft_obs_s": [round(v, 3) for v in ttfts],
                "e2e_p50_s": round(statistics.median(e2es), 3) if e2es else None,
                "e2e_p95_s": _pct(e2es, 0.95),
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
            "errors": [{"mode": e.get("cache_mode"), "code": e.get("error_code"), "msg": e.get("error_message")} for e in bucket["errors"]],
        }
    return {
        "tiers": summary,
        "linear_fit_cold_ttft": _ols_linear_fit(cold_xs, cold_ys),
        "linear_fit_warm_ttft": _ols_linear_fit(warm_xs, warm_ys),
    }


def score_single_task(row: dict, task: dict) -> dict:
    parsed = row.get("parsed") if isinstance(row.get("parsed"), dict) else {}
    fam = task["family"]
    ev_truth = set(task.get("evidence_ids") or [])
    ev_pred = set(str(x).strip() for x in (parsed.get("evidence_ids") or []) if str(x).strip())
    ev_recall = len(ev_truth & ev_pred) / len(ev_truth) if ev_truth else 1.0
    exact_ev_set = (ev_truth == ev_pred) if ev_truth else True
    all_ev_cited = ev_truth.issubset(ev_pred) if ev_truth else True

    if fam == "diffuse_aggregation":
        try:
            pred_delta = int(round(float(parsed.get("net_delta"))))
        except (TypeError, ValueError):
            pred_delta = None
        try:
            pred_count = int(round(float(parsed.get("event_count"))))
        except (TypeError, ValueError):
            pred_count = None
        delta_exact = (pred_delta == task["truth_net_delta"])
        count_exact = (pred_count == task["truth_event_count"])
        abs_err = abs(pred_delta - task["truth_net_delta"]) if pred_delta is not None else None
        raw_ok = bool(delta_exact and count_exact)
        return {
            "correct": raw_ok,
            "strict_correct": bool(raw_ok and exact_ev_set),
            "delta_exact": delta_exact,
            "count_exact": count_exact,
            "abs_delta_err": abs_err,
            "exact_evidence_set": exact_ev_set,
            "all_evidence_cited": all_ev_cited,
            "evidence_recall": round(ev_recall, 4),
        }

    # subtle_contradiction or no_contradiction_control
    raw_v = str(parsed.get("verdict") or "").strip().lower().replace("-", "_").replace(" ", "_")
    if raw_v in ("contradiction", "yes", "true", "violation"):
        pred_v = "contradiction"
    elif raw_v in ("no_contradiction", "consistent", "no", "false", "none"):
        pred_v = "no_contradiction"
    else:
        pred_v = None
    verdict_ok = (pred_v == task["truth_verdict"])
    return {
        "correct": bool(verdict_ok),
        "strict_correct": bool(verdict_ok and exact_ev_set),
        "pred_verdict": pred_v,
        "truth_verdict": task["truth_verdict"],
        "exact_evidence_set": exact_ev_set,
        "all_evidence_cited": all_ev_cited,
        "evidence_recall": round(ev_recall, 4),
    }


def score_pareto_arm(rows: list[dict], tasks_by_id: dict[str, dict]) -> dict:
    # Deduplicate by task_id keeping first recorded attempt AND final successful row for honest reliability reporting!
    pareto_all = [r for r in rows if r.get("section") == "pareto" and r.get("task_id") in tasks_by_id]
    first_by_task: dict[str, dict] = {}
    ok_by_task: dict[str, dict] = {}
    for r in pareto_all:
        tid = r["task_id"]
        if tid not in first_by_task:
            first_by_task[tid] = r
        if r.get("status") == "ok":
            ok_by_task[tid] = r

    ok_rows = [ok_by_task[tid] for tid in ok_by_task]
    uncached_rows = [r for r in rows if r.get("section") == "pareto_uncached" and r.get("status") == "ok" and r["task_id"] in tasks_by_id]

    def summarize_slice(slice_rows: list[dict], cold_sample_rows: list[dict] | None = None) -> dict:
        if not slice_rows:
            return {}
        scored = [(r, tasks_by_id[r["task_id"]], score_single_task(r, tasks_by_id[r["task_id"]])) for r in slice_rows]
        n = len(scored)
        raw_n = sum(1 for _, _, s in scored if s["correct"])
        strict_n = sum(1 for _, _, s in scored if s["strict_correct"])

        # Reliability: first-attempt vs eventual
        first_attempt_ok_n = sum(
            1 for r in slice_rows
            if first_by_task.get(r["task_id"], {}).get("status") == "ok" and r.get("first_attempt_ok", True)
        )
        total_attempts = sum(int(r.get("n_attempts") or 1) for r in slice_rows)

        diff = [(r, t, s) for r, t, s in scored if t["family"] == "diffuse_aggregation"]
        con = [(r, t, s) for r, t, s in scored if t["family"] == "subtle_contradiction"]
        ncon = [(r, t, s) for r, t, s in scored if t["family"] == "no_contradiction_control"]

        tp = sum(1 for _, _, s in con if s["pred_verdict"] == "contradiction")
        fn = len(con) - tp
        fp = sum(1 for _, _, s in ncon if s["pred_verdict"] == "contradiction")
        prec = tp / max(1, tp + fp) if (tp + fp) else 0.0
        rec = tp / max(1, tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        fpr = fp / max(1, len(ncon)) if ncon else 0.0

        # Strict binary metrics (requiring exact [DOC, CHG] citations!)
        strict_tp = sum(1 for _, _, s in con if s["strict_correct"])
        strict_tn = sum(1 for _, _, s in ncon if s["strict_correct"])
        both_ev_retrieved_ncon = sum(1 for r, _, _ in ncon if ((r.get("retrieval") or {}).get("evidence_recall") or 0) >= 0.999) if any(r.get("retrieval") for r, _, _ in ncon) else None

        lats = [float(r["elapsed_s"]) for r in slice_rows if r.get("elapsed_s") is not None]
        ttfts = [float(r["ttft_s"]) for r in slice_rows if r.get("ttft_s") is not None]
        costs = [float(r["cost_usd"]) for r in slice_rows if r.get("cost_usd") is not None]
        is_full_ctx = (slice_rows[0].get("mode") == "full_context")
        warm_costs = costs[1:] if (len(costs) >= 3 and is_full_ctx) else costs
        warm_lats = lats[1:] if (len(lats) >= 3 and is_full_ctx) else lats
        mean_warm_cost = (sum(warm_costs) / len(warm_costs)) if warm_costs else 0.0
        mean_batch_cost = (sum(costs) / len(costs)) if costs else 0.0

        # Modeled amortized 10-query cost (1 cold + 9 warm) using actual uncached cold sample when available
        if cold_sample_rows:
            cold_mean = sum(float(x["cost_usd"]) for x in cold_sample_rows) / len(cold_sample_rows)
            amort_10q = (cold_mean + 9.0 * mean_warm_cost) / 10.0
        elif is_full_ctx and costs:
            amort_10q = (costs[0] + 9.0 * mean_warm_cost) / 10.0
        else:
            amort_10q = mean_batch_cost

        ev_recs = [s["evidence_recall"] for _, _, s in scored]
        ret_recs = [float((r.get("retrieval") or {}).get("evidence_recall")) for r in slice_rows if (r.get("retrieval") or {}).get("evidence_recall") is not None]

        return {
            "n_tasks": n,
            "correct_n": raw_n,
            "strict_verified_n": strict_n,
            "overall_accuracy": round(raw_n / n, 4),
            "strict_verified_accuracy": round(strict_n / n, 4),
            "first_attempt_ok_n": first_attempt_ok_n,
            "first_attempt_rate": round(first_attempt_ok_n / n, 4),
            "total_attempts": total_attempts,
            "diffuse_n": len(diff),
            "diffuse_exact_n": sum(1 for _, _, s in diff if s["correct"]),
            "diffuse_exact_accuracy": round(sum(1 for _, _, s in diff if s["correct"]) / max(1, len(diff)), 4) if diff else None,
            "diffuse_strict_verified_accuracy": round(sum(1 for _, _, s in diff if s["strict_correct"]) / max(1, len(diff)), 4) if diff else None,
            "diffuse_delta_exact_rate": round(sum(1 for _, _, s in diff if s["delta_exact"]) / max(1, len(diff)), 4) if diff else None,
            "diffuse_count_exact_rate": round(sum(1 for _, _, s in diff if s["count_exact"]) / max(1, len(diff)), 4) if diff else None,
            "contradiction_n": len(con),
            "contradiction_recall": round(rec, 4) if con else None,
            "contradiction_precision": round(prec, 4) if (con or ncon) else None,
            "contradiction_f1": round(f1, 4) if (con and ncon) else None,
            "contradiction_strict_cited_rate": round(strict_tp / max(1, len(con)), 4) if con else None,
            "negative_control_n": len(ncon),
            "negative_control_fp_n": fp,
            "negative_control_fpr": round(fpr, 4) if ncon else None,
            "negative_control_fpr_ci95": _clopper_pearson_ci95(fp, len(ncon)) if ncon else None,
            "negative_control_tnr": round(1.0 - fpr, 4) if ncon else None,
            "negative_control_strict_verified_tnr": round(strict_tn / max(1, len(ncon)), 4) if ncon else None,
            "negative_control_retriever_both_ev_n": both_ev_retrieved_ncon,
            "mean_cited_evidence_recall": round(sum(ev_recs) / len(ev_recs), 4),
            "mean_retriever_evidence_recall": round(sum(ret_recs) / len(ret_recs), 4) if ret_recs else None,
            "median_ttft_s": round(statistics.median(ttfts), 3) if ttfts else None,
            "median_latency_s": round(statistics.median(lats), 3) if lats else None,
            "warm_median_latency_s": round(statistics.median(warm_lats), 3) if warm_lats else None,
            "mean_cost_per_query_usd": round(mean_batch_cost, 5),
            "warm_cost_per_query_usd": round(mean_warm_cost, 5),
            "amortized_10q_cost_usd": round(amort_10q, 5),
            "total_cost_usd": round(sum(costs), 4),
        }

    per_task_outcomes = {}
    for r in ok_rows:
        s = score_single_task(r, tasks_by_id[r["task_id"]])
        per_task_outcomes[r["task_id"]] = {"correct": s["correct"], "strict_correct": s["strict_correct"]}

    out = {"overall": summarize_slice(ok_rows), "by_arena": {}, "_per_task": per_task_outcomes}
    for aid in ("arena_1m", "arena_3m"):
        sub = [r for r in ok_rows if r.get("arena_id") == aid]
        cold_sub = [r for r in uncached_rows if r.get("arena_id") == aid]
        if sub:
            out["by_arena"][aid] = summarize_slice(sub, cold_sample_rows=cold_sub)
    if uncached_rows:
        out["uncached_sample"] = {}
        for aid in ("arena_1m", "arena_3m"):
            sub = [r for r in uncached_rows if r.get("arena_id") == aid]
            if sub:
                out["uncached_sample"][aid] = summarize_slice(sub)
    return out


def compute_paired_comparisons(pareto_results: dict, ref_arm: str = "savant-1.4-full") -> dict:
    """Compute exact two-sided McNemar tests (raw & strict) + cost break-even vs reference arm."""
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
        raw_ref_only = sum(1 for tid in shared if ref_map[tid]["correct"] and not other_map[tid]["correct"])
        raw_oth_only = sum(1 for tid in shared if other_map[tid]["correct"] and not ref_map[tid]["correct"])
        st_ref_only = sum(1 for tid in shared if ref_map[tid]["strict_correct"] and not other_map[tid]["strict_correct"])
        st_oth_only = sum(1 for tid in shared if other_map[tid]["strict_correct"] and not ref_map[tid]["strict_correct"])
        out[f"{ref_arm}_vs_{arm}"] = {
            "n_shared": len(shared),
            "raw": {
                "ref_wins": raw_ref_only,
                "other_wins": raw_oth_only,
                "mcnemar_exact_p": _exact_two_sided_sign_p(raw_ref_only, raw_oth_only),
            },
            "strict_verified": {
                "ref_wins": st_ref_only,
                "other_wins": st_oth_only,
                "mcnemar_exact_p": _exact_two_sided_sign_p(st_ref_only, st_oth_only),
            },
        }
    return out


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
            scored = [(r, score_single_task(r, tasks_by_id[r["task_id"]])) for r in sub]
            n = len(scored)
            parsed_n = sum(1 for r, _ in scored if r.get("parsed_ok"))
            exact_n = sum(1 for _, s in scored if s["correct"])
            strict_n = sum(1 for _, s in scored if s["strict_correct"])
            lats = [float(r["elapsed_s"]) for r in sub if r.get("elapsed_s") is not None]
            costs = [float(r["cost_usd"]) for r in sub if r.get("cost_usd") is not None]
            rtoks = [int(((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens") or 0) for r in sub]
            return {
                "n_tasks": n,
                "parsed_n": parsed_n,
                "parsed_rate": round(parsed_n / n, 4),
                "diffuse_exact_n": exact_n,
                "diffuse_exact_accuracy": round(exact_n / n, 4),
                "diffuse_strict_verified_accuracy": round(strict_n / n, 4),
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
    """Mandatory failing controls for Study 2 scorer."""
    t_diff = {"task_id": "d1", "family": "diffuse_aggregation", "truth_net_delta": 14, "truth_event_count": 8, "evidence_ids": ["REV-1", "REV-2"]}
    t_con = {"task_id": "c1", "family": "subtle_contradiction", "truth_verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-1"]}
    t_nc = {"task_id": "n1", "family": "no_contradiction_control", "truth_verdict": "no_contradiction", "evidence_ids": ["DOC-2", "CHG-2"]}
    tmap = {"d1": t_diff, "c1": t_con, "n1": t_nc}

    # Control 1: Perfect responses with exact evidence sets -> 100% raw AND 100% strict
    good = [
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "d1", "parsed": {"net_delta": 14, "event_count": 8, "evidence_ids": ["REV-1", "REV-2"]}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "c1", "parsed": {"verdict": "contradiction", "evidence_ids": ["DOC-1", "CHG-1"]}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "n1", "parsed": {"verdict": "no_contradiction", "evidence_ids": ["DOC-2", "CHG-2"]}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
    ]
    sg = score_pareto_arm(good, tmap)["overall"]
    assert sg["overall_accuracy"] == 1.0 and sg["strict_verified_accuracy"] == 1.0 and sg["negative_control_strict_verified_tnr"] == 1.0, sg

    # Control 2: Negative control with right verdict BUT missing CHG-2 citation MUST fail strict_verified_accuracy!
    missing_ev = [
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "n1", "parsed": {"verdict": "no_contradiction", "evidence_ids": ["DOC-2"]}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
    ]
    sm = score_pareto_arm(missing_ev, tmap)["overall"]
    assert sm["overall_accuracy"] == 1.0 and sm["strict_verified_accuracy"] == 0.0 and sm["negative_control_strict_verified_tnr"] == 0.0, sm

    # Control 3: Paranoid false alarms + wrong sum -> FPR=1.0, diffuse=0.0, strict=0.0
    bad = [
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "d1", "parsed": {"net_delta": 99, "event_count": 3, "evidence_ids": []}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "c1", "parsed": {"verdict": "contradiction", "evidence_ids": []}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
        {"section": "pareto", "status": "ok", "arena_id": "arena_1m", "task_id": "n1", "parsed": {"verdict": "contradiction", "evidence_ids": []}, "elapsed_s": 2.0, "ttft_s": 1.0, "cost_usd": 0.02},
    ]
    sb = score_pareto_arm(bad, tmap)["overall"]
    assert sb["diffuse_exact_accuracy"] == 0.0 and sb["negative_control_fpr"] == 1.0 and sb["strict_verified_accuracy"] == 0.0, sb

    # Control 4: Exact McNemar p-values & Clopper-Pearson upper bound
    assert abs(_exact_two_sided_sign_p(8, 0) - 0.007813) < 1e-5
    assert abs(_exact_two_sided_sign_p(7, 3) - 0.34375) < 1e-5
    ci = _clopper_pearson_ci95(0, 16)
    assert ci[0] == 0.0 and 0.20 <= ci[1] <= 0.21, ci


def main():
    run_self_checks()
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--charts-dir", default=None)
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(args.tasks, "r", encoding="utf-8") if l.strip()]
    tmap = {t["task_id"]: t for t in tasks}

    scaling_rows = []
    ablation_rows = []
    pareto_results = {}
    for fname in sorted(os.listdir(args.runs_dir)):
        if not fname.endswith(".jsonl"):
            continue
        rows = [json.loads(l) for l in open(os.path.join(args.runs_dir, fname), "r", encoding="utf-8") if l.strip()]
        if fname == "savant-1.4-scaling.jsonl":
            scaling_rows.extend(rows)
        elif fname == "savant-1.4-ablation.jsonl":
            ablation_rows.extend(rows)
        else:
            arm_id = fname[:-6]
            pareto_results[arm_id] = score_pareto_arm(rows, tmap)

    paired = compute_paired_comparisons(pareto_results, ref_arm="savant-1.4-full")
    # Strip internal _per_task map before JSON serialization
    clean_pareto = {arm: {k: v for k, v in d.items() if k != "_per_task"} for arm, d in pareto_results.items()}

    out = {
        "scaling": score_scaling(scaling_rows),
        "pareto": clean_pareto,
        "paired_comparisons": paired,
    }
    if ablation_rows:
        out["savant_ablation"] = score_savant_ablation(ablation_rows, tmap)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("Study 2 scorer self-checks passed.")
    sc_tiers = out["scaling"].get("tiers") or {}
    if sc_tiers:
        print(f"\n=== Part A: Scaling Curve (cold linear fit: {out['scaling'].get('linear_fit_cold_ttft')}) ===")
        for t, d in sc_tiers.items():
            c, w = d.get("cold") or {}, d.get("warm") or {}
            print(
                f"  {t:5s} (n={c.get('n')}/{w.get('n')}) | tok={c.get('mean_prompt_tokens') or w.get('mean_prompt_tokens'):,} | "
                f"cold TTFT={c.get('ttft_p50_s')}s (${c.get('mean_cost_usd')}) | "
                f"warm TTFT={w.get('ttft_p50_s')}s (${w.get('mean_cost_usd')}) | "
                f"vis_tps={w.get('visible_stream_tok_s_p50') or c.get('visible_stream_tok_s_p50')} | errs={d.get('n_errors')}"
            )
    if clean_pareto:
        print("\n=== Part B: Pareto Arms (Raw vs Strict Evidence-Verified Accuracy) ===")
        for arm, res in clean_pareto.items():
            ov = res.get("overall") or {}
            print(
                f"  {arm:32s} [ALL {ov.get('n_tasks',0):2d}] | raw={ov.get('correct_n',0):2d}/{ov.get('n_tasks',0):2d} ({100*(ov.get('overall_accuracy') or 0):5.1f}%) | "
                f"strict={ov.get('strict_verified_n',0):2d}/{ov.get('n_tasks',0):2d} ({100*(ov.get('strict_verified_accuracy') or 0):5.1f}%) | "
                f"diff={100*(ov.get('diffuse_exact_accuracy') or 0):5.1f}% | F1={ov.get('contradiction_f1')} | "
                f"FPR={100*(ov.get('negative_control_fpr') or 0):4.1f}% | 1st_ok={ov.get('first_attempt_ok_n')}/{ov.get('n_tasks')}"
            )
            for aid, sl in res.get("by_arena", {}).items():
                print(
                    f"    -> {aid:8s} | raw={sl['correct_n']:2d}/{sl['n_tasks']:2d} | strict={sl['strict_verified_n']:2d}/{sl['n_tasks']:2d} | "
                    f"warm_lat={sl['warm_median_latency_s']}s | warm_$/q=${sl['warm_cost_per_query_usd']:.4f} | amort10=${sl['amortized_10q_cost_usd']:.4f}"
                )

    if args.charts_dir:
        try:
            from subq_bench.charts import svg_grouped_bars, svg_line_chart, svg_pareto_scatter
        except ImportError:
            return
        os.makedirs(args.charts_dir, exist_ok=True)

        tiers_present = [t for t in SCALING_TIERS if t in sc_tiers]
        if tiers_present:
            x_vals_m = []
            x_lbls = []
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
            fit_note = f" | Cold OLS fit: {fit.get('intercept_s')}s + {fit.get('slope_s_per_m')}s/M (R^2={fit.get('r2')})" if fit else ""
            with open(os.path.join(args.charts_dir, "01_savant_ttft_scaling.svg"), "w", encoding="utf-8") as f:
                f.write(svg_line_chart(
                    title="Savant 1.4 Reality Check: Wall-Clock TTFT Scaling (Numeric Prompt Tokens)",
                    subtitle=f"Cold uncached ($0.10/1M) vs warm cached ($0.01/1M) medians & raw observations{fit_note}",
                    x_labels=x_lbls, x_values=x_vals_m, x_label="Exact Prompt Length (Million Tokens)",
                    series=[
                        {"label": "Cold Uncached TTFT (median)", "values": [(sc_tiers[t]["cold"] or {}).get("ttft_p50_s") for t in tiers_present], "obs_points": cold_obs},
                        {"label": "Warm Cached TTFT (median)", "values": [(sc_tiers[t]["warm"] or {}).get("ttft_p50_s") for t in tiers_present], "obs_points": warm_obs},
                    ],
                    y_label="TTFT (seconds)", y_unit="s", y_min=0.0,
                ))

            with open(os.path.join(args.charts_dir, "02_savant_throughput_and_cache_cost.svg"), "w", encoding="utf-8") as f:
                f.write(svg_line_chart(
                    title="Savant 1.4 Reality Check: Rate-Derived Cost per Query (Cold vs. Cached)",
                    subtitle="Token-derived API cost at $0.10/1M uncached vs $0.01/1M cached (numeric token axis, log Y)",
                    x_labels=x_lbls, x_values=x_vals_m, x_label="Exact Prompt Length (Million Tokens)",
                    series=[
                        {"label": "Cold Uncached ($/query)", "values": [(sc_tiers[t]["cold"] or {}).get("mean_cost_usd") for t in tiers_present]},
                        {"label": "Warm Cached ($/query)", "values": [(sc_tiers[t]["warm"] or {}).get("mean_cost_usd") for t in tiers_present]},
                    ],
                    y_label="Cost per Query ($)", y_unit="", log_y=True,
                ))

            with open(os.path.join(args.charts_dir, "03_savant_output_tps.svg"), "w", encoding="utf-8") as f:
                f.write(svg_line_chart(
                    title="Savant 1.4 Reality Check: Client-Observed Visible Streaming Rate",
                    subtitle="Visible completion tokens (excluding hidden reasoning) divided by visible streaming interval",
                    x_labels=x_lbls, x_values=x_vals_m, x_label="Exact Prompt Length (Million Tokens)",
                    series=[
                        {"label": "Cold Visible Stream (tok/s)", "values": [(sc_tiers[t]["cold"] or {}).get("visible_stream_tok_s_p50") for t in tiers_present], "obs_points": cold_vtps_obs},
                        {"label": "Warm Visible Stream (tok/s)", "values": [(sc_tiers[t]["warm"] or {}).get("visible_stream_tok_s_p50") for t in tiers_present], "obs_points": warm_vtps_obs},
                    ],
                    y_label="Visible Stream Rate (tok/s)", y_unit=" t/s", y_min=0.0,
                ))

        # Charts 4 & 5: Pareto Frontiers on 1M Arena using Strict Verified Accuracy
        cost_pts, lat_pts = [], []
        for arm, res in clean_pareto.items():
            sl = res.get("by_arena", {}).get("arena_1m")
            if not sl:
                continue
            acc_pct = round(100 * sl["strict_verified_accuracy"], 1)
            cost_val = sl["amortized_10q_cost_usd"]
            cost_pts.append({"label": f"{arm} ({acc_pct}%)", "x": max(0.0005, cost_val), "y": acc_pct})
            lat_pts.append({"label": f"{arm} ({acc_pct}%)", "x": sl["warm_median_latency_s"], "y": acc_pct})
        if cost_pts:
            with open(os.path.join(args.charts_dir, "04_pareto_cost_vs_accuracy_1m.svg"), "w", encoding="utf-8") as f:
                f.write(svg_pareto_scatter(
                    title="Savant 1.4 Reality Check: Cost vs. Strict Evidence-Verified Accuracy (1M Arena)",
                    subtitle="Amortized 10-query API cost (1 cold + 9 warm) vs strict exact-evidence accuracy; local GPU at $0.0005 floor",
                    points=cost_pts, x_label="Amortized 10-Query API Cost (USD, log scale)", y_label="Strict Verified Accuracy (%)", log_x=True,
                ))
        if lat_pts:
            with open(os.path.join(args.charts_dir, "05_pareto_latency_vs_accuracy_1m.svg"), "w", encoding="utf-8") as f:
                f.write(svg_pareto_scatter(
                    title="Savant 1.4 Reality Check: Latency vs. Strict Evidence-Verified Accuracy (1M Arena)",
                    subtitle="Warm median end-to-end latency vs strict exact-evidence accuracy across all 30 tasks",
                    points=lat_pts, x_label="Median End-to-End Latency (seconds, log scale)", x_unit="s", y_label="Strict Verified Accuracy (%)", log_x=True,
                ))

        # Charts 6 & 7: Task Breakdown (including BM25 & Strict Verified!)
        for aid, fname, label_sz in [("arena_1m", "06_task_breakdown_1m.svg", "1M-Token Arena"), ("arena_3m", "07_task_breakdown_3m.svg", "3.0M-Token Arena")]:
            arms_in = [a for a in clean_pareto if aid in clean_pareto[a].get("by_arena", {})]
            if not arms_in:
                continue
            bar_series = []
            for a in arms_in:
                sl = clean_pareto[a]["by_arena"][aid]
                bar_series.append({
                    "label": a,
                    "values": [
                        round(100 * (sl["diffuse_exact_accuracy"] or 0), 1),
                        round(100 * (sl["contradiction_strict_cited_rate"] or 0), 1),
                        round(100 * (sl["negative_control_strict_verified_tnr"] or 0), 1),
                        round(100 * (sl["strict_verified_accuracy"] or 0), 1),
                    ],
                })
            with open(os.path.join(args.charts_dir, fname), "w", encoding="utf-8") as f:
                f.write(svg_grouped_bars(
                    title=f"Savant 1.4 Reality Check ({label_sz}): Strict Evidence-Verified Breakdown (All Arms incl. BM25)",
                    subtitle="Every metric requires both correct verdict/math AND exact opaque evidence IDs (no unverified negatives)",
                    groups=["Diffuse Math", "Contra (Cited)", "No-Contra (Cited)", "Strict Overall"],
                    series=bar_series, y_label="Score (%)", y_unit="%", y_max=100.0,
                ))


if __name__ == "__main__":
    main()
