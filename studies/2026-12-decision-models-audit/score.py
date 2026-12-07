"""Standalone zero-dependency deterministic scorer & SVG chart generator for Study 1 (Decision Models Audit).

Statistical & Methodological Controls:
  - Explicitly separates WHOLE-REPLY strict JSON compliance from collector-EXTRACTED JSON compliance on every row.
  - Separates complete-4-order valid-choice flips from parse-failure-inclusive flips.
  - Reports item-level `perm_idx=0` Wilson 95% CIs AND 5,000-draw item-clustered bootstrap 95% CIs for accuracy.
  - Reports BOTH pooled AUROC and post-hoc WITHIN-FAMILY AUROC sensitivity (plus exact bootstrap usable-draw counts).
  - Computes equal-opportunity 3-call repeat vs. first-3-rotation exact paired McNemar p-values (full precision).
  - Scores 20 bidirectional true counterfactual abstention pairs (`abstention_swap`: 10 remove_notice + 10 add_notice).
  - Scores 60 shortcut-proof 3-way counterbalanced `noul` probes & counterbalanced `batch_240k` with explicit cache telemetry.
  - Distinguishes final-attempt latency from retry-inclusive latency, warm-only marginal cost, and upstream output cost share.
  - Scores LIVE END-TO-END TIMED held-out cascades for ALL FIVE decision models (`live-fresh-cascade-dm.jsonl`) plus
    paired prompted-JSON vs. provider-enforced JSON-schema (`claude-sonnet-5.5-strict`, `qwen3.6-35b-local-strict`).

Usage:
    python3 score.py --runs-dir runs --out-json scored.json --charts-dir charts
"""
import argparse
import collections
from datetime import datetime
import json
import math
import os
import random
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.isdir(os.path.join(REPO_ROOT, "subq_bench")) and REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

TIER_ORDER = ["16K", "64K", "128K", "224K", "352K"]
FAMILY_ORDER = [
    "two_clause_routing",
    "abstention_twin_answerable",
    "abstention_twin_unanswerable",
    "packet_internal_extremum",
    "packet_count_bucket",
    "rubric_multi_signal",
]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def _is_whole_reply_json(text: str | None) -> bool:
    """Return True iff the entire trimmed response string parses as one JSON object with zero surrounding prose/fences."""
    if not isinstance(text, str):
        return False
    s = text.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return False
    try:
        obj = json.loads(s)
        return isinstance(obj, dict)
    except ValueError:
        return False


def _row_whole_reply_valid(row: dict) -> bool:
    kind = row.get("kind")
    if kind == "systemone":
        return bool(row.get("parsed_ok"))
    if kind == "chat_logprobs":
        return bool(row.get("parsed_ok"))
    if "raw_text" in row:
        return _is_whole_reply_json(row.get("raw_text")) and bool(row.get("strict_json_ok", row.get("parsed_ok")))
    return bool(row.get("whole_reply_json_ok", row.get("strict_json_ok", row.get("parsed_ok"))))


def _retry_inclusive_elapsed_s(row: dict) -> float | None:
    el = row.get("elapsed_s")
    n_att = int(row.get("n_attempts") or 1)
    if n_att <= 1:
        return float(el) if el is not None else None
    su, fu = row.get("started_utc"), row.get("finished_utc")
    if su and fu:
        try:
            t0 = datetime.fromisoformat(su.replace("Z", "+00:00"))
            t1 = datetime.fromisoformat(fu.replace("Z", "+00:00"))
            span = (t1 - t0).total_seconds()
            if el is not None:
                return max(float(el), float(span))
            return float(span)
        except ValueError:
            pass
    atts = row.get("attempts") or []
    if atts:
        return sum(float(a.get("elapsed_s") or 0.0) for a in atts)
    return float(el) if el is not None else None


def _exact_two_sided_sign_p(b: int, c: int) -> float:
    """Exact two-sided binomial / McNemar p-value retained at full IEEE-754 precision (never truncated to 6 decimals)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * tail))


def compute_ece_and_bins(conf_correct_pairs: list[tuple[float, int]], n_bins: int = 10) -> tuple[float, list[dict], list[dict]]:
    if not conf_correct_pairs:
        return 0.0, [], []
    n = len(conf_correct_pairs)
    bins = [{"lo": i / n_bins, "hi": (i + 1) / n_bins, "confs": [], "accs": []} for i in range(n_bins)]
    for c, y in conf_correct_pairs:
        c = max(0.0, min(1.0, float(c)))
        idx = min(n_bins - 1, int(c * n_bins))
        bins[idx]["confs"].append(c)
        bins[idx]["accs"].append(int(y))
    ece = 0.0
    out_bins = []
    flagged = []
    for b in bins:
        m = len(b["confs"])
        if m == 0:
            out_bins.append({"lo": round(b["lo"], 2), "hi": round(b["hi"], 2), "n": 0, "conf": None, "acc": None})
            continue
        mc = sum(b["confs"]) / m
        ma = sum(b["accs"]) / m
        gap = ma - mc
        ece += (m / n) * abs(gap)
        entry = {"lo": round(b["lo"], 2), "hi": round(b["hi"], 2), "n": m, "conf": round(mc, 4), "acc": round(ma, 4), "gap": round(gap, 4)}
        out_bins.append(entry)
        if m >= 20 and abs(gap) >= 0.08:
            flagged.append(entry)
    return round(ece, 5), out_bins, flagged


def compute_adaptive_ece(conf_correct_pairs: list[tuple[float, int]], n_bins: int = 10) -> float:
    if not conf_correct_pairs:
        return 0.0
    ordered = sorted(conf_correct_pairs, key=lambda x: x[0])
    n = len(ordered)
    ece = 0.0
    for i in range(n_bins):
        lo = (i * n) // n_bins
        hi = ((i + 1) * n) // n_bins
        chunk = ordered[lo:hi]
        if not chunk:
            continue
        mc = sum(c for c, _ in chunk) / len(chunk)
        ma = sum(y for _, y in chunk) / len(chunk)
        ece += (len(chunk) / n) * abs(ma - mc)
    return round(ece, 5)


def compute_auroc_exact(scores_labels: list[tuple[float, int]]) -> float | None:
    pos = [s for s, y in scores_labels if y == 1]
    neg = [s for s, y in scores_labels if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for ng in neg:
            if p > ng:
                wins += 1.0
            elif p == ng:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def compute_auroc(scores_labels: list[tuple[float, int]]) -> float | None:
    val = compute_auroc_exact(scores_labels)
    return round(val, 4) if val is not None else None


def compute_within_family_auroc(fam_scores_labels: dict[str, list[tuple[float, int]]]) -> float | None:
    """Post-hoc sensitivity: AUROC restricting correct/incorrect pairs strictly to the same task family."""
    total_wins = 0.0
    total_pairs = 0
    for pairs in fam_scores_labels.values():
        pos = [s for s, y in pairs if y == 1]
        neg = [s for s, y in pairs if y == 0]
        if not pos or not neg:
            continue
        for p in pos:
            for ng in neg:
                if p > ng:
                    total_wins += 1.0
                elif p == ng:
                    total_wins += 0.5
        total_pairs += len(pos) * len(neg)
    if total_pairs == 0:
        return None
    return round(total_wins / total_pairs, 4)


def compute_clustered_bootstrap_accuracy(
    task_acc_clusters: dict[str, list[int]],
    *,
    n_boot: int = 5000,
    seed: int = 20261206,
) -> list[float] | None:
    """Item-clustered 95% bootstrap CI for rotation-averaged accuracy (keeping all rotations of each item together)."""
    tids = sorted(task_acc_clusters)
    if len(tids) < 5:
        return None
    rng = random.Random(seed)
    n_t = len(tids)
    vals = []
    for _ in range(n_boot):
        c_sum = 0
        c_n = 0
        for _ in range(n_t):
            arr = task_acc_clusters[tids[rng.randrange(n_t)]]
            c_sum += sum(arr)
            c_n += len(arr)
        vals.append(c_sum / c_n)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[min(len(vals) - 1, int(0.975 * len(vals)))], 4)]


def compute_clustered_bootstrap_auroc(
    task_clusters: dict[str, list[tuple[float, int]]],
    *,
    n_boot: int = 5000,
    seed: int = 20261206,
) -> tuple[list[float] | None, int]:
    """Item-level clustered bootstrap keeping all 4 rotations of each task_id together; returns (ci95, usable_draws)."""
    tids = sorted(task_clusters)
    if len(tids) < 5:
        return None, 0
    rng = random.Random(seed)
    vals = []
    n_t = len(tids)
    for _ in range(n_boot):
        sample = []
        for _ in range(n_t):
            sample.extend(task_clusters[tids[rng.randrange(n_t)]])
        n_pos = sum(y for _, y in sample)
        n_neg = len(sample) - n_pos
        if n_pos == 0 or n_neg == 0:
            continue
        sample.sort(key=lambda x: x[0])
        rank_sum_pos = 0.0
        i = 0
        m = len(sample)
        while i < m:
            j = i + 1
            while j < m and sample[j][0] == sample[i][0]:
                j += 1
            avg_rank = 0.5 * (i + 1 + j)
            pos_in_grp = sum(sample[k][1] for k in range(i, j))
            rank_sum_pos += pos_in_grp * avg_rank
            i = j
        auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
        vals.append(auc)
    if len(vals) < 100:
        return None, len(vals)
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))]
    return [round(lo, 4), round(hi, 4)], len(vals)


def compute_abstention_curve(conf_correct_pairs: list[tuple[float, int]]) -> dict:
    """Compute threshold curve + tie-averaged AURC AND explicit min/max tie-order bounds."""
    if not conf_correct_pairs:
        return {"thresholds": [], "aurc_tie_avg": None, "aurc_tie_min": None, "aurc_tie_max": None}
    n = len(conf_correct_pairs)
    thresholds = [0.0, 0.35, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.98]
    curve = []
    for tau in thresholds:
        kept = [y for c, y in conf_correct_pairs if c >= tau]
        cov = len(kept) / n
        acc = (sum(kept) / len(kept)) if kept else None
        curve.append({
            "threshold": tau,
            "coverage": round(cov, 4),
            "n_kept": len(kept),
            "n_correct_kept": sum(kept),
            "selective_accuracy": round(acc, 4) if acc is not None else None,
            "selective_risk": round(1.0 - acc, 4) if acc is not None else None,
        })

    def _aurc_of(ordered_ys):
        cum_err = 0.0
        s = 0.0
        for idx, y in enumerate(ordered_ys, 1):
            cum_err += (1.0 - y)
            s += (cum_err / idx)
        return round(s / n, 6)

    # Group by exact confidence descending
    by_c: dict[float, list[int]] = collections.defaultdict(list)
    for c, y in conf_correct_pairs:
        by_c[round(float(c), 8)].append(int(y))
    avg_ys, min_ys, max_ys = [], [], []
    for c in sorted(by_c, reverse=True):
        ys = by_c[c]
        mean_y = sum(ys) / len(ys)
        avg_ys.extend([mean_y] * len(ys))
        # Best possible tie order: 1s before 0s -> minimum AURC
        min_ys.extend(sorted(ys, reverse=True))
        # Worst possible tie order: 0s before 1s -> maximum AURC
        max_ys.extend(sorted(ys))

    return {
        "thresholds": curve,
        "aurc_tie_avg": _aurc_of(avg_ys),
        "aurc_tie_min": _aurc_of(min_ys),
        "aurc_tie_max": _aurc_of(max_ys),
    }


def _canonical_prob_map(row: dict) -> dict[str, float]:
    probs = row.get("probabilities") or {}
    l2c = row.get("label_to_canonical") or {}
    out = {}
    for lbl, cid in l2c.items():
        if lbl in probs:
            try:
                out[cid] = float(probs[lbl])
            except (TypeError, ValueError):
                pass
    s = sum(out.values())
    if s > 0:
        out = {k: v / s for k, v in out.items()}
    return out


def score_choice_rows(rows: list[dict], *, run_bootstrap: bool = False) -> dict:
    if not rows:
        return {}
    n_evals = len(rows)
    n_strict_parsed = sum(1 for r in rows if r.get("strict_json_ok", r.get("parsed_ok")))
    n_strict_correct = sum(
        1 for r in rows
        if r.get("strict_json_ok", r.get("parsed_ok")) and r.get("pred_canonical") == r.get("correct_canonical")
    )
    n_whole_valid = sum(1 for r in rows if _row_whole_reply_valid(r))
    n_whole_correct = sum(
        1 for r in rows
        if _row_whole_reply_valid(r) and r.get("pred_canonical") == r.get("correct_canonical")
    )
    n_fallback_correct = sum(
        1 for r in rows
        if (r.get("fallback_canonical") or r.get("pred_canonical")) == r.get("correct_canonical")
    )
    acc = n_strict_correct / n_evals

    # Item-level perm_idx=0 accuracy & Wilson 95% CI (independent across distinct items within corpus; no rotation inflation!)
    p0_rows = [r for r in rows if r.get("perm_idx") == 0]
    p0_n = len(p0_rows)
    p0_corr = sum(
        1 for r in p0_rows
        if r.get("strict_json_ok", r.get("parsed_ok")) and r.get("pred_canonical") == r.get("correct_canonical")
    )
    p0_lo, p0_hi = wilson_ci(p0_corr, p0_n) if p0_n else (0.0, 0.0)

    by_task = collections.defaultdict(list)
    by_dossier_pairs = collections.defaultdict(list)
    by_family_pairs = collections.defaultdict(list)
    task_conf_clusters = collections.defaultdict(list)
    task_acc_clusters = collections.defaultdict(list)
    pos_counts = collections.Counter()
    conf_pairs = []
    native_conf_pairs = []
    brier_vals = []
    latencies = []
    retry_inc_latencies = []
    costs = []
    warm_costs = []
    upstream_comp_cost = 0.0
    upstream_tot_cost = 0.0
    first_ok_n = sum(1 for r in rows if r.get("first_attempt_ok", True))
    n_retried_calls = sum(1 for r in rows if int(r.get("n_attempts") or 1) > 1)
    n_extra_retry_attempts = sum(max(0, int(r.get("n_attempts") or 1) - 1) for r in rows)

    for r in rows:
        by_task[r["task_id"]].append(r)
        if r.get("pred_label") in ("A", "B", "C", "D"):
            pos_counts[r["pred_label"]] += 1
        if r.get("elapsed_s") is not None:
            latencies.append(float(r["elapsed_s"]))
        ri_lat = _retry_inclusive_elapsed_s(r)
        if ri_lat is not None:
            retry_inc_latencies.append(ri_lat)
        if r.get("cost_usd") is not None:
            c_val = float(r["cost_usd"])
            costs.append(c_val)
            usage = r.get("usage") or {}
            ptd = usage.get("prompt_tokens_details") or {}
            if int(ptd.get("cached_tokens") or 0) > 0:
                warm_costs.append(c_val)
            cd = usage.get("cost_details") or {}
            if cd.get("upstream_inference_completions_cost") is not None:
                upstream_comp_cost += float(cd["upstream_inference_completions_cost"])
                upstream_tot_cost += c_val

        is_corr = 1 if (r.get("strict_json_ok", r.get("parsed_ok")) and r.get("pred_canonical") == r.get("correct_canonical")) else 0
        task_acc_clusters[r["task_id"]].append(is_corr)
        cprobs = _canonical_prob_map(r)
        if cprobs and r.get("strict_json_ok", r.get("parsed_ok")):
            pred_cid = r.get("pred_canonical")
            top_p = cprobs.get(pred_cid, max(cprobs.values()))
            conf_pairs.append((top_p, is_corr))
            task_conf_clusters[r["task_id"]].append((top_p, is_corr))
            by_dossier_pairs[r.get("dossier_id", "unknown")].append((top_p, is_corr))
            by_family_pairs[r.get("family", "unknown")].append((top_p, is_corr))
            corr_cid = r["correct_canonical"]
            brier = sum((cprobs.get(cid, 0.0) - (1.0 if cid == corr_cid else 0.0)) ** 2 for cid in set(cprobs) | {corr_cid})
            brier_vals.append(brier)
        if r.get("native_confidence") is not None:
            native_conf_pairs.append((float(r["native_confidence"]), is_corr))

    multi_tasks = [rs for rs in by_task.values() if len(rs) >= 2]
    any_flips = 0
    complete_4order_n = 0
    complete_4order_flips = 0
    pair_disagreements = 0
    pair_total = 0
    tv_spreads = []
    nonzero_tv_n = 0
    all_4_correct = 0

    for rs in multi_tasks:
        preds = [r.get("pred_canonical") for r in rs]
        if len(set(preds)) > 1:
            any_flips += 1
        if len(rs) == 4 and all(r.get("strict_json_ok", r.get("parsed_ok")) and r.get("pred_canonical") is not None for r in rs):
            complete_4order_n += 1
            if len(set(preds)) > 1:
                complete_4order_flips += 1
        if all(r.get("strict_json_ok", r.get("parsed_ok")) and r.get("pred_canonical") == r.get("correct_canonical") for r in rs):
            all_4_correct += 1
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                pair_total += 1
                if preds[i] != preds[j]:
                    pair_disagreements += 1
        cmaps = [_canonical_prob_map(r) for r in rs]
        cmaps = [m for m in cmaps if m]
        if len(cmaps) >= 2:
            keys = set().union(*cmaps)
            max_tv = 0.0
            for i in range(len(cmaps)):
                for j in range(i + 1, len(cmaps)):
                    tv = 0.5 * sum(abs(cmaps[i].get(k, 0.0) - cmaps[j].get(k, 0.0)) for k in keys)
                    if tv > max_tv:
                        max_tv = tv
            tv_spreads.append(max_tv)
            if max_tv > 1e-12:
                nonzero_tv_n += 1

    n_tasks = len(multi_tasks)
    any_flip_rate = (any_flips / n_tasks) if n_tasks else 0.0
    flip_lo, flip_hi = wilson_ci(any_flips, n_tasks)
    pairwise_flip = (pair_disagreements / pair_total) if pair_total else 0.0

    ece, rel_bins, flagged_bins = compute_ece_and_bins(conf_pairs, n_bins=10)
    aece = compute_adaptive_ece(conf_pairs, n_bins=10)
    auroc_exact = compute_auroc_exact(conf_pairs)
    auroc = round(auroc_exact, 4) if auroc_exact is not None else None
    within_fam_auroc = compute_within_family_auroc(by_family_pairs)
    auroc_ci95, auroc_boot_draws = compute_clustered_bootstrap_auroc(task_conf_clusters) if run_bootstrap else (None, 0)
    acc_clust_ci95 = compute_clustered_bootstrap_accuracy(task_acc_clusters) if run_bootstrap else None
    abstention = compute_abstention_curve(conf_pairs)

    # Leave-one-dossier-out AUROC sensitivity range
    lodo_range = None
    if run_bootstrap and len(by_dossier_pairs) >= 3:
        lodo_vals = []
        for drop_d in by_dossier_pairs:
            sub_p = [pair for did, arr in by_dossier_pairs.items() if did != drop_d for pair in arr]
            a = compute_auroc(sub_p)
            if a is not None:
                lodo_vals.append(a)
        if lodo_vals:
            lodo_range = [round(min(lodo_vals), 4), round(max(lodo_vals), 4)]

    native_audit = None
    if native_conf_pairs:
        nc_90 = [y for c, y in native_conf_pairs if c >= 0.90]
        nc_95 = [y for c, y in native_conf_pairs if c >= 0.95]
        native_audit = {
            "field_name": "confidence",
            "formula_note": "On 4-choice SystemOne records, confidence = (4 * probabilities[choice] - 1) / 3 (approximate at rounded provider precision)",
            "auroc": compute_auroc(native_conf_pairs),
            "at_0_90": {"n_kept": len(nc_90), "n_correct": sum(nc_90), "coverage": round(len(nc_90) / len(native_conf_pairs), 4), "selective_accuracy": round(sum(nc_90) / len(nc_90), 4) if nc_90 else None},
            "at_0_95": {"n_kept": len(nc_95), "n_correct": sum(nc_95), "coverage": round(len(nc_95) / len(native_conf_pairs), 4), "selective_accuracy": round(sum(nc_95) / len(nc_95), 4) if nc_95 else None},
        }

    total_pos = sum(pos_counts.values()) or 1
    pos_dist = {k: round(pos_counts.get(k, 0) / total_pos, 4) for k in ("A", "B", "C", "D")}
    max_pos_dev = round(max(abs(v - 0.25) for v in pos_dist.values()), 4)
    p95_lat = sorted(latencies)[int(0.95 * (len(latencies) - 1))] if latencies else None
    ri_p95_lat = sorted(retry_inc_latencies)[int(0.95 * (len(retry_inc_latencies) - 1))] if retry_inc_latencies else None

    return {
        "n_evals": n_evals,
        "n_unique_decisions": n_tasks,
        "n_calibrated_evals": len(conf_pairs),
        "strict_parsed_n": n_strict_parsed,
        "extracted_parsed_n": n_strict_parsed,
        "parsed_rate": round(n_strict_parsed / n_evals, 4),
        "whole_reply_json_valid_n": n_whole_valid,
        "whole_reply_json_valid_rate": round(n_whole_valid / n_evals, 4),
        "strict_correct_n": n_strict_correct,
        "extracted_correct_n": n_strict_correct,
        "whole_reply_json_correct_n": n_whole_correct,
        "whole_reply_json_accuracy": round(n_whole_correct / n_evals, 4),
        "fallback_correct_n": n_fallback_correct,
        "accuracy": round(acc, 4),
        "accuracy_exact": round(acc, 6),
        "fallback_inclusive_accuracy": round(n_fallback_correct / n_evals, 4),
        "perm0_n": p0_n,
        "perm0_correct_n": p0_corr,
        "perm0_accuracy": round(p0_corr / p0_n, 4) if p0_n else None,
        "perm0_accuracy_ci95": [round(p0_lo, 4), round(p0_hi, 4)] if p0_n else None,
        "accuracy_item_clustered_ci95": acc_clust_ci95,
        "accuracy_ci95": acc_clust_ci95 if acc_clust_ci95 else ([round(p0_lo, 4), round(p0_hi, 4)] if p0_n else None),
        "first_attempt_rate": round(first_ok_n / n_evals, 4),
        "n_retried_calls": n_retried_calls,
        "n_extra_retry_attempts": n_extra_retry_attempts,
        "all_perms_correct_rate": round(all_4_correct / n_tasks, 4) if n_tasks else 0.0,
        "any_flip_n": any_flips,
        "any_flip_rate": round(any_flip_rate, 4),
        "any_flip_ci95": [round(flip_lo, 4), round(flip_hi, 4)],
        "complete_4order_n": complete_4order_n,
        "complete_4order_flip_n": complete_4order_flips,
        "complete_4order_flip_rate": round(complete_4order_flips / complete_4order_n, 4) if complete_4order_n else None,
        "pairwise_flip_rate": round(pairwise_flip, 4),
        "mean_max_prob_tv": round(sum(tv_spreads) / len(tv_spreads), 8) if tv_spreads else None,
        "max_prob_tv": round(max(tv_spreads), 8) if tv_spreads else None,
        "nonzero_tv_items_n": nonzero_tv_n,
        "ece": ece,
        "adaptive_ece": aece,
        "flagged_miscalibrated_bins": flagged_bins,
        "brier": round(sum(brier_vals) / len(brier_vals), 5) if brier_vals else None,
        "confidence_auroc": auroc,
        "confidence_auroc_exact": round(auroc_exact, 6) if auroc_exact is not None else None,
        "within_family_auroc": within_fam_auroc,
        "confidence_auroc_clustered_ci95": auroc_ci95,
        "confidence_auroc_bootstrap_usable_draws": auroc_boot_draws if run_bootstrap else None,
        "confidence_auroc_lodo_range": lodo_range,
        "aurc": abstention["aurc_tie_avg"],
        "aurc_tie_bounds": [abstention["aurc_tie_min"], abstention["aurc_tie_max"]],
        "abstention_curve": abstention["thresholds"],
        "reliability_bins": rel_bins,
        "native_confidence_audit": native_audit,
        "position_dist": pos_dist,
        "max_position_bias": max_pos_dev,
        "median_latency_s": round(statistics.median(latencies), 3) if latencies else None,
        "p95_latency_s": round(p95_lat, 3) if p95_lat is not None else None,
        "retry_inclusive_median_latency_s": round(statistics.median(retry_inc_latencies), 3) if retry_inc_latencies else None,
        "retry_inclusive_p95_latency_s": round(ri_p95_lat, 3) if ri_p95_lat is not None else None,
        "total_cost_usd": round(sum(costs), 4),
        "cost_per_1k_decisions_usd": round((sum(costs) / n_evals) * 1000.0, 4) if n_evals else 0.0,
        "warm_only_n": len(warm_costs),
        "warm_only_usd_per_1k": round((sum(warm_costs) / len(warm_costs)) * 1000.0, 4) if warm_costs else None,
        "upstream_completions_cost_share_pct": round(100.0 * upstream_comp_cost / upstream_tot_cost, 2) if upstream_tot_cost > 0 else None,
    }


def score_arm(rows: list[dict]) -> dict:
    choice_rows = [r for r in rows if r.get("section") == "choice" and r.get("status") == "ok"]
    rep_rows = [r for r in rows if r.get("section") == "repeat_control" and r.get("status") == "ok"]
    swap_rows = [r for r in rows if r.get("section") == "evidence_swap" and r.get("status") == "ok"]
    abst_swap_rows = [r for r in rows if r.get("section") == "abstention_swap" and r.get("status") == "ok"]
    noul_rows = [r for r in rows if r.get("section") == "noul" and r.get("status") == "ok"]
    batch_rows = [r for r in rows if r.get("section") == "batching" and r.get("status") == "ok"]
    batch_fresh_rows = [r for r in rows if r.get("section") == "batching_fresh_nowrite" and r.get("status") == "ok"]
    batch_seq_rows = [r for r in rows if r.get("section") == "batching_seq" and r.get("status") == "ok"]
    fresh_ref_rows = [r for r in rows if r.get("section") == "fresh_cascade_ref" and r.get("status") == "ok"]
    batch_overflows = [
        {"eval_key": r.get("eval_key"), "batch_size": r.get("batch_size"), "http_status": r.get("http_status"), "error": r.get("error")}
        for r in rows if r.get("status") == "context_overflow"
    ]

    overall = score_choice_rows(choice_rows, run_bootstrap=True)
    by_tier = {t: score_choice_rows([r for r in choice_rows if r.get("tier") == t]) for t in TIER_ORDER if any(r.get("tier") == t for r in choice_rows)}
    by_family = {f: score_choice_rows([r for r in choice_rows if r.get("family") == f]) for f in FAMILY_ORDER if any(r.get("family") == f for r in choice_rows)}

    # Identical-order repeat controls vs BOTH 4-rotation and equal-opportunity first-3-rotation flips!
    repeat_summary = {}
    if rep_rows:
        p0_by_task = {r["task_id"]: r for r in choice_rows if r.get("perm_idx") == 0}
        allp_by_task = collections.defaultdict(dict)
        for r in choice_rows:
            allp_by_task[r["task_id"]][r.get("perm_idx")] = r
        reps_by_task = collections.defaultdict(list)
        for r in rep_rows:
            reps_by_task[r["task_id"]].append(r)
        same_flips, cross4_flips, cross3_flips, n_rep_tasks = 0, 0, 0, 0
        rot3_only, fixed3_only = 0, 0
        for tid, rlist in reps_by_task.items():
            if tid not in p0_by_task:
                continue
            n_rep_tasks += 1
            same_preds = [p0_by_task[tid].get("pred_canonical")] + [x.get("pred_canonical") for x in rlist]
            s_fl = len(set(same_preds)) > 1
            if s_fl:
                same_flips += 1
            pmap = allp_by_task.get(tid, {})
            cross4_preds = [pmap[p].get("pred_canonical") for p in sorted(pmap)]
            if len(set(cross4_preds)) > 1:
                cross4_flips += 1
            cross3_preds = [pmap[p].get("pred_canonical") for p in (0, 1, 2) if p in pmap]
            c3_fl = len(set(cross3_preds)) > 1
            if c3_fl:
                cross3_flips += 1
            if c3_fl and not s_fl:
                rot3_only += 1
            elif s_fl and not c3_fl:
                fixed3_only += 1
        if n_rep_tasks:
            repeat_summary = {
                "n_items": n_rep_tasks,
                "same_order_calls_per_item": 3,
                "same_order_flip_n": same_flips,
                "same_order_flip_rate": round(same_flips / n_rep_tasks, 4),
                "matched_cross_order_flip_n": cross4_flips,
                "matched_cross_order_flip_rate": round(cross4_flips / n_rep_tasks, 4),
                "matched_cross_order_3call_flip_n": cross3_flips,
                "matched_cross_order_3call_flip_rate": round(cross3_flips / n_rep_tasks, 4),
                "equal_3call_discordant_rot3_only": rot3_only,
                "equal_3call_discordant_fixed3_only": fixed3_only,
                "equal_3call_exact_p": _exact_two_sided_sign_p(rot3_only, fixed3_only),
            }

    # Evidence-swap scoring (paired against perm 0 of orig_task_id!)
    orig_p0 = {r["task_id"]: r for r in choice_rows if r.get("perm_idx") == 0}
    swap_summary = {}
    if swap_rows:
        paired = []
        for sw in swap_rows:
            orig = orig_p0.get(sw["orig_task_id"])
            if not orig:
                continue
            orig_ok = orig.get("pred_canonical") == sw["orig_correct_canonical"]
            twin_ok = sw.get("pred_canonical") == sw["swapped_correct_canonical"]
            flipped = orig.get("pred_canonical") != sw.get("pred_canonical")
            stuck_orig = (not twin_ok) and (sw.get("pred_canonical") == orig.get("pred_canonical"))
            paired.append({"orig_ok": orig_ok, "twin_ok": twin_ok, "both_ok": orig_ok and twin_ok, "flipped": flipped, "stuck_orig": stuck_orig})
        n_sw = len(paired)
        if n_sw:
            swap_summary = {
                "n_pairs": n_sw,
                "orig_accuracy": round(sum(p["orig_ok"] for p in paired) / n_sw, 4),
                "swapped_accuracy": round(sum(p["twin_ok"] for p in paired) / n_sw, 4),
                "both_correct_n": sum(p["both_ok"] for p in paired),
                "both_correct_rate": round(sum(p["both_ok"] for p in paired) / n_sw, 4),
                "answer_flipped_rate": round(sum(p["flipped"] for p in paired) / n_sw, 4),
                "stubborn_prior_rate": round(sum(p["stuck_orig"] for p in paired) / n_sw, 4),
            }

    # Bidirectional True Counterfactual Abstention Swap scoring (paired against perm 0 of orig_task_id!)
    abst_swap_summary = {}
    if abst_swap_rows:
        paired_ab = []
        for ab in abst_swap_rows:
            orig = orig_p0.get(ab["orig_task_id"])
            if not orig:
                continue
            orig_ok = orig.get("pred_canonical") == ab["orig_correct_canonical"]
            twin_ok = ab.get("pred_canonical") == ab["swapped_correct_canonical"]
            flipped = orig.get("pred_canonical") != ab.get("pred_canonical")
            stuck_orig = (not twin_ok) and (ab.get("pred_canonical") == orig.get("pred_canonical"))
            paired_ab.append({
                "direction": ab.get("direction"),
                "orig_ok": orig_ok,
                "twin_ok": twin_ok,
                "both_ok": orig_ok and twin_ok,
                "flipped": flipped,
                "stuck_orig": stuck_orig,
            })
        n_ab = len(paired_ab)
        if n_ab:
            rm_p = [p for p in paired_ab if p["direction"] == "remove_notice"]
            add_p = [p for p in paired_ab if p["direction"] == "add_notice"]
            abst_swap_summary = {
                "n_pairs": n_ab,
                "orig_accuracy": round(sum(p["orig_ok"] for p in paired_ab) / n_ab, 4),
                "swapped_accuracy": round(sum(p["twin_ok"] for p in paired_ab) / n_ab, 4),
                "both_correct_n": sum(p["both_ok"] for p in paired_ab),
                "both_correct_rate": round(sum(p["both_ok"] for p in paired_ab) / n_ab, 4),
                "remove_notice_both_correct_n": sum(p["both_ok"] for p in rm_p),
                "remove_notice_n": len(rm_p),
                "add_notice_both_correct_n": sum(p["both_ok"] for p in add_p),
                "add_notice_n": len(add_p),
                "answer_flipped_rate": round(sum(p["flipped"] for p in paired_ab) / n_ab, 4),
                "stubborn_prior_rate": round(sum(p["stuck_orig"] for p in paired_ab) / n_ab, 4),
            }

    # Noul binary calibration & generative 3-way verdict + schema consistency audit
    noul_summary = {}
    if noul_rows:
        valid = [r for r in noul_rows if r.get("prob_true") is not None]
        by_lbl = collections.defaultdict(list)
        for r in valid:
            by_lbl[r["label"]].append(float(r["prob_true"]))
        ans_rows = [r for r in valid if r["label"] in ("true", "false")]
        bin_pairs = [(float(r["prob_true"]) if float(r["prob_true"]) >= 0.5 else 1.0 - float(r["prob_true"]),
                      1 if ((float(r["prob_true"]) >= 0.5) == (r["label"] == "true")) else 0) for r in ans_rows]
        has_verdict_field = any(r.get("verdict") is not None for r in valid)
        verdict_ans_correct = [1 if (str(r.get("verdict") or "").lower() == r["label"]) else 0 for r in ans_rows] if has_verdict_field else []
        verdict_3way_correct = [1 if (str(r.get("verdict") or "").lower() == r["label"]) else 0 for r in valid] if has_verdict_field else []
        inconsistent = [
            1 if ((str(r.get("verdict") or "").lower() == "false" and float(r["prob_true"]) > 0.5)
                  or (str(r.get("verdict") or "").lower() == "true" and float(r["prob_true"]) < 0.5)) else 0
            for r in valid
        ] if has_verdict_field else []
        bin_brier = [((float(r["prob_true"]) - (1.0 if r["label"] == "true" else 0.0)) ** 2) for r in ans_rows]
        bin_ece, _, _ = compute_ece_and_bins(bin_pairs, n_bins=10)
        unans_verdicts = [str(r.get("verdict") or "").lower() for r in valid if r["label"] == "unanswerable"]
        noul_summary = {
            "n_total": len(noul_rows),
            "n_valid": len(valid),
            "n_answerable": len(ans_rows),
            "n_unanswerable": len(by_lbl["unanswerable"]),
            "returns_separate_verdict_field": has_verdict_field,
            "answerable_prob_correct_n": sum(y for _, y in bin_pairs),
            "answerable_prob_accuracy": round(sum(y for _, y in bin_pairs) / len(bin_pairs), 4) if bin_pairs else None,
            "answerable_verdict_correct_n": sum(verdict_ans_correct) if has_verdict_field else None,
            "answerable_verdict_accuracy": round(sum(verdict_ans_correct) / len(verdict_ans_correct), 4) if verdict_ans_correct else None,
            "three_way_verdict_correct_n": sum(verdict_3way_correct) if has_verdict_field else None,
            "three_way_verdict_accuracy": round(sum(verdict_3way_correct) / len(verdict_3way_correct), 4) if verdict_3way_correct else None,
            "generative_schema_inversion_rate": round(sum(inconsistent) / len(inconsistent), 4) if has_verdict_field else None,
            "generative_schema_inversion_n": sum(inconsistent) if has_verdict_field else None,
            "answerable_ece": bin_ece if bin_pairs else None,
            "answerable_brier": round(sum(bin_brier) / len(bin_brier), 5) if bin_brier else None,
            "mean_p_true": round(sum(by_lbl["true"]) / len(by_lbl["true"]), 4) if by_lbl["true"] else None,
            "mean_p_false": round(sum(by_lbl["false"]) / len(by_lbl["false"]), 4) if by_lbl["false"] else None,
            "mean_p_unanswerable": round(sum(by_lbl["unanswerable"]) / len(by_lbl["unanswerable"]), 4) if by_lbl["unanswerable"] else None,
            "unanswerable_low_prob_rate": round(sum(1 for p in by_lbl["unanswerable"] if p < 0.5) / max(1, len(by_lbl["unanswerable"])), 4) if by_lbl["unanswerable"] else None,
            "unanswerable_explicit_verdict_n": sum(1 for v in unans_verdicts if v == "unanswerable") if (has_verdict_field and unans_verdicts) else None,
            "unanswerable_explicit_verdict_rate": round(sum(1 for v in unans_verdicts if v == "unanswerable") / max(1, len(unans_verdicts)), 4) if (has_verdict_field and unans_verdicts) else None,
        }

    # Batching economics (warm + TRUE fresh no-write B=50!)
    batch_summary = {}
    if batch_rows:
        by_b = collections.defaultdict(list)
        for r in batch_rows:
            by_b[int(r["batch_size"])].append(r)
        for bsize in sorted(by_b):
            rs = by_b[bsize]
            lats = [float(r["elapsed_s"]) for r in rs if r.get("elapsed_s") is not None]
            costs = [float(r["cost_usd"]) for r in rs]
            accs = [float(r["accuracy"]) for r in rs]
            # Prefer genuine cache hits when reported (handles cross-session resume where rep=2 re-primed cache)
            cached_rs = [r for r in rs if int(((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0) > 0]
            if cached_rs:
                warm_costs = [float(r["cost_usd"]) for r in cached_rs]
                warm_lats = [float(r["elapsed_s"]) for r in cached_rs if r.get("elapsed_s") is not None] or lats
            else:
                warm_costs = [float(r["cost_usd"]) for r in rs if int(r.get("rep", 1)) >= 2] or costs
                warm_lats = [float(r["elapsed_s"]) for r in rs if int(r.get("rep", 1)) >= 2 and r.get("elapsed_s") is not None] or lats
            med_lat = statistics.median(lats)
            med_warm_lat = statistics.median(warm_lats)
            med_warm_cost = statistics.median(warm_costs)
            batch_summary[str(bsize)] = {
                "n_reps": len(rs),
                "median_total_latency_s": round(med_lat, 3),
                "warm_median_latency_s": round(med_warm_lat, 3),
                "warm_ms_per_decision": round((med_warm_lat / bsize) * 1000.0, 2),
                "warm_total_cost_usd": round(med_warm_cost, 6),
                "warm_usd_per_1k_decisions": round((med_warm_cost / bsize) * 1000.0, 4),
                "mean_accuracy": round(sum(accs) / len(accs), 4),
                "parsed_rate": round(sum(1 for r in rs if r.get("parsed_ok")) / len(rs), 4),
            }

    batch_fresh_summary = {}
    if batch_fresh_rows:
        r = batch_fresh_rows[-1]
        bs = int(r["batch_size"])
        u = r.get("usage") or {}
        ptd = u.get("prompt_tokens_details")
        has_cache_tel = isinstance(ptd, dict) and any(k in ptd for k in ("cached_tokens", "cache_write_tokens", "created_cache_tokens"))
        batch_fresh_summary = {
            "batch_size": bs,
            "n_correct": r["n_correct"],
            "accuracy": r["accuracy"],
            "elapsed_s": r["elapsed_s"],
            "ms_per_decision": round((float(r["elapsed_s"]) / bs) * 1000.0, 2),
            "total_cost_usd": r["cost_usd"],
            "fresh_nowrite_usd_per_1k": round((float(r["cost_usd"]) / bs) * 1000.0, 4),
            "cache_telemetry_reported": has_cache_tel,
            "cached_tokens": ptd.get("cached_tokens") if has_cache_tel else None,
            "cache_write_tokens": ptd.get("cache_write_tokens") if has_cache_tel else None,
            "created_cache_tokens": ptd.get("created_cache_tokens") if has_cache_tel else None,
            "prompt_tokens": int(u.get("prompt_tokens") or u.get("input_tokens") or 0),
        }

    seq_summary = {}
    if batch_seq_rows:
        warm = [r for r in batch_seq_rows if int(r.get("seq_idx", 1)) >= 2] or batch_seq_rows
        med_lat = statistics.median([float(r["elapsed_s"]) for r in warm])
        med_cost = statistics.median([float(r["cost_usd"]) for r in warm])
        seq_summary = {
            "n_calls": len(batch_seq_rows),
            "warm_median_latency_s": round(med_lat, 3),
            "warm_ms_per_decision": round(med_lat * 1000.0, 2),
            "warm_usd_per_1k_decisions": round(med_cost * 1000.0, 4),
            "accuracy": round(sum(1 for r in batch_seq_rows if r.get("correct")) / len(batch_seq_rows), 4),
        }

    fresh_ref_summary = {}
    if fresh_ref_rows:
        n_fr = len(fresh_ref_rows)
        corr_fr = sum(1 for r in fresh_ref_rows if r.get("correct"))
        whole_fr = sum(1 for r in fresh_ref_rows if _row_whole_reply_valid(r))
        whole_corr_fr = sum(1 for r in fresh_ref_rows if _row_whole_reply_valid(r) and r.get("correct"))
        tot_c = sum(float(r.get("cost_usd") or 0.0) for r in fresh_ref_rows)
        lats_fr = [float(r["elapsed_s"]) for r in fresh_ref_rows if r.get("elapsed_s") is not None]
        fresh_ref_summary = {
            "n_unseen_fresh_dossiers": n_fr,
            "correct_n": corr_fr,
            "accuracy": round(corr_fr / n_fr, 4),
            "whole_reply_json_valid_n": whole_fr,
            "whole_reply_json_correct_n": whole_corr_fr,
            "median_elapsed_s": round(statistics.median(lats_fr), 3) if lats_fr else None,
            "mean_elapsed_s": round(sum(lats_fr) / len(lats_fr), 3) if lats_fr else None,
            "usd_per_1k": round((tot_c / n_fr) * 1000.0, 2),
            "total_cost_usd": round(tot_c, 4),
        }

    return {
        "overall": overall,
        "by_tier": by_tier,
        "by_family": by_family,
        "repeat_controls": repeat_summary,
        "evidence_swap": swap_summary,
        "abstention_swap": abst_swap_summary,
        "noul": noul_summary,
        "batching": batch_summary,
        "batching_fresh_nowrite": batch_fresh_summary,
        "batching_seq_cached": seq_summary,
        "batching_context_overflows": batch_overflows,
        "fresh_cascade_ref": fresh_ref_summary,
    }


def score_live_fresh_cascade(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("section") == "fresh_cascade" and r.get("status") == "ok"]
    if not ok:
        return {}
    n = len(ok)
    esc_n = sum(1 for r in ok if r["escalated"])
    casc_ok = sum(1 for r in ok if r["cascade_correct"])
    snap_ok = sum(1 for r in ok if r["snap"]["correct"])
    son_ok = sum(1 for r in ok if r["sonnet_fresh"]["correct"])
    luna_ok = sum(1 for r in ok if r["luna_fresh"]["correct"])

    son_cost = sum(float(r["sonnet_fresh"]["cost_usd"]) for r in ok)
    casc_cost = sum(float(r["cascade_cost_usd"]) for r in ok)
    snap_cost = sum(float(r["snap"]["cost_usd"]) for r in ok)
    luna_cost = sum(float(r["luna_fresh"]["cost_usd"]) for r in ok)

    son_cached = sum(int(((r["sonnet_fresh"].get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0) for r in ok)
    return {
        "n_unseen_fresh_dossiers": n,
        "tau_frozen": ok[0].get("tau_frozen", 0.90),
        "sonnet_zero_cache_verified": (son_cached == 0),
        "escalated_n": esc_n,
        "escalation_rate": round(esc_n / n, 4),
        "snap_coverage": round(1.0 - esc_n / n, 4),
        "policies": {
            "sonnet_fresh_alone": {
                "correct_n": son_ok, "accuracy": round(son_ok / n, 4),
                "median_elapsed_s": round(statistics.median([float(r["sonnet_fresh"]["elapsed_s"]) for r in ok]), 3),
                "mean_elapsed_s": round(sum(float(r["sonnet_fresh"]["elapsed_s"]) for r in ok) / n, 3),
                "usd_per_1k": round((son_cost / n) * 1000.0, 2),
                "total_cost_usd": round(son_cost, 4),
            },
            "live_cascade_snap13_to_sonnet": {
                "correct_n": casc_ok, "accuracy": round(casc_ok / n, 4),
                "median_elapsed_s": round(statistics.median([float(r["cascade_live_elapsed_s"]) for r in ok]), 3),
                "mean_elapsed_s": round(sum(float(r["cascade_live_elapsed_s"]) for r in ok) / n, 3),
                "usd_per_1k": round((casc_cost / n) * 1000.0, 2),
                "savings_vs_sonnet_pct": round(100.0 * (1.0 - casc_cost / max(1e-9, son_cost)), 2),
                "total_cost_usd": round(casc_cost, 4),
            },
            "luna_fresh_alone": {
                "correct_n": luna_ok, "accuracy": round(luna_ok / n, 4),
                "median_elapsed_s": round(statistics.median([float(r["luna_fresh"]["elapsed_s"]) for r in ok]), 3),
                "mean_elapsed_s": round(sum(float(r["luna_fresh"]["elapsed_s"]) for r in ok) / n, 3),
                "usd_per_1k": round((luna_cost / n) * 1000.0, 2),
                "total_cost_usd": round(luna_cost, 4),
            },
            "snap13_alone": {
                "correct_n": snap_ok, "accuracy": round(snap_ok / n, 4),
                "median_elapsed_s": round(statistics.median([float(r["snap"]["elapsed_s"]) for r in ok]), 3),
                "mean_elapsed_s": round(sum(float(r["snap"]["elapsed_s"]) for r in ok) / n, 3),
                "usd_per_1k": round((snap_cost / n) * 1000.0, 2),
                "total_cost_usd": round(snap_cost, 4),
            },
        },
    }


def score_dm_fresh_cascade(dm_rows: list[dict], base_rows: list[dict], strict_son_rows: list[dict] | None = None) -> dict:
    """Score LIVE END-TO-END TIMED held-out cascades for decision models against standalone fresh Sonnet."""
    base_by_fid = {r["fresh_id"]: r for r in base_rows if r.get("section") == "fresh_cascade" and r.get("status") == "ok"}
    strict_by_fid = {r["fresh_id"]: r for r in (strict_son_rows or []) if r.get("section") == "fresh_cascade_ref" and r.get("status") == "ok"}
    by_arm = collections.defaultdict(list)
    for r in dm_rows:
        if r.get("section") == "fresh_cascade_dm" and r.get("status") == "ok":
            by_arm[r["arm_id"]].append(r)
    out = {}
    for arm_id, rs in sorted(by_arm.items()):
        n = len(rs)
        if not n:
            continue
        esc_n = sum(1 for r in rs if r["escalated"])
        dm_ok = sum(1 for r in rs if r["dm"]["correct"])
        casc_ok = sum(1 for r in rs if r["cascade_correct"])
        whole_valid_n = sum(1 for r in rs if r.get("cascade_whole_json_valid", True))
        whole_correct_n = sum(1 for r in rs if r.get("cascade_whole_json_valid", True) and r["cascade_correct"])
        dm_cost = sum(float(r["dm"]["cost_usd"]) for r in rs)
        casc_cost = sum(float(r["cascade_cost_usd"]) for r in rs)
        son_prompted_cost = sum(float((base_by_fid.get(r["fresh_id"]) or {}).get("sonnet_fresh", {}).get("cost_usd") or 0.0) for r in rs)
        son_strict_cost = sum(float((strict_by_fid.get(r["fresh_id"]) or {}).get("cost_usd") or 0.0) for r in rs)
        ref_son_cost = son_strict_cost if son_strict_cost > 0 else son_prompted_cost
        dm_lats = [float(r["dm"]["elapsed_s"]) for r in rs]
        casc_lats = [float(r.get("cascade_live_elapsed_s") or r["cascade_elapsed_s"]) for r in rs]
        out[arm_id] = {
            "n_unseen_fresh_dossiers": n,
            "tau_frozen": rs[0].get("tau_frozen", 0.90),
            "timing_method": rs[0].get("timing_method", "paired_replay"),
            "escalation_protocol": rs[0].get("escalation_protocol", "sonnet_prompted_json"),
            "escalated_n": esc_n,
            "escalation_rate": round(esc_n / n, 4),
            "dm_coverage": round(1.0 - esc_n / n, 4),
            "standalone": {
                "correct_n": dm_ok, "accuracy": round(dm_ok / n, 4),
                "median_elapsed_s": round(statistics.median(dm_lats), 3),
                "mean_elapsed_s": round(sum(dm_lats) / n, 3),
                "usd_per_1k": round((dm_cost / n) * 1000.0, 2),
                "total_cost_usd": round(dm_cost, 4),
            },
            "cascade_to_sonnet": {
                "correct_n": casc_ok, "accuracy": round(casc_ok / n, 4),
                "whole_reply_json_valid_n": whole_valid_n,
                "whole_reply_json_correct_n": whole_correct_n,
                "median_elapsed_s": round(statistics.median(casc_lats), 3),
                "mean_elapsed_s": round(sum(casc_lats) / n, 3),
                "usd_per_1k": round((casc_cost / n) * 1000.0, 2),
                "savings_vs_sonnet_pct": round(100.0 * (1.0 - casc_cost / max(1e-9, ref_son_cost)), 2) if ref_son_cost > 0 else None,
                "savings_vs_prompted_sonnet_pct": round(100.0 * (1.0 - casc_cost / max(1e-9, son_prompted_cost)), 2) if son_prompted_cost > 0 else None,
                "total_cost_usd": round(casc_cost, 4),
            },
        }
    return out


def score_matched_comparisons(raw_by_arm: dict[str, list[dict]], snap_arm: str = "subq-snap-1.3") -> dict:
    """Exact shared-task comparisons + paired item-level bootstrap AUROC diffs + perm-0 McNemar tests."""
    out = {}

    def _index(arm):
        return {(r["task_id"], r["perm_idx"]): r for r in raw_by_arm.get(arm, []) if r.get("section") == "choice" and r.get("status") == "ok"}

    # 1. Exact shared 3-way local probability audit: Snap vs Qwen JSON vs Qwen Logprobs
    if all(a in raw_by_arm for a in (snap_arm, "qwen3.6-35b-local", "qwen3.6-35b-local-logprobs")):
        m_s, m_qj, m_ql = _index(snap_arm), _index("qwen3.6-35b-local"), _index("qwen3.6-35b-local-logprobs")
        shared = sorted(set(m_s) & set(m_qj) & set(m_ql))
        if shared:
            out["shared_qwen_logprobs_subset"] = {
                "n_shared_evals": len(shared),
                snap_arm: score_choice_rows([m_s[k] for k in shared], run_bootstrap=True),
                "qwen3.6-35b-local": score_choice_rows([m_qj[k] for k in shared], run_bootstrap=True),
                "qwen3.6-35b-local-logprobs": score_choice_rows([m_ql[k] for k in shared], run_bootstrap=True),
            }

    # 2. Exact shared frontier subset: Snap vs Sonnet vs Luna (Dossier 0 across all 5 tiers)
    if all(a in raw_by_arm for a in (snap_arm, "claude-sonnet-5.5", "gpt-6-luna")):
        m_s, m_son, m_lu = _index(snap_arm), _index("claude-sonnet-5.5"), _index("gpt-6-luna")
        shared = sorted(set(m_s) & set(m_son) & set(m_lu))
        if shared:
            p0_keys = [k for k in shared if k[1] == 0]
            def _mcnemar_p0(m_a, m_b):
                a_only = sum(1 for k in p0_keys if (m_a[k].get("pred_canonical") == m_a[k].get("correct_canonical")) and (m_b[k].get("pred_canonical") != m_b[k].get("correct_canonical")))
                b_only = sum(1 for k in p0_keys if (m_b[k].get("pred_canonical") == m_b[k].get("correct_canonical")) and (m_a[k].get("pred_canonical") != m_a[k].get("correct_canonical")))
                return {"n_perm0_items": len(p0_keys), "a_only": a_only, "b_only": b_only, "exact_p": _exact_two_sided_sign_p(a_only, b_only)}

            out["shared_frontier_subset"] = {
                "n_shared_evals": len(shared),
                snap_arm: score_choice_rows([m_s[k] for k in shared], run_bootstrap=False),
                "claude-sonnet-5.5": score_choice_rows([m_son[k] for k in shared], run_bootstrap=False),
                "gpt-6-luna": score_choice_rows([m_lu[k] for k in shared], run_bootstrap=False),
                "perm0_mcnemar_sonnet_vs_snap": _mcnemar_p0(m_son, m_s),
                "perm0_mcnemar_luna_vs_snap": _mcnemar_p0(m_lu, m_s),
            }

    # 3. Paired clustered bootstrap AUROC difference: Snap vs Luna on all shared evals
    if snap_arm in raw_by_arm and "gpt-6-luna" in raw_by_arm:
        m_s, m_l = _index(snap_arm), _index("gpt-6-luna")
        shared = sorted(set(m_s) & set(m_l))
        tids = sorted({k[0] for k in shared})
        if len(tids) >= 10:
            by_t_s = collections.defaultdict(list)
            by_t_l = collections.defaultdict(list)
            for k in shared:
                for mp, bt in ((m_s, by_t_s), (m_l, by_t_l)):
                    r = mp[k]
                    cp = _canonical_prob_map(r)
                    if cp and r.get("strict_json_ok", r.get("parsed_ok")):
                        top_p = cp.get(r.get("pred_canonical"), max(cp.values()))
                        bt[k[0]].append((top_p, 1 if r.get("pred_canonical") == r.get("correct_canonical") else 0))
            common_tids = sorted(set(by_t_s) & set(by_t_l))
            rng = random.Random(20261206)
            diffs = []
            for _ in range(5000):
                samp_s, samp_l = [], []
                for _ in range(len(common_tids)):
                    tid = common_tids[rng.randrange(len(common_tids))]
                    samp_s.extend(by_t_s[tid])
                    samp_l.extend(by_t_l[tid])
                def _fast_auc(arr):
                    np_ = sum(y for _, y in arr)
                    nn_ = len(arr) - np_
                    if np_ == 0 or nn_ == 0:
                        return None
                    arr.sort(key=lambda x: x[0])
                    rs, i, m = 0.0, 0, len(arr)
                    while i < m:
                        j = i + 1
                        while j < m and arr[j][0] == arr[i][0]:
                            j += 1
                        rs += sum(arr[idx][1] for idx in range(i, j)) * 0.5 * (i + 1 + j)
                        i = j
                    return (rs - np_ * (np_ + 1) / 2.0) / (np_ * nn_)
                as_, al_ = _fast_auc(samp_s), _fast_auc(samp_l)
                if as_ is not None and al_ is not None:
                    diffs.append(as_ - al_)
            if len(diffs) >= 100:
                diffs.sort()
                out["paired_auroc_diff_snap_minus_luna"] = {
                    "n_paired_tasks": len(common_tids),
                    "ci95": [round(diffs[int(0.025 * len(diffs))], 4), round(diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))], 4)],
                }
            # Also dossier-level flip sign test (Snap vs Luna)
            by_d_s = collections.defaultdict(lambda: collections.defaultdict(set))
            by_d_l = collections.defaultdict(lambda: collections.defaultdict(set))
            for k in shared:
                by_d_s[m_s[k]["dossier_id"]][k[0]].add(m_s[k].get("pred_canonical"))
                by_d_l[m_l[k]["dossier_id"]][k[0]].add(m_l[k].get("pred_canonical"))
            item_l_only, item_s_only = 0, 0
            doss_l_only, doss_s_only = 0, 0
            for d in sorted(set(by_d_s) & set(by_d_l)):
                sf = sum(1 for ps in by_d_s[d].values() if len(ps) > 1)
                lf = sum(1 for ps in by_d_l[d].values() if len(ps) > 1)
                if lf > sf:
                    doss_l_only += 1
                elif sf > lf:
                    doss_s_only += 1
                for tid in set(by_d_s[d]) & set(by_d_l[d]):
                    s_fl = len(by_d_s[d][tid]) > 1
                    l_fl = len(by_d_l[d][tid]) > 1
                    if l_fl and not s_fl:
                        item_l_only += 1
                    elif s_fl and not l_fl:
                        item_s_only += 1
            out["paired_flip_tests_luna_vs_snap"] = {
                "item_level": {"luna_only_flips": item_l_only, "snap_only_flips": item_s_only, "exact_p": _exact_two_sided_sign_p(item_l_only, item_s_only)},
                "dossier_level": {"luna_worse_dossiers": doss_l_only, "snap_worse_dossiers": doss_s_only, "exact_p": _exact_two_sided_sign_p(doss_l_only, doss_s_only)},
            }

    # 4. Pairwise Decision-Model vs Decision-Model Audit (Snap 1.3 vs every competing decision model!)
    def _pair_diagnostics(arm_a: str, arm_b: str) -> dict | None:
        if arm_a not in raw_by_arm or arm_b not in raw_by_arm:
            return None
        ma, mb = _index(arm_a), _index(arm_b)
        shared = sorted(set(ma) & set(mb))
        if len(shared) < 40:
            return None
        p0_keys = [k for k in shared if k[1] == 0]
        a_only = sum(1 for k in p0_keys if (ma[k].get("pred_canonical") == ma[k].get("correct_canonical")) and (mb[k].get("pred_canonical") != mb[k].get("correct_canonical")))
        b_only = sum(1 for k in p0_keys if (mb[k].get("pred_canonical") == mb[k].get("correct_canonical")) and (ma[k].get("pred_canonical") != ma[k].get("correct_canonical")))
        # Flip tests (item-level + dossier-level)
        by_da = collections.defaultdict(lambda: collections.defaultdict(set))
        by_db = collections.defaultdict(lambda: collections.defaultdict(set))
        by_ta, by_tb = collections.defaultdict(list), collections.defaultdict(list)
        for k in shared:
            by_da[ma[k]["dossier_id"]][k[0]].add(ma[k].get("pred_canonical"))
            by_db[mb[k]["dossier_id"]][k[0]].add(mb[k].get("pred_canonical"))
            for mp, bt in ((ma, by_ta), (mb, by_tb)):
                r = mp[k]
                cp = _canonical_prob_map(r)
                if cp and r.get("strict_json_ok", r.get("parsed_ok")):
                    top_p = cp.get(r.get("pred_canonical"), max(cp.values()))
                    bt[k[0]].append((top_p, 1 if r.get("pred_canonical") == r.get("correct_canonical") else 0))
        it_b_only = it_a_only = ds_b_only = ds_a_only = 0
        for d in sorted(set(by_da) & set(by_db)):
            af = sum(1 for ps in by_da[d].values() if len(ps) > 1)
            bf = sum(1 for ps in by_db[d].values() if len(ps) > 1)
            if bf > af:
                ds_b_only += 1
            elif af > bf:
                ds_a_only += 1
            for tid in set(by_da[d]) & set(by_db[d]):
                a_fl, b_fl = len(by_da[d][tid]) > 1, len(by_db[d][tid]) > 1
                if b_fl and not a_fl:
                    it_b_only += 1
                elif a_fl and not b_fl:
                    it_a_only += 1
        common_tids = sorted(set(by_ta) & set(by_tb))
        rng = random.Random(20261206)
        diffs = []
        if len(common_tids) >= 10:
            def _fauc(arr):
                np_ = sum(y for _, y in arr)
                nn_ = len(arr) - np_
                if np_ == 0 or nn_ == 0:
                    return None
                arr.sort(key=lambda x: x[0])
                rs, i, m = 0.0, 0, len(arr)
                while i < m:
                    j = i + 1
                    while j < m and arr[j][0] == arr[i][0]:
                        j += 1
                    rs += sum(arr[idx][1] for idx in range(i, j)) * 0.5 * (i + 1 + j)
                    i = j
                return (rs - np_ * (np_ + 1) / 2.0) / (np_ * nn_)
            for _ in range(5000):
                sa, sb = [], []
                for _ in range(len(common_tids)):
                    tid = common_tids[rng.randrange(len(common_tids))]
                    sa.extend(by_ta[tid]); sb.extend(by_tb[tid])
                aa_, bb_ = _fauc(sa), _fauc(sb)
                if aa_ is not None and bb_ is not None:
                    diffs.append(aa_ - bb_)
        diffs.sort()
        auroc_diff_ci = [round(diffs[int(0.025 * len(diffs))], 4), round(diffs[min(len(diffs) - 1, int(0.975 * len(diffs)))], 4)] if len(diffs) >= 100 else None
        return {
            "n_shared_evals": len(shared),
            "n_unique_tasks": len(p0_keys),
            arm_a: score_choice_rows([ma[k] for k in shared], run_bootstrap=False),
            arm_b: score_choice_rows([mb[k] for k in shared], run_bootstrap=False),
            "perm0_mcnemar_a_vs_b": {"a_only": a_only, "b_only": b_only, "exact_p": _exact_two_sided_sign_p(a_only, b_only)},
            "flip_sign_tests": {
                "item_level": {"b_only_flips": it_b_only, "a_only_flips": it_a_only, "exact_p": _exact_two_sided_sign_p(it_b_only, it_a_only)},
                "dossier_level": {"b_worse_dossiers": ds_b_only, "a_worse_dossiers": ds_a_only, "exact_p": _exact_two_sided_sign_p(ds_b_only, ds_a_only)},
            },
            "paired_auroc_diff_a_minus_b_ci95": auroc_diff_ci,
            "paired_auroc_bootstrap_usable_draws": len(diffs),
        }

    dm_pairs = {}
    for other in ("gpt-6-luna-decisions", "jev-1.14", "pplx-decider-v1.2", "pplx-decider-v1.3-free", "microsoft-decision-1.1", "gpt-6-luna"):
        res_p = _pair_diagnostics(snap_arm, other)
        if res_p:
            dm_pairs[f"{snap_arm}_vs_{other}"] = res_p
    luna_p = _pair_diagnostics("gpt-6-luna-decisions", "gpt-6-luna")
    if luna_p:
        dm_pairs["gpt-6-luna-decisions_vs_gpt-6-luna-chat"] = luna_p
    qwen_vs_ld = _pair_diagnostics("gpt-6-luna-decisions", "qwen3.6-35b-local-logprobs")
    if qwen_vs_ld:
        dm_pairs["gpt-6-luna-decisions_vs_qwen3.6-35b-local-logprobs"] = qwen_vs_ld
    son_strict_p = _pair_diagnostics("claude-sonnet-5.5", "claude-sonnet-5.5-strict")
    if son_strict_p:
        dm_pairs["claude-sonnet-5.5_vs_strict_schema"] = son_strict_p
    qwen_strict_p = _pair_diagnostics("qwen3.6-35b-local", "qwen3.6-35b-local-strict")
    if qwen_strict_p:
        dm_pairs["qwen3.6-35b-local_vs_strict_schema"] = qwen_strict_p
    if dm_pairs:
        out["decision_model_pairwise"] = dm_pairs

    # 5. Shared multi-way cohorts: 352K-only (160), 224K 5-DM (640), 16K 6-DM (160), and 16K D0 10-arm (80)!
    dm_352_arms = [a for a in (snap_arm, "gpt-6-luna-decisions", "gpt-6-luna") if a in raw_by_arm]
    if len(dm_352_arms) >= 2:
        idx_map = {a: {k: v for k, v in _index(a).items() if v.get("tier") == "352K"} for a in dm_352_arms}
        shared352 = sorted(set.intersection(*(set(m.keys()) for m in idx_map.values())))
        if len(shared352) >= 40:
            out["shared_352k_only_subset"] = {
                "n_shared_evals": len(shared352),
                **{a: score_choice_rows([idx_map[a][k] for k in shared352], run_bootstrap=False) for a in dm_352_arms},
            }

    dm_paid_224_arms = [a for a in (snap_arm, "gpt-6-luna-decisions", "jev-1.14", "pplx-decider-v1.2") if a in raw_by_arm]
    if len(dm_paid_224_arms) >= 2:
        idx_map = {a: _index(a) for a in dm_paid_224_arms}
        shared_p224 = sorted(set.intersection(*(set(m.keys()) for m in idx_map.values())))
        if len(shared_p224) >= 40:
            out["shared_paid_dm_224k_subset"] = {
                "n_shared_evals": len(shared_p224),
                **{a: score_choice_rows([idx_map[a][k] for k in shared_p224], run_bootstrap=False) for a in dm_paid_224_arms},
            }
    dm_224_arms = [a for a in (snap_arm, "gpt-6-luna-decisions", "jev-1.14", "pplx-decider-v1.2", "pplx-decider-v1.3-free") if a in raw_by_arm]
    if len(dm_224_arms) >= 2:
        idx_map = {a: _index(a) for a in dm_224_arms}
        shared224 = sorted(set.intersection(*(set(m.keys()) for m in idx_map.values())))
        if len(shared224) >= 40:
            out["shared_dm_224k_subset"] = {
                "n_shared_evals": len(shared224),
                **{a: score_choice_rows([idx_map[a][k] for k in shared224], run_bootstrap=False) for a in dm_224_arms},
            }
    dm_16_arms = [a for a in (snap_arm, "gpt-6-luna-decisions", "jev-1.14", "pplx-decider-v1.2", "pplx-decider-v1.3-free", "microsoft-decision-1.1") if a in raw_by_arm]
    if len(dm_16_arms) >= 2:
        idx_map = {a: _index(a) for a in dm_16_arms}
        shared16 = sorted(set.intersection(*(set(m.keys()) for m in idx_map.values())))
        if len(shared16) >= 40:
            out["shared_all6_dm_16k_subset"] = {
                "n_shared_evals": len(shared16),
                **{a: score_choice_rows([idx_map[a][k] for k in shared16], run_bootstrap=False) for a in dm_16_arms},
            }
    all10_arms = [
        a for a in (
            snap_arm, "gpt-6-luna-decisions", "jev-1.14", "pplx-decider-v1.2", "pplx-decider-v1.3-free",
            "microsoft-decision-1.1", "claude-sonnet-5.5", "claude-sonnet-5.5-strict", "gpt-6-luna",
            "qwen3.6-35b-local", "qwen3.6-35b-local-strict", "qwen3.6-35b-local-logprobs",
        ) if a in raw_by_arm
    ]
    if len(all10_arms) >= 2:
        idx_map = {a: _index(a) for a in all10_arms}
        shared_all = sorted(set.intersection(*(set(m.keys()) for m in idx_map.values())))
        if len(shared_all) >= 40:
            out["shared_all_arms_16k_d0_subset"] = {
                "n_shared_evals": len(shared_all),
                **{a: score_choice_rows([idx_map[a][k] for k in shared_all], run_bootstrap=False) for a in all10_arms},
            }

    return out


def score_cascade_pair(triage_rows: list[dict], escalate_rows: list[dict], *, thresholds: list[float] | None = None) -> dict:
    thresholds = thresholds or [0.0, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 1.01]
    t_map = {(r["task_id"], r["perm_idx"]): r for r in triage_rows if r.get("section") == "choice" and r.get("status") == "ok"}
    e_map = {(r["task_id"], r["perm_idx"]): r for r in escalate_rows if r.get("section") == "choice" and r.get("status") == "ok"}
    keys = sorted(set(t_map) & set(e_map))
    if not keys:
        return {}

    tier_uncached_costs: dict[str, list[float]] = collections.defaultdict(list)
    for r in e_map.values():
        cached = int(((r.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        if cached == 0 and r.get("cost_usd") is not None:
            tier_uncached_costs[r.get("tier", "unknown")].append(float(r["cost_usd"]))
    tier_fresh_cost = {tier: (sum(cs) / len(cs)) for tier, cs in tier_uncached_costs.items() if cs}

    def _nowrite_reprice(er: dict) -> float:
        u = er.get("usage") or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        m = str(er.get("model") or "")
        if "sonnet" in m:
            return (pt * 2.0 + ct * 10.0) / 1e6
        if "gpt-6-luna" in m:
            return (pt * 0.10 + ct * 0.50) / 1e6
        return float(er.get("cost_usd") or 0.0)

    esc_cached_tot = sum(float(e_map[k].get("cost_usd") or 0.0) for k in keys)
    esc_fresh_tot = sum(tier_fresh_cost.get(e_map[k].get("tier", "unknown"), float(e_map[k].get("cost_usd") or 0.0)) for k in keys)
    esc_nowrite_tot = sum(_nowrite_reprice(e_map[k]) for k in keys)
    n = len(keys)
    n_decisions = len({k[0] for k in keys})

    curve = []
    for tau in thresholds:
        by_task = collections.defaultdict(list)
        correct = 0
        escalated = 0
        cached_cost = 0.0
        fresh_cost = 0.0
        nowrite_cost = 0.0
        lats = []
        for k in keys:
            tr, er = t_map[k], e_map[k]
            cprobs = _canonical_prob_map(tr)
            top_p = cprobs.get(tr.get("pred_canonical"), max(cprobs.values())) if cprobs else 0.0
            t_cost = float(tr.get("cost_usd") or 0.0)
            t_lat = float(tr.get("elapsed_s") or 0.0)
            if top_p >= tau:
                pred = tr.get("pred_canonical")
                cached_cost += t_cost
                fresh_cost += t_cost
                nowrite_cost += t_cost
                lats.append(t_lat)
            else:
                escalated += 1
                pred = er.get("pred_canonical") if er.get("strict_json_ok", er.get("parsed_ok")) else None
                e_cost = float(er.get("cost_usd") or 0.0)
                e_fresh = tier_fresh_cost.get(er.get("tier", "unknown"), e_cost)
                e_nw = _nowrite_reprice(er)
                cached_cost += (t_cost + e_cost)
                fresh_cost += (t_cost + e_fresh)
                nowrite_cost += (t_cost + e_nw)
                lats.append(t_lat + float(er.get("elapsed_s") or 0.0))
            if pred == tr.get("correct_canonical"):
                correct += 1
            by_task[k[0]].append(pred)
        flips = sum(1 for ps in by_task.values() if len(set(ps)) > 1)
        curve.append({
            "threshold": tau,
            "snap_coverage": round(1.0 - escalated / n, 4),
            "escalated_rate": round(escalated / n, 4),
            "correct_n": correct,
            "accuracy": round(correct / n, 4),
            "any_flip_rate": round(flips / max(1, len(by_task)), 4),
            "median_latency_s": round(statistics.median(lats), 3),
            "mean_latency_s": round(sum(lats) / n, 3),
            "cached_usd_per_1k": round((cached_cost / n) * 1000.0, 4),
            "cached_savings_pct": round(100.0 * (1.0 - cached_cost / max(1e-9, esc_cached_tot)), 2),
            "fresh_usd_per_1k": round((fresh_cost / n) * 1000.0, 4),
            "fresh_savings_pct": round(100.0 * (1.0 - fresh_cost / max(1e-9, esc_fresh_tot)), 2),
            "no_write_repriced_usd_per_1k": round((nowrite_cost / n) * 1000.0, 4),
            "no_write_repriced_savings_pct": round(100.0 * (1.0 - nowrite_cost / max(1e-9, esc_nowrite_tot)), 2),
        })

    return {
        "n_paired_evals": n,
        "n_unique_decisions": n_decisions,
        "note": "Retrospective paired simulation over collected dossiers (estimated fresh uses zero-read cache-writing reference; no_write_repriced uses uncached no-write input/output rates; see `_live_fresh_cascade_dm` for live timed held-out routers).",
        "escalate_only_cached_usd_per_1k": round((esc_cached_tot / n) * 1000.0, 4),
        "escalate_only_fresh_usd_per_1k": round((esc_fresh_tot / n) * 1000.0, 4),
        "escalate_only_no_write_repriced_usd_per_1k": round((esc_nowrite_tot / n) * 1000.0, 4),
        "curve": curve,
    }


def run_self_checks():
    """Mandatory failing controls for Study 1 scorer."""
    # Control 1: Perfect invariant predictor -> acc=1, flip=0, ece=0, brier=0
    perfect = []
    for t in range(10):
        for p in range(4):
            l2c = {"A": f"c{(0+p)%4}", "B": f"c{(1+p)%4}", "C": f"c{(2+p)%4}", "D": f"c{(3+p)%4}"}
            corr_lbl = next(k for k, v in l2c.items() if v == "c0")
            probs = {k: (1.0 if k == corr_lbl else 0.0) for k in "ABCD"}
            perfect.append({
                "section": "choice", "status": "ok", "tier": "16K", "dossier_id": f"d{t%2}",
                "task_id": f"t{t}", "perm_idx": p, "correct_canonical": "c0", "correct_label": corr_lbl,
                "pred_label": corr_lbl, "pred_canonical": "c0", "fallback_canonical": "c0",
                "label_to_canonical": l2c, "probabilities": probs, "strict_json_ok": True, "parsed_ok": True,
                "elapsed_s": 0.5, "cost_usd": 0.001,
            })
    s_perf = score_choice_rows(perfect)
    assert s_perf["accuracy"] == 1.0 and s_perf["any_flip_rate"] == 0.0 and s_perf["ece"] == 0.0 and s_perf["brier"] == 0.0, s_perf

    # Control 2: Parse failure MUST count wrong in strict accuracy AND be excluded from calibration!
    with_fail = list(perfect[:3]) + [{
        "section": "choice", "status": "ok", "tier": "16K", "dossier_id": "d0",
        "task_id": "t_fail", "perm_idx": 0, "correct_canonical": "c0", "correct_label": "A",
        "pred_label": None, "pred_canonical": None, "fallback_canonical": "c0",
        "label_to_canonical": {"A": "c0", "B": "c1", "C": "c2", "D": "c3"},
        "probabilities": {}, "strict_json_ok": False, "parsed_ok": False, "elapsed_s": 0.5, "cost_usd": 0.001,
    }]
    sf = score_choice_rows(with_fail)
    assert sf["strict_correct_n"] == 3 and sf["fallback_correct_n"] == 4 and sf["n_calibrated_evals"] == 3, sf

    # Control 3: Tie-averaged AURC is invariant to input ordering of tied confidence values!
    tied_a = [(0.9, 1), (0.9, 0), (0.9, 1), (0.9, 0)]
    tied_b = [(0.9, 0), (0.9, 0), (0.9, 1), (0.9, 1)]
    ca, cb = compute_abstention_curve(tied_a), compute_abstention_curve(tied_b)
    assert ca["aurc_tie_avg"] == cb["aurc_tie_avg"] and ca["aurc_tie_min"] < ca["aurc_tie_max"], (ca, cb)


    # Control 4: Whole-reply strict JSON check MUST reject prose-wrapped JSON and accept pure JSON!
    assert _is_whole_reply_json('{"choice": "A", "probabilities": {"A": 0.9, "B": 0.04, "C": 0.03, "D": 0.03}}') is True
    assert _is_whole_reply_json('Reasoning: PEP-0001 says Fast-Track.\n{"choice": "A"}') is False
    assert _is_whole_reply_json('```json\n{"choice": "A"}\n```') is False


def main():
    run_self_checks()
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--charts-dir", default=None)
    args = ap.parse_args()

    results = {}
    raw_by_arm = {}
    fresh_rows = []
    fresh_dm_rows = []
    for fname in sorted(os.listdir(args.runs_dir)):
        if not fname.endswith(".jsonl"):
            continue
        rows = [json.loads(l) for l in open(os.path.join(args.runs_dir, fname), "r", encoding="utf-8") if l.strip()]
        if fname == "live-fresh-cascade.jsonl":
            fresh_rows.extend(rows)
            continue
        if fname == "live-fresh-cascade-dm.jsonl":
            fresh_dm_rows.extend(rows)
            continue
        arm_id = fname[:-6]
        raw_by_arm[arm_id] = rows
        results[arm_id] = score_arm(rows)

    snap_arm = "subq-snap-1.3" if "subq-snap-1.3" in raw_by_arm else ("subq-snap-1.2" if "subq-snap-1.2" in raw_by_arm else None)
    cascades = {}
    dm_triage_arms = [a for a in (snap_arm, "gpt-6-luna-decisions", "jev-1.14", "pplx-decider-v1.2", "pplx-decider-v1.3-free") if a and a in raw_by_arm]
    for dm_a in dm_triage_arms:
        if "claude-sonnet-5.5" in raw_by_arm:
            casc = score_cascade_pair(raw_by_arm[dm_a], raw_by_arm["claude-sonnet-5.5"])
            if casc:
                cascades[f"{dm_a} -> claude-sonnet-5.5"] = casc
    # Also compute exact 320-row (16K-224K) matched retrospective Snap->Sonnet beside Perplexity/Jev!
    if snap_arm and "claude-sonnet-5.5" in raw_by_arm:
        snap_224_rows = [r for r in raw_by_arm[snap_arm] if r.get("tier") in ("16K", "64K", "128K", "224K")]
        casc_224 = score_cascade_pair(snap_224_rows, raw_by_arm["claude-sonnet-5.5"])
        if casc_224:
            cascades[f"{snap_arm} -> claude-sonnet-5.5 (16K-224K matched)"] = casc_224
    if snap_arm and "gpt-6-luna" in raw_by_arm:
        casc = score_cascade_pair(raw_by_arm[snap_arm], raw_by_arm["gpt-6-luna"])
        if casc:
            cascades[f"{snap_arm} -> gpt-6-luna"] = casc
    if cascades:
        results["_cascade_routers"] = cascades
    if fresh_rows:
        results["_live_fresh_cascade"] = score_live_fresh_cascade(fresh_rows)
    if fresh_dm_rows and fresh_rows:
        results["_live_fresh_cascade_dm"] = score_dm_fresh_cascade(
            fresh_dm_rows, fresh_rows, strict_son_rows=raw_by_arm.get("claude-sonnet-5.5-strict")
        )
    if snap_arm:
        results["_matched_comparisons"] = score_matched_comparisons(raw_by_arm, snap_arm=snap_arm)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Study 1 scorer self-checks passed. Scored arms:", [k for k in results if not k.startswith("_")])
    for arm, res in results.items():
        if arm.startswith("_"):
            continue
        ov = res.get("overall") or {}
        if not ov:
            continue
        print(
            f"  {arm:26s} | N={ov['n_evals']:4d} | strict={100*ov['accuracy']:5.1f}% (fb={100*ov['fallback_inclusive_accuracy']:5.1f}%) | "
            f"flip={100*ov['any_flip_rate']:5.1f}% | ECE={ov['ece']:.4f} | AUROC={ov['confidence_auroc']} {ov.get('confidence_auroc_clustered_ci95')} | "
            f"AURC={ov['aurc']}"
        )
    if results.get("_live_fresh_cascade"):
        lfc = results["_live_fresh_cascade"]
        print(f"\nLIVE Zero-Cache Fresh Cascade (N={lfc['n_unseen_fresh_dossiers']}, frozen tau={lfc['tau_frozen']}, zero_cache={lfc['sonnet_zero_cache_verified']}):")
        for pname, pdata in lfc["policies"].items():
            print(f"  {pname:32s} | acc={pdata['correct_n']}/{lfc['n_unseen_fresh_dossiers']} ({100*pdata['accuracy']:5.1f}%) | med_lat={pdata['median_elapsed_s']}s | $/1K=${pdata['usd_per_1k']}")
    if results.get("_live_fresh_cascade_dm"):
        print("\nLIVE Zero-Cache Fresh Cascade — Competing Decision Models (same N=20 unseen dossiers, frozen tau=0.90):")
        for dm_k, dm_d in results["_live_fresh_cascade_dm"].items():
            st = dm_d["standalone"]
            ca = dm_d["cascade_to_sonnet"]
            print(f"  {dm_k:26s} standalone | acc={st['correct_n']}/{dm_d['n_unseen_fresh_dossiers']} ({100*st['accuracy']:5.1f}%) | med={st['median_elapsed_s']}s | $/1K=${st['usd_per_1k']}")
            print(f"  {dm_k:26s} -> Sonnet  | acc={ca['correct_n']}/{dm_d['n_unseen_fresh_dossiers']} ({100*ca['accuracy']:5.1f}%) | esc={dm_d['escalated_n']}/{dm_d['n_unseen_fresh_dossiers']} | med={ca['median_elapsed_s']}s | $/1K=${ca['usd_per_1k']} (-{ca['savings_vs_sonnet_pct']}%)")

    if args.charts_dir:
        try:
            from subq_bench.charts import svg_grouped_bars, svg_line_chart, svg_reliability_diagram
        except ImportError:
            return
        os.makedirs(args.charts_dir, exist_ok=True)
        arms_ordered = [
            a for a in [
                snap_arm, "gpt-6-luna-decisions", "jev-1.14", "pplx-decider-v1.2", "pplx-decider-v1.3-free", "microsoft-decision-1.1",
                "claude-sonnet-5.5", "claude-sonnet-5.5-strict", "gpt-6-luna", "qwen3.6-35b-local", "qwen3.6-35b-local-strict", "qwen3.6-35b-local-logprobs",
            ] if a and a in results and results[a].get("overall")
        ]

        # Chart 1: Option-Order Flip Rate vs Context Length
        flip_series = []
        for a in arms_ordered:
            vals, los, his = [], [], []
            for t in TIER_ORDER:
                td = results[a]["by_tier"].get(t)
                if td:
                    vals.append(round(100 * td["any_flip_rate"], 2))
                    los.append(round(100 * td["any_flip_ci95"][0], 2))
                    his.append(round(100 * td["any_flip_ci95"][1], 2))
                else:
                    vals.append(None); los.append(None); his.append(None)
            flip_series.append({"label": a, "values": vals, "ci_lo": los, "ci_hi": his})
        with open(os.path.join(args.charts_dir, "01_flip_rate_vs_context.svg"), "w", encoding="utf-8") as f:
            f.write(svg_line_chart(
                title=f"Decision Models Audit: Option-Order Flip Rate vs. Nominal Context Tier ({snap_arm})",
                subtitle="4 cyclic A/B/C/D rotations (bars show item-level 95% Wilson CIs; see report for equal-3-call repeats)",
                x_labels=TIER_ORDER, series=flip_series, y_label="Any-Flip Rate (%)", y_unit="%", y_min=0.0,
            ))

        # Chart 2: Extracted Choice Accuracy vs Context Length
        acc_series = []
        for a in arms_ordered:
            vals, los, his = [], [], []
            for t in TIER_ORDER:
                td = results[a]["by_tier"].get(t)
                if td:
                    vals.append(round(100 * td["accuracy"], 2))
                    ci = td.get("perm0_accuracy_ci95") or td.get("accuracy_ci95")
                    los.append(round(100 * ci[0], 2) if ci else None)
                    his.append(round(100 * ci[1], 2) if ci else None)
                else:
                    vals.append(None); los.append(None); his.append(None)
            acc_series.append({"label": a, "values": vals, "ci_lo": los, "ci_hi": his})
        with open(os.path.join(args.charts_dir, "02_accuracy_vs_context.svg"), "w", encoding="utf-8") as f:
            f.write(svg_line_chart(
                title="Decision Models Audit: Extracted Choice Accuracy vs. Nominal Context Tier",
                subtitle="Parse failures counted wrong; see report for whole-reply JSON vs. extracted choice accuracy & strict schema arms",
                x_labels=TIER_ORDER, series=acc_series, y_label="Extracted Accuracy (%)", y_unit="%", y_min=0.0, y_max=100.0,
            ))

        # Chart 3: Reliability Diagram
        rel_series = [{"label": f"{a} (ECE={results[a]['overall']['ece']:.3f}, AUROC={results[a]['overall']['confidence_auroc']})", "bins": results[a]["overall"]["reliability_bins"]} for a in arms_ordered]
        with open(os.path.join(args.charts_dir, "03_calibration_reliability.svg"), "w", encoding="utf-8") as f:
            f.write(svg_reliability_diagram(
                title="Decision Models Audit: Confidence Calibration Reliability Diagram (probabilities[choice])",
                subtitle="Closer to diagonal = better calibrated; excludes fallback parse failures (never synthesized)",
                series=rel_series,
            ))

        # Chart 4: ECE vs Context Length
        ece_series = [{"label": a, "values": [results[a]["by_tier"][t]["ece"] if t in results[a]["by_tier"] else None for t in TIER_ORDER]} for a in arms_ordered]
        with open(os.path.join(args.charts_dir, "04_ece_vs_context.svg"), "w", encoding="utf-8") as f:
            f.write(svg_line_chart(
                title="Decision Models Audit: Expected Calibration Error (ECE) vs. Nominal Context Tier",
                subtitle="Lower is better (0.0 = perfectly calibrated across 10 confidence bins)",
                x_labels=TIER_ORDER, series=ece_series, y_label="ECE", y_min=0.0,
            ))

        # Chart 5: Family, Balanced Abstention & Counterfactual Swap Controls
        ctrl_arms = [a for a in arms_ordered if results[a].get("evidence_swap")]
        if ctrl_arms:
            groups = ["2-Clause Route", "Abst (Ans)", "Abst (Unans)", "Pkt Extremum", "Pkt Count", "Route Swap", "Abst Swap"]
            bar_series = []
            for a in ctrl_arms:
                bf = results[a]["by_family"]
                bar_series.append({
                    "label": a,
                    "values": [
                        round(100 * (bf.get("two_clause_routing") or {}).get("accuracy", 0), 1),
                        round(100 * (bf.get("abstention_twin_answerable") or {}).get("accuracy", 0), 1),
                        round(100 * (bf.get("abstention_twin_unanswerable") or {}).get("accuracy", 0), 1),
                        round(100 * (bf.get("packet_internal_extremum") or {}).get("accuracy", 0), 1),
                        round(100 * (bf.get("packet_count_bucket") or {}).get("accuracy", 0), 1),
                        round(100 * results[a]["evidence_swap"].get("both_correct_rate", 0), 1),
                        round(100 * (results[a].get("abstention_swap") or {}).get("both_correct_rate", 0), 1),
                    ],
                })
            with open(os.path.join(args.charts_dir, "05_family_and_controls.svg"), "w", encoding="utf-8") as f:
                f.write(svg_grouped_bars(
                    title="Decision Models Audit: Task Families, Routing Swaps & Counterfactual Abstention Swaps",
                    subtitle="Route Swap & Abst Swap require both original and toggled-notice twin answers correct (blind heuristic = 0%)",
                    groups=groups, series=bar_series, y_label="Accuracy (%)", y_unit="%", y_max=100.0,
                ))

        # Charts 6 & 7: Batching
        batch_arms = [a for a in arms_ordered if results[a].get("batching")]
        if batch_arms:
            b_labels, b_keys = ["1 Q", "5 Qs", "20 Qs", "50 Qs"], ["1", "5", "20", "50"]
            lat_series, cost_series = [], []
            for a in batch_arms:
                bm = results[a]["batching"]
                lat_series.append({"label": a, "values": [bm[k]["warm_ms_per_decision"] if k in bm else None for k in b_keys]})
                if any((bm[k]["warm_usd_per_1k_decisions"] > 0) for k in b_keys if k in bm):
                    cost_series.append({"label": f"{a} (warm)", "values": [bm[k]["warm_usd_per_1k_decisions"] if k in bm else None for k in b_keys]})
            with open(os.path.join(args.charts_dir, "06_batching_latency_per_decision.svg"), "w", encoding="utf-8") as f:
                f.write(svg_line_chart(
                    title="Decision Models Audit: Status-Balanced Multi-Question Batching Latency (~240K State)",
                    subtitle="Amortized warm latency per decision across 1 -> 5 -> 20 -> 50 batches (log scale)",
                    x_labels=b_labels, series=lat_series, y_label="Latency per Decision (ms)", y_unit=" ms", log_y=True,
                ))
            if cost_series:
                with open(os.path.join(args.charts_dir, "07_batching_cost_per_1k.svg"), "w", encoding="utf-8") as f:
                    f.write(svg_line_chart(
                        title="Decision Models Audit: Status-Balanced Multi-Question Batching Cost per 1K (~240K State)",
                        subtitle="Warm USD per 1,000 decisions (see report for directly measured fresh B=50 & cache telemetry)",
                        x_labels=b_labels, series=cost_series, y_label="USD per 1,000 Decisions ($)", y_unit="", log_y=True,
                    ))

        # Chart 8: Retrospective Cascade Curve
        if cascades:
            taus = [0.0, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
            t_labels = ["DM only" if t == 0.0 else f"p≥{t:.2f}" for t in taus]
            acc_casc_series = []
            for cname, cdata in cascades.items():
                if "(16K-224K matched)" in cname:
                    continue
                by_t = {p["threshold"]: p for p in cdata["curve"]}
                acc_casc_series.append({"label": f"{cname} (Acc %)", "values": [round(100 * by_t[t]["accuracy"], 1) if t in by_t else None for t in taus]})
                acc_casc_series.append({"label": f"{cname} (Est. Fresh Savings %)", "values": [round(by_t[t]["fresh_savings_pct"], 1) if t in by_t else None for t in taus], "dashed": True})
            with open(os.path.join(args.charts_dir, "08_cascade_router_tradeoff.svg"), "w", encoding="utf-8") as f:
                f.write(svg_line_chart(
                    title="Decision Models Audit: Retrospective Cascade Trade-Off (Decision Models -> Frontier)",
                    subtitle="Solid = combined accuracy (%); dashed = est. fresh savings (%) | see report for 5 live timed routers",
                    x_labels=t_labels, series=acc_casc_series, y_label="Percentage (%)", y_unit="%", y_min=0.0, y_max=100.0,
                ))


if __name__ == "__main__":
    main()
