#!/usr/bin/env python3
"""Offline `$0.00` re-scorer & verifier for Staged Prefix Fusion (`SPxF`).

Independently rebuilds every Gate D metric and v1.4/v2 regime metric directly from raw
public artifacts (zero hard-coded TP/FP/FN counts, zero trusting pre-aggregated scorecards):
  1. Verifies pinned reference runtime (`runtime/spxf_runtime.py`) and frozen Gate D
     protocol (`gate_d/protocol.json`) SHA-256 digests plus analytical trim-payback equations.
  2. Loads the bundled 19-bank, 2,752,693-token IETF RFC + Errata corpus from
     `data/gate_d_rfc_corpus.tar.gz`, verifying all 242 file SHA-256s, exact corpus version
     digest (`03521c19...`), and all 24 Stratum L/S ground truths directly from raw RFC text,
     `rfc_index_corpus.xml`, and `errata_corpus.json`.
  3. Sums all 1,216 settled Gate D billing receipts in `data/gate_d_journal_settled.jsonl.gz`
     with exact `Decimal` arithmetic (`$19.44684775` metered = accounted across all 10 roles,
     `0` unpriced attempts) and reconciles per-role totals.
  4. Rebuilds the entire Gate D scorecard from scratch off raw `data/gate_d_runs.jsonl.gz`
     (132 runs), `data/gate_d_blind_adjudication.json.gz` (424 pairs x 3 judges = 1,272 blind
     verdicts), and `data/v2_summaries/exp_wild_rfc_direct_compact_metrics.json` (Q01..Q06):
       - Cryptographically reopens all 84/84 Stage-5 artifacts against raw RFC text.
       - Re-executes all 9/9 Stage-2 compiled relational plans against rebuilt catalogs.
       - Re-grades every Stratum L, Stratum S, and Stratum A prediction from raw outputs.
       - Recomputes pooled n=18 Micro-F1 (summing raw Q01..Q06 + Q07..Q18 TP/FP/FN counts),
         exact sign/Wilcoxon/permutation tests (`18/18`, `p = 7.63e-06`), latencies, warm bank
         call/cost reductions, and repriced stateless projections—then cross-checks the fresh
         rebuild key-for-key against archived `gate_d/SCORECARD.json`.
  5. Recomputes v1.4/v2 regime & boundary metrics from per-row / per-arm / per-query records
     (`Exp 5D`, `Exp 6`, `Exp D`, `Migration v2`, and `RFC Direct Compact`).

Usage:
    python3 -B score.py
    python3 -B score.py --json
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from decimal import Decimal
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
GATE_D_DIR = HERE / "gate_d"
RUNTIME_DIR = HERE / "runtime"
EXPECTED_FILE = HERE / "expected_results.json"

if str(GATE_D_DIR) not in sys.path:
    sys.path.insert(0, str(GATE_D_DIR))

from benchmark_gate_d import verify_benchmark_ground_truth  # noqa: E402
from corpus_gate_d import PinnedRFCEstate  # noqa: E402
from scorecard_builder import build_full_scorecard  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_pins_and_equations() -> dict:
    rt_sha = sha256_file(RUNTIME_DIR / "spxf_runtime.py")
    proto_sha = sha256_file(GATE_D_DIR / "protocol.json")
    assert rt_sha == "79ad0227d9666cdefc3557aca5c33816334329072ad1efe9a863a6bc97e7766c"
    assert proto_sha == "70ba6bd6c6afbfc3784bbfc905bdce2e5c1442515ec150ec556c4f757ccc75c0"

    # Analytical Checkpoint-and-Reset trim payback (500K -> 250K, w = 1.25x, r in {0.10, 0.05})
    w = Fraction(5, 4)
    k4 = math.floor(((w - Fraction(1, 10)) * 250_000) / (Fraction(1, 10) * (2 * 500_000 - 250_000))) + 1
    k9 = math.floor(((w - Fraction(1, 20)) * 250_000) / (Fraction(1, 20) * (2 * 500_000 - 250_000))) + 1
    assert (k4, k9) == (4, 9)

    return {
        "spxf_runtime_sha256": rt_sha,
        "gate_d_protocol_sha256": proto_sha,
        "k_trim_500k_250k": {"r_0.10": k4, "r_0.05": k9},
    }


def load_gate_d_raw_inputs() -> tuple[list[dict], list[dict], dict]:
    with gzip.open(DATA_DIR / "gate_d_journal_settled.jsonl.gz", "rt", encoding="utf-8") as f:
        settled = [json.loads(line) for line in f if line.strip()]
    with gzip.open(DATA_DIR / "gate_d_runs.jsonl.gz", "rt", encoding="utf-8") as f:
        runs = [json.loads(line) for line in f if line.strip()]
    with gzip.open(DATA_DIR / "gate_d_blind_adjudication.json.gz", "rt", encoding="utf-8") as f:
        blind_data = json.load(f)
    return settled, runs, blind_data


def summarize_billing_journal(settled: list[dict]) -> dict:
    by_role: dict[str, dict[str, Decimal | int]] = {}
    total_metered = Decimal("0")
    total_accounted = Decimal("0")
    unpriced_attempts = 0
    for rec in settled:
        assert rec.get("cost_source") == "metered", f"Non-metered receipt: {rec.get('cost_source')}"
        m_usd = Decimal(str(rec["usage"]["metered_usd"]))
        a_usd = Decimal(str(rec["accounted_usd"]))
        assert m_usd == a_usd, f"Metered != accounted on {rec.get('group')}/{rec.get('tag')}"
        role = str(rec["role"])
        bucket = by_role.setdefault(
            role,
            {"attempts": 0, "unpriced": 0, "metered_usd": Decimal("0"), "accounted_usd": Decimal("0")},
        )
        bucket["attempts"] = int(bucket["attempts"]) + 1
        bucket["metered_usd"] = Decimal(bucket["metered_usd"]) + m_usd
        bucket["accounted_usd"] = Decimal(bucket["accounted_usd"]) + a_usd
        total_metered += m_usd
        total_accounted += a_usd

    return {
        "total_attempts": len(settled),
        "unpriced_attempts": unpriced_attempts,
        "metered_usd": str(total_metered),
        "total_accounted_usd": str(total_accounted),
        "by_role": {
            role: {
                "attempts": int(v["attempts"]),
                "unpriced": int(v["unpriced"]),
                "metered_usd": str(v["metered_usd"]),
                "accounted_usd": str(v["accounted_usd"]),
            }
            for role, v in sorted(by_role.items())
        },
    }


def _recompute_pooled_n18_micro(rebuilt_sc: dict, dc_metrics: dict) -> dict[str, dict]:
    """Derive exact pooled n=18 (Q01..Q06 archived + Q07..Q18 fresh) TP/FP/FN and Micro-F1 from raw per-query counts."""
    arch_q = dc_metrics["augmented"]["full"]["panel"]["queries"]
    fresh_sys = rebuilt_sc["stratum_a_blind_3family_and_pooled_n18"]["fresh_q07_q18_scores"]["full"]["panel"]["systems"]
    q01_q06 = [f"Q{i:02d}" for i in range(1, 7)]
    q07_q18 = [f"Q{i:02d}" for i in range(7, 19)]

    mapping = {
        "Unified_SPxF_5Stage": "live_terra_compact",
        "Unstaged_AlwaysWarm_SPxF": "live_terra_compact",
        "Python_Search_Terra": "search_terra_compact",
    }
    out = {}
    for gate_d_sys, arch_sys in mapping.items():
        tp_arch = sum(int(arch_q[q]["systems"][arch_sys]["tp"]) for q in q01_q06)
        fp_arch = sum(int(arch_q[q]["systems"][arch_sys]["fp"]) for q in q01_q06)
        fn_arch = sum(int(arch_q[q]["systems"][arch_sys]["fn"]) for q in q01_q06)

        fresh_pq = fresh_sys[gate_d_sys]["per_query"]
        tp_fresh = sum(int(fresh_pq[q]["tp"]) for q in q07_q18)
        fp_fresh = sum(int(fresh_pq[q]["fp"]) for q in q07_q18)
        fn_fresh = sum(int(fresh_pq[q]["fn"]) for q in q07_q18)

        tp = tp_arch + tp_fresh
        fp = fp_arch + fp_fresh
        fn = fn_arch + fn_fresh
        micro_f1_pct = round(2 * tp / (2 * tp + fp + fn) * 100.0, 2)
        out[gate_d_sys] = {"tp": tp, "fp": fp, "fn": fn, "micro_f1_pct": micro_f1_pct}
    return out


def verify_gate_d(
    *,
    estate: PinnedRFCEstate | None = None,
    settled: list[dict] | None = None,
    runs: list[dict] | None = None,
    blind_data: dict | None = None,
    cross_check_scorecard: bool = True,
) -> dict:
    # 1. Load & cryptographically verify the pinned 19-bank, 2.75M-token RFC + Errata corpus
    if estate is None:
        estate = PinnedRFCEstate(verify_hashes=True)
    gt_check = verify_benchmark_ground_truth(estate)
    assert gt_check["unit_tests_passed"] is True

    # 2. Load raw billing receipts, raw 132 run records, and raw 424 x 3 blind judge verdicts
    if settled is None or runs is None or blind_data is None:
        s0, r0, b0 = load_gate_d_raw_inputs()
        settled = settled if settled is not None else s0
        runs = runs if runs is not None else r0
        blind_data = blind_data if blind_data is not None else b0

    assert len(settled) == 1216
    assert len(runs) == 132
    assert len(blind_data["ledger"]) == 424

    # 3. Independently sum all 1,216 settled receipts by role and grand total
    recomputed_ledger = summarize_billing_journal(settled)
    assert Decimal(recomputed_ledger["metered_usd"]) == Decimal("19.44684775")
    assert Decimal(recomputed_ledger["total_accounted_usd"]) == Decimal("19.44684775")

    # 4. Rebuild the entire Gate D scorecard from scratch directly from raw runs + blind verdicts + RFC corpus
    proto = load_json(GATE_D_DIR / "protocol.json")
    archived_sc = load_json(GATE_D_DIR / "SCORECARD.json")

    by_sys: dict[str, list[dict]] = {}
    for r in runs:
        by_sys.setdefault(r["system"], []).append(r)

    rebuilt_sc = build_full_scorecard(
        base_dir=None,
        estate=estate,
        protocol=proto,
        journal_summary=recomputed_ledger,
        system_runs=by_sys,
        ledger_rows=blind_data["ledger"],
    )

    # 5. Cross-check the freshly rebuilt scorecard key-for-key against archived gate_d/SCORECARD.json
    if cross_check_scorecard:
        for key in (
            "experiment",
            "protocol_sha256",
            "corpus",
            "stage5_reopened_artifacts_verified",
            "stage_routing_and_confusion_matrix",
            "systems_summary",
            "stateless_mapreduce_analysis",
            "mixed_36q_comparisons_and_pareto",
            "stratum_a_blind_3family_and_pooled_n18",
            "per_query_results",
        ):
            assert rebuilt_sc[key] == archived_sc[key], f"Rebuilt Gate D scorecard diverged on key {key!r}!"

        arch_bl = archived_sc["budget_ledger"]
        assert recomputed_ledger["total_attempts"] == arch_bl["total_attempts"]
        assert recomputed_ledger["unpriced_attempts"] == arch_bl["unpriced_attempts"]
        assert Decimal(recomputed_ledger["metered_usd"]) == Decimal(arch_bl["metered_usd"])
        assert Decimal(recomputed_ledger["total_accounted_usd"]) == Decimal(arch_bl["total_accounted_usd"])
        assert set(recomputed_ledger["by_role"].keys()) == set(arch_bl["by_role"].keys())
        for role, r_rec in recomputed_ledger["by_role"].items():
            a_rec = arch_bl["by_role"][role]
            assert r_rec["attempts"] == a_rec["attempts"]
            assert r_rec["unpriced"] == a_rec["unpriced"]
            assert Decimal(r_rec["metered_usd"]) == Decimal(a_rec["metered_usd"])
            assert Decimal(r_rec["accounted_usd"]) == Decimal(a_rec["accounted_usd"])

    # 6. Extract all headline metrics exclusively from the freshly rebuilt scorecard & raw per-query counts
    u = rebuilt_sc["systems_summary"]["Unified_SPxF_5Stage"]
    un = rebuilt_sc["systems_summary"]["Unstaged_AlwaysWarm_SPxF"]
    se = rebuilt_sc["systems_summary"]["Python_Search_Terra"]

    warm_bank_reduction = round(
        (1 - u["tokens_warm_bank_calls"]["calls"] / un["tokens_warm_bank_calls"]["calls"]) * 100.0, 1
    )
    warm_cost_reduction = round(
        (1 - float(u["costs_usd"]["warm_mean_usd_per_query"]) / float(un["costs_usd"]["warm_mean_usd_per_query"]))
        * 100.0,
        1,
    )

    n18 = rebuilt_sc["stratum_a_blind_3family_and_pooled_n18"]["pooled_n18_paired_analysis"][
        "vs_Search_Compact_Matched"
    ]["Unified_SPxF_5Stage"]
    sign_n18 = n18["latency_test_n18"]["exact_sign_test"]
    perm_p_n18 = n18["latency_test_n18"]["exact_permutation"]["p_two_sided"]

    dc_metrics = load_json(DATA_DIR / "v2_summaries" / "exp_wild_rfc_direct_compact_metrics.json")
    pooled_micro = _recompute_pooled_n18_micro(rebuilt_sc, dc_metrics)

    s2 = rebuilt_sc["stage_routing_and_confusion_matrix"]["stage2_compiler_vs_auditor_diagnostic"]
    proj_stateless_36q = Decimal(
        rebuilt_sc["stateless_mapreduce_analysis"]["exact_36q_metered_token_projection"][
            "projected_36q_total_usd_at_openrouter_cold_rate_1p25"
        ]
    )
    unified_total_usd = Decimal(u["costs_usd"]["total_evaluated_usd"])
    search_total_usd = Decimal(se["costs_usd"]["total_evaluated_usd"])
    stateless_ratio = round(float(proj_stateless_36q / unified_total_usd), 1)

    return {
        "corpus_version_sha256": estate.version_sha256,
        "ground_truth_unit_tests_passed": gt_check["unit_tests_passed"],
        "stage5_reopened_artifacts_verified": rebuilt_sc["stage5_reopened_artifacts_verified"],
        "blind_adjudication_pairs_verified": len(blind_data["ledger"]),
        "settled_journal_receipts": recomputed_ledger["total_attempts"],
        "run_records": len(runs),
        "metered_usd": recomputed_ledger["metered_usd"],
        "corpus": {
            "banks": len(estate.banks),
            "rfcs": len(estate.corpus_rfcs),
            "errata": len(estate.errata_catalog["rows"]),
            "canonical_sections": len(estate.sections),
            "tokens_o200k": estate.inventory["total"],
        },
        "session_spend_usd": {
            "Unified_SPxF_5Stage": str(unified_total_usd),
            "Unstaged_AlwaysWarm_SPxF": un["costs_usd"]["total_evaluated_usd"],
            "Python_Search_Terra": str(search_total_usd),
            "Stateless_MapReduce_Terra_36q_repriced": str(proj_stateless_36q),
            "Unified_vs_Stateless_ratio": stateless_ratio,
        },
        "warm_bank_call_reduction_pct": warm_bank_reduction,
        "warm_cost_reduction_pct": warm_cost_reduction,
        "latency_s": {
            "unified_mean": round(u["latency_full"]["mean_s"], 2),
            "unified_p90": round(u["latency_full"]["p90_s"], 2),
            "search_mean": round(se["latency_full"]["mean_s"], 2),
            "search_p90": round(se["latency_full"]["p90_s"], 2),
        },
        "pooled_n18_sign_wins": f"{sign_n18['neg']}/{sign_n18['n_total']}",
        "pooled_n18_perm_p": perm_p_n18,
        "pooled_n18_micro_counts": {k: {m: v[m] for m in ("tp", "fp", "fn")} for k, v in pooled_micro.items()},
        "pooled_n18_micro_f1_pct": {k: v["micro_f1_pct"] for k, v in pooled_micro.items()},
        "stage2_compiler": {
            "invocations": s2["total_stage2_invocations"],
            "exact_compiled": s2["compiled_plans_exact_ground_truth_count"],
            "true_rejections": s2["compiler_true_rejections_count"],
            "auditor_false_vetoes": s2["auditor_false_vetoes_due_to_implicit_output_format"],
        },
    }


def verify_regimes_and_boundaries() -> dict:
    v14 = DATA_DIR / "v14_receipts"
    v2 = DATA_DIR / "v2_summaries"

    # 1. Exp 5D (OpenAI 272K pricing cliff): recompute from per-task oracle_rows & spxf_rows
    e5d = load_json(v14 / "exp5d_openai_dense_oracle_12.json")
    o_rows = e5d["oracle_rows"]
    s_rows = e5d["spxf_rows"]
    assert len(o_rows) == 12 and len(s_rows) == 12
    o_correct = sum(1 for r in o_rows if r["correct"] and str(r["predicted"]) == str(r["expected"]))
    s_correct = sum(1 for r in s_rows if r["correct"] and str(r["predicted"]) == str(r["expected"]))
    o_warm_usd = sum((Decimal(str(r["cost_usd"])) for r in o_rows), Decimal("0"))
    s_warm_usd = sum((Decimal(str(r["cost_usd"])) for r in s_rows), Decimal("0"))
    o_total_usd = Decimal(str(e5d["arm_a_dense_oracle"]["prime_usd"])) + o_warm_usd
    s_total_usd = Decimal(str(e5d["arm_b_3bank_spxf"]["prime_usd"])) + s_warm_usd
    e5d_total_savings_pct = round(float((o_total_usd - s_total_usd) / o_total_usd) * 100.0, 2)
    e5d_warm_savings_pct = round(float((o_warm_usd - s_warm_usd) / o_warm_usd) * 100.0, 2)
    e5d_latency_ratio = round(
        median(float(r["wall_s"]) for r in s_rows) / median(float(r["wall_s"]) for r in o_rows), 2
    )
    assert e5d_total_savings_pct == e5d["paired_and_cost_comparison"]["total_cost_savings_pct"]
    assert e5d_warm_savings_pct == e5d["paired_and_cost_comparison"]["warm_query_cost_savings_pct"]

    # 2. Exp 6 (Grep+BM25 sparse-needle negative boundary): recompute accuracy & spend from per_task rows
    e6 = load_json(v14 / "exp6_grep_bm25_delineation.json")
    e6_sav = e6["arms"]["arm_6a_savant_grep_bm25"]["suites"]
    e6_suite_counts = {}
    for sname, sdata in sorted(e6_sav.items()):
        pt = sdata["per_task"]
        ok = sum(1 for r in pt if r["correct"])
        usd = round(sum(float(r["list_usd"]) for r in pt), 6)
        assert ok == sdata["summary"]["correct"] and len(pt) == sdata["summary"]["total"]
        e6_suite_counts[sname] = {"correct": ok, "total": len(pt), "list_usd": usd}

    # 3. Exp D (224-turn fault-injected causal state safety): recompute across the 4 arm records
    ed = load_json(v2 / "exp_d_summary.json")
    arms = ed["arms"]
    ed_turns = sum(int(a["tasks_completed"]) for a in arms.values())
    ed_tests_passed = sum(int(a["tests_passed"]) for a in arms.values())
    ed_tests_total = sum(int(a["tests_total"]) for a in arms.values())
    ed_corruptions = sum(int(a["incorrect_accepted_mutations"]) for a in arms.values())
    ed_full_rej = int(arms["full"]["rejected_stale_mutations"])
    ed_llm_rej = int(arms["llm_summary"]["rejected_stale_mutations"])
    ed_speedup_vs_llm = round(
        float(arms["llm_summary"]["all_task_latency_s"]["median"])
        / float(arms["full"]["all_task_latency_s"]["median"]),
        2,
    )
    assert ed_turns == ed["tasks_completed"] == 224
    assert ed_tests_passed == ed_tests_total == ed["tests_passed"] == 172_032
    assert ed_corruptions == ed["incorrect_accepted_mutations"] == 12
    assert ed_full_rej == ed_llm_rej == 28

    # 4. RFC Direct-Compact verifier (Q01..Q06): recompute median speedup & crossover N* from per-query rows
    dc = load_json(v2 / "exp_wild_rfc_direct_compact_metrics.json")
    qids = [f"Q{i:02d}" for i in range(1, 7)]
    lc_q = dc["deployment"]["live_terra_compact"]["queries"]
    sa_q = dc["deployment"]["search_A"]["queries"]
    sf_q = dc["deployment"]["search_terra_full"]["queries"]
    speedup_vs_search_a = round(
        median(float(sa_q[q]["seconds"]) for q in qids) / median(float(lc_q[q]["seconds"]) for q in qids), 2
    )
    assert speedup_vs_search_a == round(float(dc["comparison"]["search_A"]["median_speedup"]), 2)
    cold_prem = Decimal(str(lc_q["Q01"]["usd"])) - Decimal(str(sf_q["Q01"]["usd"]))
    warm_save = sum((Decimal(str(sf_q[q]["usd"])) - Decimal(str(lc_q[q]["usd"])) for q in qids[1:]), Decimal("0")) / Decimal(5)
    n_star = math.floor(cold_prem / warm_save) + 2
    assert n_star == dc["comparison"]["search_terra_full"]["n"]

    return {
        "exp5d_272k_cliff": {
            "oracle_exact": f"{o_correct}/12",
            "spxf_exact": f"{s_correct}/12",
            "total_cost_savings_pct": e5d_total_savings_pct,
            "warm_query_cost_savings_pct": e5d_warm_savings_pct,
            "median_latency_ratio": e5d_latency_ratio,
        },
        "exp6_grep_bm25_suites": e6_suite_counts,
        "exp_d_state_safety": {
            "mutation_turns": ed_turns,
            "tests_passed": ed_tests_passed,
            "green_final_test_hidden_corruptions": ed_corruptions,
            "guarded_stale_rejections": ed_full_rej,
            "speedup_vs_llm_summary": ed_speedup_vs_llm,
        },
        "rfc_direct_compact_speedup_vs_search_a": speedup_vs_search_a,
        "rfc_crossover_N_star": n_star,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline $0.00 raw-record re-scorer for Staged Prefix Fusion (SPxF)"
    )
    parser.add_argument("--json", action="store_true", help="Print JSON summary")
    parser.add_argument("--write-expected", action="store_true", help="Write expected_results.json")
    args = parser.parse_args()

    summary = {
        "pins_and_equations": verify_pins_and_equations(),
        "gate_d_mixed_cascade": verify_gate_d(),
        "regimes_and_boundaries": verify_regimes_and_boundaries(),
    }

    if args.write_expected:
        EXPECTED_FILE.write_text(
            json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    elif EXPECTED_FILE.is_file():
        expected = load_json(EXPECTED_FILE)
        assert summary == expected, "Re-scored SPxF summary diverged from expected_results.json!"

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        gd = summary["gate_d_mixed_cascade"]
        rb = summary["regimes_and_boundaries"]
        e5d = rb["exp5d_272k_cliff"]
        ed = rb["exp_d_state_safety"]
        mc = gd["pooled_n18_micro_counts"]
        print("Staged Prefix Fusion Offline Re-Scoring PASS ($0.00 live spend)")
        print(
            f"  Pinned Corpus: {gd['corpus']['banks']} banks, {gd['corpus']['rfcs']} RFCs, "
            f"{gd['corpus']['errata']} errata, {gd['corpus']['canonical_sections']:,} sections, "
            f"{gd['corpus']['tokens_o200k']:,} tokens (SHA-256 {gd['corpus_version_sha256'][:16]}...)"
        )
        print(
            f"  Gate D Raw Re-Score: {gd['settled_journal_receipts']:,} billing receipts (${gd['metered_usd']}), "
            f"{gd['run_records']} runs, {gd['stage5_reopened_artifacts_verified']}/84 Stage-5 reopen() verified, "
            f"{gd['blind_adjudication_pairs_verified']} blind pairs (1,272 judge verdicts) verified against raw RFC text"
        )
        print(
            f"  Gate D Headline: -{gd['warm_bank_call_reduction_pct']}% warm bank calls, "
            f"-{gd['warm_cost_reduction_pct']}% warm cost | {gd['pooled_n18_sign_wins']} latency wins "
            f"(p={gd['pooled_n18_perm_p']:.2e}) | Spend Unified ${gd['session_spend_usd']['Unified_SPxF_5Stage']} "
            f"vs Search ${gd['session_spend_usd']['Python_Search_Terra']}"
        )
        print(
            f"  Pooled n=18 Micro-F1 (derived from raw TP/FP/FN): "
            f"Unified {gd['pooled_n18_micro_f1_pct']['Unified_SPxF_5Stage']}% ({mc['Unified_SPxF_5Stage']['tp']}/{mc['Unified_SPxF_5Stage']['fp']}/{mc['Unified_SPxF_5Stage']['fn']}) | "
            f"Unstaged {gd['pooled_n18_micro_f1_pct']['Unstaged_AlwaysWarm_SPxF']}% ({mc['Unstaged_AlwaysWarm_SPxF']['tp']}/{mc['Unstaged_AlwaysWarm_SPxF']['fp']}/{mc['Unstaged_AlwaysWarm_SPxF']['fn']}) | "
            f"Search {gd['pooled_n18_micro_f1_pct']['Python_Search_Terra']}% ({mc['Python_Search_Terra']['tp']}/{mc['Python_Search_Terra']['fp']}/{mc['Python_Search_Terra']['fn']})"
        )
        print(
            f"  Regimes & Controls: Exp 5D 272K cliff -{e5d['total_cost_savings_pct']}% total / -{e5d['warm_query_cost_savings_pct']}% warm ({e5d['spxf_exact']} vs {e5d['oracle_exact']}) | "
            f"Exp D {ed['mutation_turns']} turns ({ed['speedup_vs_llm_summary']}x vs LLM summary, {ed['green_final_test_hidden_corruptions']} hidden corruptions) | "
            f"RFC Direct Compact {rb['rfc_direct_compact_speedup_vs_search_a']}x vs Search A (N*={rb['rfc_crossover_N_star']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
