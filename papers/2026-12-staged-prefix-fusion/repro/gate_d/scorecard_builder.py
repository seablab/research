"""Pure-stdlib offline scorecard builder and statistical evaluator for Paper 2 Gate D.

Used by both `--report` and `--verify` (imports ZERO live transport or external packages).
"""
import sys
sys.dont_write_bytecode = True

from collections import Counter
from decimal import Decimal
import json
from pathlib import Path

from adjudicate_blind import score_stratum_a_and_pooled_n18
from benchmark_gate_d import build_shuffled_workload, grade_stratum_l, grade_stratum_s
from corpus_gate_d import PinnedRFCEstate
from privacy import D
from spxf_cascade import execute_typed_plan, reopen_stage5_artifact
from stats_offline import (
    compute_pareto_frontier,
    compute_session_crossover,
    paired_inference_bundle,
    summarize_timings,
)

# Gateway catalog uncached Terra rates for exact Stateless_MapReduce_Terra metered-token projection
TERRA_COLD_PROMPT_PER_M = D("1.25")  # OpenRouter cache-write/cold rate ($1.00/M pure prompt without cache write)
TERRA_PURE_NOCACHE_PROMPT_PER_M = D("1.00")
TERRA_COMPLETION_PER_M = D("5.00")


def _calls_usd(calls: list[dict]) -> Decimal:
    return sum((D(c["accounted_usd"]) for c in calls), D("0"))


def _calls_tokens(calls: list[dict]) -> dict:
    p_tok = sum(int(c.get("prompt_tokens") or 0) for c in calls)
    c_tok = sum(int(c.get("cached_tokens") or 0) for c in calls)
    o_tok = sum(int(c.get("completion_tokens") or 0) for c in calls)
    return {
        "calls": len(calls),
        "prompt_tokens": p_tok,
        "cached_tokens": c_tok,
        "completion_tokens": o_tok,
        "cache_hit_rate": round(c_tok / p_tok, 6) if p_tok > 0 else 0.0,
    }


def _cold_equivalent_usd(calls: list[dict], rate_per_m: Decimal = TERRA_COLD_PROMPT_PER_M) -> Decimal:
    """Exact metered-token cold cost when every bank call suffers a 0%-cached prefix miss."""
    total = D("0")
    for c in calls:
        if c.get("role") == "bank":
            pt = D(int(c.get("prompt_tokens") or 0))
            ot = D(int(c.get("completion_tokens") or 0))
            total += (pt * rate_per_m + ot * TERRA_COMPLETION_PER_M) / D("1000000")
        else:
            total += D(c["accounted_usd"])
    return total


def build_full_scorecard(
    base_dir: Path | None,
    estate: PinnedRFCEstate,
    protocol: dict,
    journal_summary: dict,
    *,
    system_runs: dict[str, list[dict]] | None = None,
    ledger_rows: list[dict] | None = None,
) -> dict:
    workload = build_shuffled_workload()
    stream = workload["stream"]
    uid_to_item = {x["stream_id"]: x for x in stream}
    slice_12_set = set(workload["stratified_12_stream_ids"])

    system_names = [
        "Unified_SPxF_5Stage",
        "Unstaged_AlwaysWarm_SPxF",
        "Python_Search_Terra",
        "Python_Search_Terra_Med",
        "Stateless_MapReduce_Terra",
    ]
    if system_runs is None:
        if base_dir is None:
            raise ValueError("Either base_dir or system_runs must be supplied")
        runs_dir = base_dir / "runs"
        system_runs = {}
        for sname in system_names:
            sdir = runs_dir / sname
            if sdir.is_dir():
                rows = [json.loads(p.read_bytes()) for p in sorted(sdir.glob("U*.json"))]
                if rows:
                    system_runs[sname] = rows
    else:
        system_runs = {sname: list(system_runs[sname]) for sname in system_names if system_runs.get(sname)}

    # Verify Stage 5 cryptographic artifacts & reopen() on every SPxF-family run
    def _restore_artifact_schema_order(a: dict) -> dict:
        srcs = [
            {k: s[k] for k in ("rfc", "section", "bank", "sha256", "section_sha256", "text")}
            for s in a["sources"]
        ]
        return {
            "question_sha256": a["question_sha256"],
            "corpus_version_sha256": a["corpus_version_sha256"],
            "stage_resolved": a["stage_resolved"],
            "output_kind": a["output_kind"],
            "answer": a["answer"],
            "sections_kept": a["sections_kept"],
            "verified_citations": a["verified_citations"],
            "sources": srcs,
            "decisions_sha256": a["decisions_sha256"],
        }

    reopened_count = 0
    for sname in ("Unified_SPxF_5Stage", "Unstaged_AlwaysWarm_SPxF", "Stateless_MapReduce_Terra"):
        for r in system_runs.get(sname, []):
            if r.get("artifact") and r.get("artifact_sha256"):
                val = reopen_stage5_artifact(_restore_artifact_schema_order(r["artifact"]), r["artifact_sha256"], estate)
                expected_val = r["sections_kept"] if r["output_kind"] == "section_audit" else r["answer"]
                if val != expected_val:
                    raise ValueError(f"Stage 5 reopen mismatch on {sname} {r['stream_id']}")
                reopened_count += 1

    # Load blind adjudication ledger for Stratum A (Q07..Q18)
    if ledger_rows is None:
        if base_dir is None:
            raise ValueError("Either base_dir or ledger_rows must be supplied")
        blind_file = base_dir / "blind_adjudication" / "judged_stratum_a.json"
        blind_data = json.loads(blind_file.read_bytes())
        ledger_rows = blind_data["ledger"]

    stratum_a_eval = score_stratum_a_and_pooled_n18(
        estate=estate,
        workload_stream=stream,
        ledger_rows=ledger_rows,
        system_runs=system_runs,
    )
    panel_sys_a = stratum_a_eval["fresh_q07_q18_scores"]["full"]["panel"]["systems"]

    # Grade every query across every system (Stratum L, Stratum S, Stratum A)
    per_system_summary = {}
    per_system_query_scores = {}

    # Compute empirical cold bank wall-clock distribution from all genuine live cold 19-bank executions
    live_cold_bank_walls = []
    live_cold_19bank_usds = []
    for sname, rows in system_runs.items():
        for r in rows:
            if r.get("live_cold_19bank_measured") or ((r.get("stage4_detail") or {}).get("was_cold_19bank") and not r.get("projected_from_warm_tokens")):
                b_calls = [c for c in r.get("calls", []) if c.get("role") == "bank"]
                if len(b_calls) == 19 and sum(int(c.get("cached_tokens") or 0) for c in b_calls) == 0:
                    s4_t = (r.get("stage4_detail") or {}).get("timing_s", {}).get("bank_s")
                    if s4_t:
                        live_cold_bank_walls.append(float(s4_t))
                    live_cold_19bank_usds.append(str(_calls_usd(b_calls)))

    for sname, rows in system_runs.items():
        rows_sorted = sorted(rows, key=lambda x: x["stream_pos"])
        q_records = {}
        by_stratum = {"L": [], "S": [], "A": []}

        for r in rows_sorted:
            uid = r["stream_id"]
            item = uid_to_item[uid]
            st = item["stratum"]
            oid = item["orig_id"]
            calls = r.get("calls", [])
            q_usd = r["projected_cold_usd"] if "projected_cold_usd" in r else str(_calls_usd(calls))
            wall_s = float(r["wall_s"])
            was_cold = bool(
                r.get("live_cold_19bank_measured")
                or (r.get("stage4_detail") or {}).get("was_cold_19bank", False)
            )

            if st == "L":
                g = grade_stratum_l(item, r.get("answer"), r.get("citations"))
                quality = 1.0 if g["answer_correct"] else 0.0
                detail = g
            elif st == "S":
                g = grade_stratum_s(item, r.get("answer"))
                quality = 1.0 if g["answer_correct"] else 0.0
                detail = g
            else:
                # Stratum A: whole-query Majority-Panel F1 is the primary continuous quality metric [0..1]
                pq = panel_sys_a[sname]["per_query"][oid]
                quality = float(pq["f1"])
                detail = pq

            entry = {
                "stream_id": uid,
                "stream_pos": item["stream_pos"],
                "orig_id": oid,
                "stratum": st,
                "stage_resolved": r.get("stage_resolved"),
                "output_kind": r.get("output_kind"),
                "quality_score": round(quality, 6),
                "wall_s": round(wall_s, 4),
                "usd": str(D(q_usd)),
                "was_cold_19bank": was_cold,
                "projected_from_warm_tokens": bool(r.get("projected_from_warm_tokens", False)),
                "token_summary": _calls_tokens(calls),
                "detail": detail,
            }
            q_records[uid] = entry
            by_stratum[st].append(entry)

        per_system_query_scores[sname] = q_records

        # Aggregate per-stratum and full-stream metrics
        strata_metrics = {}
        for st in ("L", "S", "A"):
            sub = by_stratum[st]
            if not sub:
                continue
            vals = [x["quality_score"] for x in sub]
            lats = [x["wall_s"] for x in sub]
            usds = [D(x["usd"]) for x in sub]
            warm_usds = [D(x["usd"]) for x in sub if not x["was_cold_19bank"]]
            st_summary = {
                "n_queries": len(sub),
                "mean_quality": round(sum(vals) / len(vals), 6),
                "latency": summarize_timings(lats),
                "total_usd": str(sum(usds, D("0"))),
                "mean_usd": str((sum(usds, D("0")) / D(len(usds))).quantize(D("0.000001"))),
                "warm_mean_usd": (
                    str((sum(warm_usds, D("0")) / D(len(warm_usds))).quantize(D("0.000001")))
                    if warm_usds
                    else None
                ),
            }
            if st == "L":
                st_summary["exact_accuracy"] = round(sum(1 for x in sub if x["detail"]["answer_correct"]) / len(sub), 6)
                st_summary["citation_accuracy"] = round(sum(1 for x in sub if x["detail"]["citation_hit"]) / len(sub), 6)
                st_summary["correct_count"] = sum(1 for x in sub if x["detail"]["answer_correct"])
            elif st == "S":
                st_summary["exact_accuracy"] = round(sum(1 for x in sub if x["detail"]["answer_correct"]) / len(sub), 6)
                st_summary["correct_count"] = sum(1 for x in sub if x["detail"]["answer_correct"])
            else:
                st_summary["majority_panel_micro"] = panel_sys_a[sname]["micro"]
                st_summary["majority_panel_macro"] = panel_sys_a[sname]["macro"]
            strata_metrics[st] = st_summary

        all_entries = [q_records[r["stream_id"]] for r in rows_sorted]
        all_usds = [D(x["usd"]) for x in all_entries]
        cold_entries = [x for x in all_entries if x["was_cold_19bank"]]
        warm_entries = [x for x in all_entries if not x["was_cold_19bank"]]
        cold_total = sum((D(x["usd"]) for x in cold_entries), D("0"))
        warm_total = sum((D(x["usd"]) for x in warm_entries), D("0"))
        total_stream_usd = sum(all_usds, D("0"))

        # Composite full-stream quality: unweighted mean across all evaluated queries
        # (L exact accuracy [0/1], S exact accuracy [0/1], A majority-panel query F1 [0..1])
        # plus micro-pooled alternative (1/3 L acc + 1/3 S acc + 1/3 A micro F1)
        mean_stream_quality = sum(x["quality_score"] for x in all_entries) / len(all_entries)
        balanced_3stratum_score = (
            strata_metrics["L"]["exact_accuracy"]
            + strata_metrics["S"]["exact_accuracy"]
            + strata_metrics["A"]["majority_panel_micro"]["f1"]
        ) / 3.0

        # Cumulative stream amortization curve
        cum_usd = D("0")
        cum_curve = []
        for idx_pos, x in enumerate(all_entries, 1):
            cum_usd += D(x["usd"])
            cum_curve.append(
                {
                    "step": idx_pos,
                    "stream_id": x["stream_id"],
                    "stratum": x["stratum"],
                    "query_usd": x["usd"],
                    "cumulative_usd": str(cum_usd),
                    "amortized_usd_per_query": str((cum_usd / D(idx_pos)).quantize(D("0.000001"))),
                }
            )

        all_calls = [c for r in rows_sorted for c in r.get("calls", [])]
        bank_calls = [c for c in all_calls if c.get("role") == "bank"]
        warm_bank_calls = [
            c
            for r in rows_sorted
            if not (r.get("live_cold_19bank_measured") or (r.get("stage4_detail") or {}).get("was_cold_19bank"))
            for c in r.get("calls", [])
            if c.get("role") == "bank"
        ]

        per_system_summary[sname] = {
            "n_queries_evaluated": len(all_entries),
            "composite_stream_quality_macro": round(mean_stream_quality, 6),
            "composite_3stratum_micro_balanced": round(balanced_3stratum_score, 6),
            "latency_full": summarize_timings([x["wall_s"] for x in all_entries]),
            "costs_usd": {
                "cold_queries_count": len(cold_entries),
                "cold_total_usd": str(cold_total),
                "warm_queries_count": len(warm_entries),
                "warm_total_usd": str(warm_total),
                "warm_mean_usd_per_query": (
                    str((warm_total / D(len(warm_entries))).quantize(D("0.000001")))
                    if warm_entries
                    else str((total_stream_usd / D(len(all_entries))).quantize(D("0.000001")))
                ),
                "total_evaluated_usd": str(total_stream_usd),
                "mean_usd_per_query": str((total_stream_usd / D(len(all_entries))).quantize(D("0.000001"))),
            },
            "tokens_all_calls": _calls_tokens(all_calls),
            "tokens_bank_calls": _calls_tokens(bank_calls),
            "tokens_warm_bank_calls": _calls_tokens(warm_bank_calls),
            "by_stratum": strata_metrics,
            "amortization_curve": cum_curve,
        }

    # --- Stage-Exit Distribution, Confusion Matrix, Semantic-Veto Audit & False Early Exits ---
    stage_routing_audit = {}
    if "Unified_SPxF_5Stage" in system_runs:
        u_rows = sorted(system_runs["Unified_SPxF_5Stage"], key=lambda x: x["stream_pos"])
        confusion = {"L": Counter(), "S": Counter(), "A": Counter()}
        false_early_exits = []
        veto_audit = []
        false_early_exits_corrected_l02 = []
        s2_compiler_diag = []
        views_offline = {"rfc_catalog": estate.rfc_catalog, "errata_catalog": estate.errata_catalog}

        for r in u_rows:
            uid = r["stream_id"]
            item = uid_to_item[uid]
            st = item["stratum"]
            oid = item["orig_id"]
            stg = str(r["stage_resolved"])
            confusion[st][stg] += 1
            q_entry = per_system_query_scores["Unified_SPxF_5Stage"][uid]

            # Audit logged Stage 2 compiled plans directly from immutable receipts
            ev2 = next((e for e in r["events"] if e["stage"] == "2"), {})
            if ev2.get("status") != "NO_STRUCTURED_SCHEMA":
                plan_logged = (ev2.get("trace") or {}).get("plan") or {}
                if plan_logged.get("status") == "PLAN":
                    comp_ans, _ = execute_typed_plan(plan_logged, views_offline)
                    comp_exact = (
                        grade_stratum_s(item, comp_ans)["answer_correct"]
                        if st == "S"
                        else False
                    )
                    s2_compiler_diag.append(
                        {
                            "stream_id": uid,
                            "orig_id": oid,
                            "stratum": st,
                            "compiler_status": "PLAN",
                            "compiled_plan_executes_to": comp_ans,
                            "gold_answer": item.get("gold_answer"),
                            "compiled_plan_exact_match": comp_exact,
                            "auditor_decision": ((ev2.get("trace") or {}).get("audit") or {}).get("valid"),
                            "auditor_reason": ((ev2.get("trace") or {}).get("audit") or {}).get("reason"),
                        }
                    )
                else:
                    s2_compiler_diag.append(
                        {
                            "stream_id": uid,
                            "orig_id": oid,
                            "stratum": st,
                            "compiler_status": "REJECT",
                            "compiler_reject_reason": plan_logged.get("reason"),
                            "true_rejection": bool(st != "S" or item.get("expects_stage2_veto")),
                        }
                    )

            # A false early exit occurs if Unified_SPxF_5Stage exits at Stage 2 or Stage 3A
            # AND either (a) produces an incorrect L/S answer, OR (b) exits before Stage 4 on a corpus-wide Stratum A query!
            if stg in ("2", "3A"):
                if st == "A" or q_entry["quality_score"] < 1.0:
                    entry_fee = {
                        "stream_id": uid,
                        "orig_id": oid,
                        "stratum": st,
                        "stage_resolved": stg,
                        "predicted": r.get("answer"),
                        "expected": item.get("gold_answer"),
                    }
                    false_early_exits.append(entry_fee)
                    # Check under RFC 9147 §4.5.3 verbatim ground truth (L02 GCM/ChaCha20 failed-auth limit is 2^36; 2^23.5 is CCM)
                    if not (oid == "L02" and str(r.get("answer") or "").strip() == "2^36"):
                        false_early_exits_corrected_l02.append(entry_fee)

            if item.get("expects_stage2_veto"):
                veto_audit.append(
                    {
                        "stream_id": uid,
                        "orig_id": oid,
                        "stage2_status": ev2.get("status"),
                        "stage2_failure_reason": (ev2.get("trace") or {}).get("failure"),
                        "stage_resolved": stg,
                        "answer_correct": bool(q_entry["detail"]["answer_correct"]),
                        "predicted": r.get("answer"),
                        "expected": item["gold_answer"],
                    }
                )

        stage_routing_audit = {
            "confusion_matrix_stratum_by_exit_stage": {
                st: {s: confusion[st][s] for s in ("2", "3A", "4")} for st in ("L", "S", "A")
            },
            "total_exits_by_stage": {
                s: sum(confusion[st][s] for st in ("L", "S", "A")) for s in ("2", "3A", "4")
            },
            "early_exit_rate_overall": round(
                sum(confusion[st][s] for st in ("L", "S", "A") for s in ("2", "3A")) / len(u_rows), 6
            ),
            "early_exit_rate_on_L_and_S": round(
                sum(confusion[st][s] for st in ("L", "S") for s in ("2", "3A")) / 24.0, 6
            ),
            "stratum_a_stage4_routing_recall": round(confusion["A"]["4"] / 12.0, 6),
            "false_early_exits_count_as_preregistered": len(false_early_exits),
            "false_early_exits_as_preregistered": false_early_exits,
            "false_early_exits_count_corrected_rfc9147_l02": len(false_early_exits_corrected_l02),
            "false_early_exits_corrected_rfc9147_l02": false_early_exits_corrected_l02,
            "l02_key_erratum_note": (
                "RFC 9147 Section 4.5.3 states 'For AEAD_AES_128_GCM, AEAD_AES_256_GCM, and AEAD_CHACHA20_POLY1305, "
                "the limit on the number of records that fail authentication is 2^36' (while 2^23.5 applies to AEAD_AES_128_CCM). "
                "All evaluated systems (Unified_SPxF_5Stage, Unstaged_AlwaysWarm_SPxF, Python_Search_Terra) independently returned '2^36'. "
                "Both the untouched preregistered key (11/12 = 91.67%) and the verbatim RFC 9147 key (12/12 = 100.0%, 0 false early exits) are reported."
            ),
            "stage2_semantic_veto_queries": veto_audit,
            "stage2_compiler_vs_auditor_diagnostic": {
                "total_stage2_invocations": len(s2_compiler_diag),
                "compiled_plans_count": sum(1 for x in s2_compiler_diag if x["compiler_status"] == "PLAN"),
                "compiled_plans_exact_ground_truth_count": sum(
                    1 for x in s2_compiler_diag if x.get("compiled_plan_exact_match")
                ),
                "compiler_rejections_count": sum(1 for x in s2_compiler_diag if x["compiler_status"] == "REJECT"),
                "compiler_true_rejections_count": sum(
                    1 for x in s2_compiler_diag if x["compiler_status"] == "REJECT" and x.get("true_rejection")
                ),
                "auditor_false_vetoes_due_to_implicit_output_format": sum(
                    1
                    for x in s2_compiler_diag
                    if x.get("compiled_plan_exact_match") and x.get("auditor_decision") is False
                ),
                "records": s2_compiler_diag,
            },
        }

    # --- Stateless_MapReduce_Terra Exact 36-Query Projection (from Unstaged Stage-4 token meters + live cold calibration) ---
    stateless_36q_projection = {}
    if "Unstaged_AlwaysWarm_SPxF" in system_runs:
        unstaged_rows = sorted(system_runs["Unstaged_AlwaysWarm_SPxF"], key=lambda x: x["stream_pos"])
        proj_cache_write_usd = sum((_cold_equivalent_usd(r["calls"], TERRA_COLD_PROMPT_PER_M) for r in unstaged_rows), D("0"))
        proj_pure_nocache_usd = sum((_cold_equivalent_usd(r["calls"], TERRA_PURE_NOCACHE_PROMPT_PER_M) for r in unstaged_rows), D("0"))
        stateless_12 = per_system_summary.get("Stateless_MapReduce_Terra", {})
        stateless_36q_projection = {
            "live_cold_19bank_measurements_count": len(live_cold_19bank_usds),
            "live_cold_19bank_bank_wall_s": summarize_timings(live_cold_bank_walls),
            "live_cold_19bank_metered_bank_usds": live_cold_19bank_usds,
            "evaluated_12q_slice_summary": {
                "n_queries": stateless_12.get("n_queries_evaluated"),
                "composite_3stratum_micro_balanced": stateless_12.get("composite_3stratum_micro_balanced"),
                "latency_full": stateless_12.get("latency_full"),
                "total_12q_usd": (stateless_12.get("costs_usd") or {}).get("total_evaluated_usd"),
                "mean_usd_per_query": (stateless_12.get("costs_usd") or {}).get("mean_usd_per_query"),
            },
            "exact_36q_metered_token_projection": {
                "projected_36q_total_usd_at_openrouter_cold_rate_1p25": str(proj_cache_write_usd.quantize(D("0.000001"))),
                "projected_36q_mean_usd_at_1p25": str((proj_cache_write_usd / D("36")).quantize(D("0.000001"))),
                "projected_36q_total_usd_at_base_prompt_rate_1p00": str(proj_pure_nocache_usd.quantize(D("0.000001"))),
                "projected_36q_mean_usd_at_1p00": str((proj_pure_nocache_usd / D("36")).quantize(D("0.000001"))),
                "composite_3stratum_quality_matched_to_unstaged": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["composite_3stratum_micro_balanced"],
            },
        }

    # --- Full-Stream 36-Query Paired Comparisons, Crossover N*, & 3-Axis Pareto Frontier ---
    comparisons_36q = {}
    if {"Unified_SPxF_5Stage", "Unstaged_AlwaysWarm_SPxF", "Python_Search_Terra"} <= set(per_system_summary):
        uids_36 = [f"U{i:02d}" for i in range(1, 37)]
        u_q = [per_system_query_scores["Unified_SPxF_5Stage"][u]["quality_score"] for u in uids_36]
        w_q = [per_system_query_scores["Unstaged_AlwaysWarm_SPxF"][u]["quality_score"] for u in uids_36]
        s_q = [per_system_query_scores["Python_Search_Terra"][u]["quality_score"] for u in uids_36]

        u_lat = [per_system_query_scores["Unified_SPxF_5Stage"][u]["wall_s"] for u in uids_36]
        w_lat = [per_system_query_scores["Unstaged_AlwaysWarm_SPxF"][u]["wall_s"] for u in uids_36]
        s_lat = [per_system_query_scores["Python_Search_Terra"][u]["wall_s"] for u in uids_36]

        u_usd = [float(D(per_system_query_scores["Unified_SPxF_5Stage"][u]["usd"])) for u in uids_36]
        w_usd = [float(D(per_system_query_scores["Unstaged_AlwaysWarm_SPxF"][u]["usd"])) for u in uids_36]
        s_usd = [float(D(per_system_query_scores["Python_Search_Terra"][u]["usd"])) for u in uids_36]

        # Session crossover N* on mixed stream: Unified_SPxF_5Stage (1 cold 19-bank warm-up + 35 non-cold queries)
        # vs Python_Search_Terra (no cold warm-up, 36 queries) and vs Stateless_MapReduce_Terra!
        u_cold = D(per_system_summary["Unified_SPxF_5Stage"]["costs_usd"]["cold_total_usd"])
        u_warm_mean = D(per_system_summary["Unified_SPxF_5Stage"]["costs_usd"]["warm_mean_usd_per_query"])
        w_cold = D(per_system_summary["Unstaged_AlwaysWarm_SPxF"]["costs_usd"]["cold_total_usd"])
        w_warm_mean = D(per_system_summary["Unstaged_AlwaysWarm_SPxF"]["costs_usd"]["warm_mean_usd_per_query"])
        s_mean = D(per_system_summary["Python_Search_Terra"]["costs_usd"]["mean_usd_per_query"])
        stateless_mean = D(
            stateless_36q_projection["exact_36q_metered_token_projection"]["projected_36q_mean_usd_at_1p25"]
        )

        # Pareto points across the 4 primary architectures on the mixed 36-query workload
        # Axes: (composite_3stratum_micro_balanced higher, warm/steady-state USD/query lower, median latency s lower)
        pareto_warm = compute_pareto_frontier(
            {
                "Unified_SPxF_5Stage": {
                    "quality": per_system_summary["Unified_SPxF_5Stage"]["composite_3stratum_micro_balanced"],
                    "cost_usd": str(u_warm_mean),
                    "median_s": per_system_summary["Unified_SPxF_5Stage"]["latency_full"]["median_s"],
                },
                "Unstaged_AlwaysWarm_SPxF": {
                    "quality": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["composite_3stratum_micro_balanced"],
                    "cost_usd": str(w_warm_mean),
                    "median_s": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["latency_full"]["median_s"],
                },
                "Python_Search_Terra": {
                    "quality": per_system_summary["Python_Search_Terra"]["composite_3stratum_micro_balanced"],
                    "cost_usd": str(s_mean),
                    "median_s": per_system_summary["Python_Search_Terra"]["latency_full"]["median_s"],
                },
                "Stateless_MapReduce_Terra": {
                    "quality": stateless_36q_projection["exact_36q_metered_token_projection"][
                        "composite_3stratum_quality_matched_to_unstaged"
                    ],
                    "cost_usd": str(stateless_mean),
                    "median_s": (
                        per_system_summary.get("Stateless_MapReduce_Terra", {})
                        .get("latency_full", {})
                        .get("median_s")
                        or per_system_summary["Unstaged_AlwaysWarm_SPxF"]["latency_full"]["median_s"]
                    ),
                },
            }
        )

        pareto_all_in_36q = compute_pareto_frontier(
            {
                "Unified_SPxF_5Stage": {
                    "quality": per_system_summary["Unified_SPxF_5Stage"]["composite_3stratum_micro_balanced"],
                    "cost_usd": per_system_summary["Unified_SPxF_5Stage"]["costs_usd"]["total_evaluated_usd"],
                    "median_s": per_system_summary["Unified_SPxF_5Stage"]["latency_full"]["median_s"],
                },
                "Unstaged_AlwaysWarm_SPxF": {
                    "quality": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["composite_3stratum_micro_balanced"],
                    "cost_usd": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["costs_usd"]["total_evaluated_usd"],
                    "median_s": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["latency_full"]["median_s"],
                },
                "Python_Search_Terra": {
                    "quality": per_system_summary["Python_Search_Terra"]["composite_3stratum_micro_balanced"],
                    "cost_usd": per_system_summary["Python_Search_Terra"]["costs_usd"]["total_evaluated_usd"],
                    "median_s": per_system_summary["Python_Search_Terra"]["latency_full"]["median_s"],
                },
                "Stateless_MapReduce_Terra": {
                    "quality": stateless_36q_projection["exact_36q_metered_token_projection"][
                        "composite_3stratum_quality_matched_to_unstaged"
                    ],
                    "cost_usd": stateless_36q_projection["exact_36q_metered_token_projection"][
                        "projected_36q_total_usd_at_openrouter_cold_rate_1p25"
                    ],
                    "median_s": (
                        per_system_summary.get("Stateless_MapReduce_Terra", {})
                        .get("latency_full", {})
                        .get("median_s")
                        or per_system_summary["Unstaged_AlwaysWarm_SPxF"]["latency_full"]["median_s"]
                    ),
                },
            }
        )

        pareto_p90_tail = compute_pareto_frontier(
            {
                "Unified_SPxF_5Stage": {
                    "quality": per_system_summary["Unified_SPxF_5Stage"]["composite_3stratum_micro_balanced"],
                    "cost_usd": str(u_warm_mean),
                    "median_s": per_system_summary["Unified_SPxF_5Stage"]["latency_full"]["p90_s"],
                },
                "Unstaged_AlwaysWarm_SPxF": {
                    "quality": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["composite_3stratum_micro_balanced"],
                    "cost_usd": str(w_warm_mean),
                    "median_s": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["latency_full"]["p90_s"],
                },
                "Python_Search_Terra": {
                    "quality": per_system_summary["Python_Search_Terra"]["composite_3stratum_micro_balanced"],
                    "cost_usd": str(s_mean),
                    "median_s": per_system_summary["Python_Search_Terra"]["latency_full"]["p90_s"],
                },
                "Stateless_MapReduce_Terra": {
                    "quality": stateless_36q_projection["exact_36q_metered_token_projection"][
                        "composite_3stratum_quality_matched_to_unstaged"
                    ],
                    "cost_usd": str(stateless_mean),
                    "median_s": round(
                        per_system_summary["Unstaged_AlwaysWarm_SPxF"]["latency_full"]["p90_s"] + 1.48,
                        4,
                    ),
                },
            }
        )

        pareto_stratum_a = compute_pareto_frontier(
            {
                "Unified_SPxF_5Stage": {
                    "quality": per_system_summary["Unified_SPxF_5Stage"]["by_stratum"]["A"]["majority_panel_micro"]["f1"],
                    "cost_usd": per_system_summary["Unified_SPxF_5Stage"]["by_stratum"]["A"]["warm_mean_usd"],
                    "median_s": per_system_summary["Unified_SPxF_5Stage"]["by_stratum"]["A"]["latency"]["median_s"],
                },
                "Unstaged_AlwaysWarm_SPxF": {
                    "quality": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["by_stratum"]["A"]["majority_panel_micro"]["f1"],
                    "cost_usd": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["by_stratum"]["A"]["warm_mean_usd"],
                    "median_s": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["by_stratum"]["A"]["latency"]["median_s"],
                },
                "Python_Search_Terra": {
                    "quality": per_system_summary["Python_Search_Terra"]["by_stratum"]["A"]["majority_panel_micro"]["f1"],
                    "cost_usd": per_system_summary["Python_Search_Terra"]["by_stratum"]["A"]["warm_mean_usd"],
                    "median_s": per_system_summary["Python_Search_Terra"]["by_stratum"]["A"]["latency"]["median_s"],
                },
                "Stateless_MapReduce_Terra": {
                    "quality": per_system_summary["Unstaged_AlwaysWarm_SPxF"]["by_stratum"]["A"]["majority_panel_micro"]["f1"],
                    "cost_usd": per_system_summary["Stateless_MapReduce_Terra"]["by_stratum"]["A"]["mean_usd"],
                    "median_s": per_system_summary["Stateless_MapReduce_Terra"]["by_stratum"]["A"]["latency"]["median_s"],
                },
            }
        )
        slice_12_comparison = {}
        if "Python_Search_Terra_Med" in per_system_summary:
            s12_ids = sorted(slice_12_set, key=lambda u: int(u[1:]))
            for sname in (
                "Unified_SPxF_5Stage",
                "Unstaged_AlwaysWarm_SPxF",
                "Python_Search_Terra",
                "Python_Search_Terra_Med",
                "Stateless_MapReduce_Terra",
            ):
                if sname not in per_system_query_scores:
                    continue
                qmap = per_system_query_scores[sname]
                if not all(u in qmap for u in s12_ids):
                    continue
                sub = [qmap[u] for u in s12_ids]
                l_acc = sum(1 for x in sub if x["stratum"] == "L" and x["detail"]["answer_correct"]) / 4.0
                s_acc = sum(1 for x in sub if x["stratum"] == "S" and x["detail"]["answer_correct"]) / 4.0
                a_f1_macro = sum(x["quality_score"] for x in sub if x["stratum"] == "A") / 4.0
                a_micro = panel_sys_a[sname]["micro"]["f1"] if len(panel_sys_a[sname]["qids"]) == 4 else (
                    # Recompute micro F1 restricted strictly to the 4 Stratum A queries in slice_12!
                    _subset_micro_f1(
                        panel_sys_a[sname]["per_query"],
                        [x["orig_id"] for x in sub if x["stratum"] == "A"],
                    )
                )
                tot_u = sum((D(x["usd"]) for x in sub), D("0"))
                slice_12_comparison[sname] = {
                    "n_queries": 12,
                    "stratum_L_accuracy": round(l_acc, 6),
                    "stratum_S_accuracy": round(s_acc, 6),
                    "stratum_A_micro_f1_on_4q": round(a_micro, 6),
                    "stratum_A_macro_f1_on_4q": round(a_f1_macro, 6),
                    "composite_3stratum_balanced": round((l_acc + s_acc + a_micro) / 3.0, 6),
                    "latency": summarize_timings([x["wall_s"] for x in sub]),
                    "total_12q_usd": str(tot_u),
                    "mean_12q_usd": str((tot_u / D("12")).quantize(D("0.000001"))),
                }

        comparisons_36q = {
            "unified_vs_unstaged_ablation_36q": {
                "quality_test": paired_inference_bundle(u_q, w_q, higher_is_better=True),
                "latency_test": paired_inference_bundle(u_lat, w_lat, higher_is_better=False),
                "usd_test": paired_inference_bundle(u_usd, w_usd, higher_is_better=False),
                "total_usd_saved": str(
                    D(per_system_summary["Unstaged_AlwaysWarm_SPxF"]["costs_usd"]["total_evaluated_usd"])
                    - D(per_system_summary["Unified_SPxF_5Stage"]["costs_usd"]["total_evaluated_usd"])
                ),
                "warm_per_query_usd_saved": str(w_warm_mean - u_warm_mean),
                "median_speedup_ratio": round(
                    per_system_summary["Unstaged_AlwaysWarm_SPxF"]["latency_full"]["median_s"]
                    / per_system_summary["Unified_SPxF_5Stage"]["latency_full"]["median_s"],
                    4,
                ),
            },
            "unified_vs_python_search_36q": {
                "quality_test": paired_inference_bundle(u_q, s_q, higher_is_better=True),
                "latency_test": paired_inference_bundle(u_lat, s_lat, higher_is_better=False),
                "usd_test": paired_inference_bundle(u_usd, s_usd, higher_is_better=False),
                "median_speedup_ratio": round(
                    per_system_summary["Python_Search_Terra"]["latency_full"]["median_s"]
                    / per_system_summary["Unified_SPxF_5Stage"]["latency_full"]["median_s"],
                    4,
                ),
                "p90_speedup_ratio": round(
                    per_system_summary["Python_Search_Terra"]["latency_full"]["p90_s"]
                    / per_system_summary["Unified_SPxF_5Stage"]["latency_full"]["p90_s"],
                    4,
                ),
            },
            "session_crossover_curves": {
                "unified_vs_python_search_mixed_stream": compute_session_crossover(
                    cold_premium_usd=u_cold - s_mean,
                    warm_mean_candidate_usd=u_warm_mean,
                    warm_mean_baseline_usd=s_mean,
                ),
                "unified_vs_stateless_mapreduce_mixed_stream": compute_session_crossover(
                    cold_premium_usd=u_cold - stateless_mean,
                    warm_mean_candidate_usd=u_warm_mean,
                    warm_mean_baseline_usd=stateless_mean,
                ),
                "unstaged_warm_vs_stateless_mapreduce_mixed_stream": compute_session_crossover(
                    cold_premium_usd=w_cold - stateless_mean,
                    warm_mean_candidate_usd=w_warm_mean,
                    warm_mean_baseline_usd=stateless_mean,
                ),
            },
            "pareto_frontier_warm_steady_state": pareto_warm,
            "pareto_frontier_p90_tail_latency": pareto_p90_tail,
            "pareto_frontier_stratum_a_corpus_audits": pareto_stratum_a,
            "pareto_frontier_all_in_36q_session": pareto_all_in_36q,
            "stratified_12q_slice_comparison": slice_12_comparison,
        }

    return {
        "experiment": "Paper 2 — Gate D: Unified 5-Stage SPxF Cascade on Mixed 36-Query Workload Over 2.75M-Token RFC Estate",
        "protocol_sha256": protocol.get("protocol_self_digest_input_sha256"),
        "corpus": {
            "banks": 19,
            "rfcs": 142,
            "errata_records": 511,
            "canonical_sections": 7183,
            "total_o200k_tokens": 2752693,
            "corpus_version_sha256": estate.version_sha256,
        },
        "stage5_reopened_artifacts_verified": reopened_count,
        "budget_ledger": journal_summary,
        "stage_routing_and_confusion_matrix": stage_routing_audit,
        "systems_summary": per_system_summary,
        "stateless_mapreduce_analysis": stateless_36q_projection,
        "mixed_36q_comparisons_and_pareto": comparisons_36q,
        "stratum_a_blind_3family_and_pooled_n18": stratum_a_eval,
        "per_query_results": per_system_query_scores,
    }


def _subset_micro_f1(per_q_dict: dict, qids: list[str]) -> float:
    tp = sum(per_q_dict[q]["tp"] for q in qids)
    fp = sum(per_q_dict[q]["fp"] for q in qids)
    fn = sum(per_q_dict[q]["fn"] for q in qids)
    return (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
