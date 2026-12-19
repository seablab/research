"""Execute Study 2 v2.1 targeted follow-ups (Dec 2026):

1. `bm25_h1_binary`:
   Matched diagnostic follow-up on all 32 binary tasks (`20` on `arena_1m`, `12` on `arena_3m`)
   for both hosted frontier readers (`claude-sonnet-5.5` and `gpt-6-luna`).
   Holds prompts, output caps (512/1024), reasoning settings, Anthropic Hop-1 cache_control,
   20+20 unique chunk budget, Hop-2 Hybrid BGE+BM25 RRF retrieval, and scorer IDENTICAL to v2.0,
   changing ONLY Hop-1 ranking from Hybrid RRF (`top_k=20`) to Pure BM25 (`top_k=20`).
   Records exact wall-clock request-to-result timing and full-body span checks.

2. `cache_boundary`:
   12-call, 3-layout prefix-cache probe on `subq-savant-1.4` at the 64K tier
   (`scale_64k.txt`, `max_tokens=2048`, `reasoning_effort="low"`):
     - `multi_turn`:    [system, user(salt_L + corpus), assistant(ack), user("Task: " + q_i)]
     - `single_user`:   [system, user(salt_L + corpus + "\n\nTask: " + q_i)]
     - `system_prefix`: [system(sys_instr + "\n\n" + salt_L + corpus), user("Task: " + q_i)]
   Uses a distinct fixed salt per layout (`salt_L`), identical 4-question suffix set across
   all layouts (1 prime + 3 follow-up calls per layout), and contiguous per-layout blocks
   (`multi_turn -> single_user -> system_prefix`, 1s pacing) so each layout's prefix stays
   immediately hot on the upstream prefix cache without cross-layout eviction. Retains
   every receipt and any error.
"""
import argparse
import json
import os
import re
import sys
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from subq_bench.config import load_config
from subq_bench.gateway import BenchClient, ClientError
from subq_bench.guard import BudgetExceededError, BudgetGuard
from subq_bench.rag import (
    BM25Index,
    LiveDenseSearcher,
    chunk_document_bge_tokens,
    ensure_dense_doc_vectors,
    rrf_fuse,
)
from studies.study2_savant.run_study2 import (
    CONTRA_INSTRUCTION,
    SCALING_PROMPTS,
    _append_jsonl,
    _estimate_cost,
    _load_jsonl,
    _parse_json_object,
    _save_representative_example,
)
from studies.study2_savant.run_followups import (
    AGENTIC_ARMS,
    HOP1_PLANNER_INSTRUCTION,
    SYS_INSTR,
    _extract_followup_queries,
    _format_chunks,
)


def _check_binary_full_body(ctx: str, task: dict) -> dict:
    """Verify full-body span availability (not just closing `=== END RECORD ===` delimiters)."""
    doc_id = task["spec_id"]
    chg_id = task["patch_id"]
    sym = task["symbol"]
    sub = task["subsystem"]

    doc_m = re.search(rf"=== RECORD {re.escape(doc_id)} ===(.*?)=== END RECORD {re.escape(doc_id)} ===", ctx, flags=re.S)
    chg_m = re.search(rf"=== RECORD {re.escape(chg_id)} ===(.*?)=== END RECORD {re.escape(chg_id)} ===", ctx, flags=re.S)
    doc_body_ok = bool(doc_m and (sym in doc_m.group(1)) and (sub in doc_m.group(1)) and len(doc_m.group(1).strip()) >= 40)
    chg_body_ok = bool(chg_m and (sym in chg_m.group(1)) and len(chg_m.group(1).strip()) >= 40)
    return {
        "doc_id_present": doc_id in ctx,
        "chg_id_present": chg_id in ctx,
        "doc_full_body": doc_body_ok,
        "chg_full_body": chg_body_ok,
        "both_full_bodies": bool(doc_body_ok and chg_body_ok),
    }


def run_bm25_h1_binary(
    arm_id: str,
    base_arm_key: str,
    *,
    client: BenchClient,
    budget: BudgetGuard,
    artifacts_dir: str,
    corpora_dir: str,
    rag_cache_dir: str,
    out_dir: str,
    hop1_k: int = 20,
    hop2_new_k: int = 20,
):
    spec = AGENTIC_ARMS[base_arm_key]
    model = spec["model"]
    use_cc = spec["use_cache_control"]
    out_path = os.path.join(out_dir, f"{arm_id}.jsonl")
    rep_dir = os.path.join(out_dir, "representative_examples")
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}

    all_tasks = [
        t for t in _load_jsonl(os.path.join(artifacts_dir, "tasks.jsonl"))
        if t["family"] in ("subtle_contradiction", "no_contradiction_control")
    ]
    print(f"\n=== Study 2 v2.1 Follow-Up 1: Matched BM25-First Hop-1 (20+20) `{arm_id}` (binary tasks={len(all_tasks)}, resumed={len(done)}) ===")

    venv_py = os.path.join(REPO_ROOT, ".venv", "bin", "python")

    for aid in ("arena_1m", "arena_3m"):
        atasks = [t for t in all_tasks if t["arena_id"] == aid]
        if all(f"pareto_bm25h1:{t['task_id']}" in done for t in atasks):
            print(f"  [{arm_id} {aid}] already complete ({len(atasks)}/{len(atasks)})")
            continue

        text = open(os.path.join(corpora_dir, f"{aid}.txt"), "r", encoding="utf-8").read()
        chunks, cstats = chunk_document_bge_tokens(
            text,
            venv_python=venv_py,
            max_wordpieces=384,
            overlap_wordpieces=64,
            hard_limit=510,
            cache_path=os.path.join(rag_cache_dir, f"bge_chunks_{aid}.json"),
        )
        assert cstats["n_over_hard_limit"] == 0, cstats
        bm25 = BM25Index(chunks)
        npy_path = os.path.join(rag_cache_dir, f"doc_vecs_bge_{aid}.npy")
        ensure_dense_doc_vectors(chunks, venv_python=venv_py, npy_path=npy_path)
        searcher = LiveDenseSearcher(venv_python=venv_py, npy_path=npy_path)

        try:
            for idx, t in enumerate(atasks):
                tid = t["task_id"]
                ekey = f"pareto_bm25h1:{tid}"
                if ekey in done:
                    continue
                budget.check(projected_next_usd=0.12)
                wall_t0 = time.monotonic()

                # --- HOP 1 RETRIEVAL: PURE BM25 (top_k = 20) ---
                t_r1 = time.monotonic()
                bm1 = bm25.search(t["query"], top_k=hop1_k)
                hop1_idxs = sorted({i for i, _ in bm1})
                hop1_ctx = _format_chunks(chunks, hop1_idxs)
                hop1_ret_ms = round((time.monotonic() - t_r1) * 1000.0, 2)

                ev_truth = t.get("evidence_ids") or []
                hop1_found = [eid for eid in ev_truth if eid in hop1_ctx]
                hop1_recall = round(len(hop1_found) / len(ev_truth), 4) if ev_truth else 1.0
                hop1_body = _check_binary_full_body(hop1_ctx, t)

                # --- HOP 1 LLM PLANNER (FROZEN IDENTICAL TO v2.0) ---
                hop1_prefix = "Initial retrieved repository passages (Hop 1):\n\n" + hop1_ctx
                hop1_suffix = "\n\nAudit Task:\n" + t["query"] + "\n\n" + HOP1_PLANNER_INSTRUCTION
                if use_cc:
                    h1_user = [
                        {"type": "text", "text": hop1_prefix, "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": hop1_suffix},
                    ]
                else:
                    h1_user = hop1_prefix + hop1_suffix

                h1_body = {
                    "model": model,
                    "messages": [{"role": "system", "content": SYS_INSTR}, {"role": "user", "content": h1_user}],
                    **spec["hop1_extra"],
                }

                try:
                    h1_reply, h1_meta = client.chat(
                        h1_body, stream=True, run_name=f"s2v21-{arm_id}-h1-{aid}", timeout=240, max_retries=4
                    )
                except ClientError as e:
                    rec = {
                        "eval_key": ekey, "section": "pareto_bm25h1", "arm_id": arm_id, "model": model,
                        "mode": "agentic_rag_bm25h1", "arena_id": aid, "task_id": tid, "family": t["family"],
                        "status": "error", "stage": "hop1", "error_status": e.status,
                        "error_code": e.code, "error_message": e.message[:300],
                        "attempts": (e.detail or {}).get("attempts"),
                    }
                    _append_jsonl(out_path, rec, lock)
                    print(f"    [{arm_id}] {tid} HOP1 ERROR: {e}")
                    continue

                h1_raw = (h1_reply["choices"][0]["message"].get("content") or "").strip()
                h1_parsed = _parse_json_object(h1_raw)
                h1_usage = h1_reply.get("usage") or {}
                h1_cost = _estimate_cost(model, h1_usage, is_local=False)
                budget.add_estimate(h1_cost)

                sufficient, followup_queries = _extract_followup_queries(h1_parsed)

                # --- HOP 2 DYNAMIC HYBRID RETRIEVAL (FROZEN IDENTICAL TO v2.0) ---
                hop2_ret_ms = 0.0
                hop2_new_idxs = []
                if followup_queries:
                    t_r2 = time.monotonic()
                    dense_lists, _ = searcher.search_many(followup_queries, top_k=80)
                    per_q_fused = []
                    for qi, fq in enumerate(followup_queries):
                        bm2 = bm25.search(fq, top_k=80)
                        per_q_fused.append(rrf_fuse([bm2, dense_lists[qi]], k=60, top_k=50))
                    merged_hop2 = rrf_fuse(per_q_fused, k=60, top_k=80)
                    hop1_set = set(hop1_idxs)
                    for doc_idx, _ in merged_hop2:
                        if doc_idx not in hop1_set:
                            hop2_new_idxs.append(doc_idx)
                            if len(hop2_new_idxs) >= hop2_new_k:
                                break
                    hop2_new_idxs.sort()
                    hop2_ret_ms = round((time.monotonic() - t_r2) * 1000.0, 2)

                hop2_ctx = _format_chunks(chunks, hop2_new_idxs) if hop2_new_idxs else ""
                combined_ctx = hop1_ctx + ("\n\n" + hop2_ctx if hop2_ctx else "")
                all_found = [eid for eid in ev_truth if eid in combined_ctx]
                all_recall = round(len(all_found) / len(ev_truth), 4) if ev_truth else 1.0
                final_body = _check_binary_full_body(combined_ctx, t)
                total_wp = sum(int(chunks[i].get("wordpieces") or 0) for i in (hop1_idxs + hop2_new_idxs))

                # --- HOP 2 FINAL SYNTHESIS (FROZEN IDENTICAL TO v2.0) ---
                budget.check(projected_next_usd=0.10)
                h2_tail = (
                    ("\n\nAdditional retrieved repository passages (Hop 2):\n\n" + hop2_ctx if hop2_ctx else "")
                    + "\n\nAudit Task:\n" + t["query"] + "\n\n" + CONTRA_INSTRUCTION
                )
                if use_cc:
                    h2_user = [
                        {"type": "text", "text": hop1_prefix, "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": h2_tail},
                    ]
                else:
                    h2_user = hop1_prefix + h2_tail

                h2_body = {
                    "model": model,
                    "messages": [{"role": "system", "content": SYS_INSTR}, {"role": "user", "content": h2_user}],
                    **spec["hop2_extra"],
                }

                try:
                    h2_reply, h2_meta = client.chat(
                        h2_body, stream=True, run_name=f"s2v21-{arm_id}-h2-{aid}", timeout=300, max_retries=4
                    )
                except ClientError as e:
                    rec = {
                        "eval_key": ekey, "section": "pareto_bm25h1", "arm_id": arm_id, "model": model,
                        "mode": "agentic_rag_bm25h1", "arena_id": aid, "task_id": tid, "family": t["family"],
                        "status": "error", "stage": "hop2", "error_status": e.status,
                        "error_code": e.code, "error_message": e.message[:300],
                        "attempts": (e.detail or {}).get("attempts"),
                    }
                    _append_jsonl(out_path, rec, lock)
                    print(f"    [{arm_id}] {tid} HOP2 ERROR: {e}")
                    continue

                wall_e2e_s = round(time.monotonic() - wall_t0, 3)
                h2_raw = (h2_reply["choices"][0]["message"].get("content") or "").strip()
                h2_parsed = _parse_json_object(h2_raw)
                h2_usage = h2_reply.get("usage") or {}
                h2_cost = _estimate_cost(model, h2_usage, is_local=False)
                budget.add_estimate(h2_cost)

                total_cost = round(h1_cost + h2_cost, 6)
                total_elapsed_s = round(
                    (h1_meta.get("elapsed_s") or 0.0)
                    + (hop1_ret_ms + hop2_ret_ms) / 1000.0
                    + (h2_meta.get("elapsed_s") or 0.0),
                    3,
                )
                total_pt = int(h1_usage.get("prompt_tokens") or 0) + int(h2_usage.get("prompt_tokens") or 0)
                total_ct = int(h1_usage.get("completion_tokens") or 0) + int(h2_usage.get("completion_tokens") or 0)
                h2_cached = int((h2_usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                first_ok = bool(h1_meta.get("first_attempt_ok", True) and h2_meta.get("first_attempt_ok", True))

                rec = {
                    "eval_key": ekey,
                    "section": "pareto_bm25h1",
                    "arm_id": arm_id,
                    "model": model,
                    "returned_model": h2_meta.get("returned_model") or h1_meta.get("returned_model"),
                    "mode": "agentic_rag_bm25h1",
                    "arena_id": aid,
                    "task_id": tid,
                    "family": t["family"],
                    "max_tokens": spec["hop2_extra"].get("max_tokens"),
                    "parsed": h2_parsed,
                    "parsed_ok": isinstance(h2_parsed, dict),
                    "raw_text": h2_raw,
                    "retrieval": {
                        "retriever": "agentic_2hop_bm25_h1_hybrid_h2",
                        "hop1_k": hop1_k,
                        "hop2_new_k": len(hop2_new_idxs),
                        "total_chunks": len(hop1_idxs) + len(hop2_new_idxs),
                        "hop1_chunk_ids": hop1_idxs,
                        "hop2_new_chunk_ids": hop2_new_idxs,
                        "hop1_sufficient_claimed": sufficient,
                        "followup_queries": followup_queries,
                        "hop1_evidence_found": hop1_found,
                        "hop1_evidence_recall": hop1_recall,
                        "hop1_full_body": hop1_body,
                        "evidence_found": all_found,
                        "evidence_recall": all_recall,
                        "final_full_body": final_body,
                        "hop1_retrieval_ms": hop1_ret_ms,
                        "hop2_retrieval_ms": hop2_ret_ms,
                        "retrieval_ms": round(hop1_ret_ms + hop2_ret_ms, 2),
                        "context_chars": len(combined_ctx),
                        "context_wordpieces": total_wp,
                    },
                    "hop1": {
                        "elapsed_s": h1_meta.get("elapsed_s"),
                        "ttft_s": h1_meta.get("ttft_s"),
                        "cost_usd": round(h1_cost, 6),
                        "raw_text": h1_raw,
                        "usage": h1_usage,
                        "attempts": h1_meta.get("attempts"),
                    },
                    "hop2": {
                        "elapsed_s": h2_meta.get("elapsed_s"),
                        "ttft_s": h2_meta.get("ttft_s"),
                        "cost_usd": round(h2_cost, 6),
                        "cached_tokens": h2_cached,
                        "usage": h2_usage,
                        "attempts": h2_meta.get("attempts"),
                    },
                    "ttft_s": h1_meta.get("ttft_s"),
                    "elapsed_s": total_elapsed_s,
                    "wall_e2e_s": wall_e2e_s,
                    "visible_stream_tok_per_s": h2_meta.get("visible_stream_tok_per_s"),
                    "output_tok_per_s": h2_meta.get("output_tok_per_s"),
                    "started_utc": h1_meta.get("started_utc"),
                    "finished_utc": h2_meta.get("finished_utc"),
                    "n_attempts": int(h1_meta.get("n_attempts", 1)) + int(h2_meta.get("n_attempts", 1)) - 1,
                    "first_attempt_ok": first_ok,
                    "usage": {"prompt_tokens": total_pt, "completion_tokens": total_ct, "total_tokens": total_pt + total_ct},
                    "cost_usd": total_cost,
                    "status": "ok",
                }
                _save_representative_example(
                    rep_dir, arm_id,
                    {"model": model, "hop1_retriever": "bm25_top20", "hop2_retriever": "hybrid_bge_bm25_rrf_new20", "hop1_extra": spec["hop1_extra"], "hop2_extra": spec["hop2_extra"], "task_id": tid, "query": t["query"]},
                    {"returned_model": rec["returned_model"], "hop1_raw": h1_raw, "followup_queries": followup_queries, "hop2_raw": h2_raw, "parsed": h2_parsed, "usage": rec["usage"], "wall_e2e_s": wall_e2e_s},
                )
                _append_jsonl(out_path, rec, lock)
                done.add(ekey)
                print(
                    f"    [{arm_id}] {idx+1:2d}/{len(atasks)} {tid:24s} "
                    f"h1_doc={int(hop1_body['doc_full_body'])} both_body={int(final_body['both_full_bodies'])} "
                    f"wall={wall_e2e_s:5.2f}s cost=${total_cost:.4f} parsed={rec['parsed_ok']}"
                )
        finally:
            searcher.close()


def run_cache_boundary_probe(
    *,
    client: BenchClient,
    budget: BudgetGuard,
    corpora_dir: str,
    out_path: str,
):
    """Counterbalanced 12-call (3 layouts x [1 prime + 3 post-prime]) 64K prefix-cache probe."""
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}
    corpus_text = open(os.path.join(corpora_dir, "scale_64k.txt"), "r", encoding="utf-8").read()
    sys_msg = "You are a precise repository analyst. Keep answers concise (120-160 words)."

    run_nonce = f"{int(time.time())}-{os.urandom(3).hex()}"
    salts = {
        "single_user": f"[CACHE_BOUNDARY_PROBE layout=single_user nonce={run_nonce}]\n",
        "system_prefix": f"[CACHE_BOUNDARY_PROBE layout=system_prefix nonce={run_nonce}]\n",
        "multi_turn": f"[CACHE_BOUNDARY_PROBE layout=multi_turn nonce={run_nonce}]\n",
    }
    questions = SCALING_PROMPTS[:4]  # Identical 4-question suffix set across all 3 layouts

    # Contiguous per-layout blocks (prime + 3 immediate post-prime calls within seconds)
    # so KV-cache TTL expiration cannot confound any layout, ordered single_user -> multi_turn -> system_prefix
    # (running system_prefix last because 64K system messages exhibited 90-120s upstream stalls on Dec 9).
    layout_schedule = ["multi_turn", "single_user", "system_prefix"]

    print(f"\n=== Study 2 v2.1 Follow-Up 2: 12-Call 64K Cache-Boundary Probe (3 layouts x [1 prime + 3 warm], resumed={len(done)}) ===")

    for order_pos, layout in enumerate(layout_schedule):
        for round_idx in range(4):
            phase = "prime" if round_idx == 0 else f"warm_{round_idx}"
            q = questions[round_idx]
            ekey = f"cache_boundary:64K:{layout}:{phase}"
            if ekey in done:
                continue
            budget.check(projected_next_usd=0.02)
            salted_doc = salts[layout] + corpus_text
            if layout == "single_user":
                messages = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": salted_doc + f"\n\nTask #{round_idx+1}: " + q},
                ]
            elif layout == "system_prefix":
                messages = [
                    {"role": "system", "content": sys_msg + "\n\n" + salted_doc},
                    {"role": "user", "content": f"Task #{round_idx+1}: " + q},
                ]
            elif layout == "multi_turn":
                messages = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": salted_doc},
                    {"role": "assistant", "content": "Repository snapshot loaded. Ready for your analysis task."},
                    {"role": "user", "content": f"Task #{round_idx+1}: " + q},
                ]
            else:
                raise ValueError(layout)

            body = {
                "model": "subq-savant-1.4",
                "messages": messages,
                "reasoning_effort": "low",
                "max_tokens": 2048,
            }
            wall_t0 = time.monotonic()
            try:
                reply, meta = client.chat(
                    body, stream=True, run_name=f"s2v21-cache-{layout}-{phase}", timeout=90, max_retries=1
                )
                wall_s = round(time.monotonic() - wall_t0, 3)
                usage = reply.get("usage") or {}
                cost = _estimate_cost("subq-savant-1.4", usage, is_local=False)
                budget.add_estimate(cost)
                pt = int(usage.get("prompt_tokens") or 0)
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                rec = {
                    "eval_key": ekey,
                    "section": "cache_boundary",
                    "tier": "64K",
                    "layout": layout,
                    "round_idx": round_idx,
                    "order_pos": order_pos,
                    "phase": phase,
                    "is_post_prime": round_idx > 0,
                    "model": "subq-savant-1.4",
                    "returned_model": meta.get("returned_model"),
                    "max_tokens": 2048,
                    "reasoning_effort": "low",
                    "prompt_tokens": pt,
                    "cached_tokens": cached,
                    "cache_hit_fraction": round(cached / max(1, pt), 6),
                    "completion_tokens": ct,
                    "reasoning_tokens": rtok,
                    "visible_tokens": max(0, ct - rtok),
                    "ttft_s": meta.get("ttft_s"),
                    "first_content_s": meta.get("first_content_s"),
                    "elapsed_s": meta.get("elapsed_s"),
                    "wall_e2e_s": wall_s,
                    "reasoning_streamed": meta.get("reasoning_streamed"),
                    "started_utc": meta.get("started_utc"),
                    "finished_utc": meta.get("finished_utc"),
                    "n_attempts": meta.get("n_attempts", 1),
                    "first_attempt_ok": meta.get("first_attempt_ok", True),
                    "attempts": meta.get("attempts"),
                    "raw_text": raw_txt,
                    "usage": usage,
                    "cost_usd": round(cost, 6),
                    "status": "ok",
                }
                print(
                    f"    [{layout:13s} {phase:6s}] pt={pt:,} cached={cached:,} "
                    f"({100*rec['cache_hit_fraction']:5.2f}%) ttft={rec['ttft_s']}s wall={wall_s}s cost=${cost:.5f}"
                )
            except ClientError as e:
                rec = {
                    "eval_key": ekey,
                    "section": "cache_boundary",
                    "tier": "64K",
                    "layout": layout,
                    "round_idx": round_idx,
                    "order_pos": order_pos,
                    "phase": phase,
                    "is_post_prime": round_idx > 0,
                    "model": "subq-savant-1.4",
                    "status": "timeout_or_error",
                    "error_status": e.status,
                    "error_code": e.code,
                    "error_message": e.message[:300],
                    "attempts": (e.detail or {}).get("attempts"),
                }
                print(f"    [{layout:13s} {phase:6s}] ERROR: {e}")
            _append_jsonl(out_path, rec, lock)
            if rec["status"] == "ok":
                done.add(ekey)
            time.sleep(1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=["bm25_h1_binary", "cache_boundary", "all"], default="all")
    ap.add_argument("--cap-usd", type=float, default=6.0)
    args = ap.parse_args()

    cfg = load_config(REPO_ROOT)
    client = BenchClient(cfg.base_url, cfg.api_key, ca_file=cfg.ca_file, run_header=cfg.run_header, key_status_path=cfg.key_status_path)
    budget = BudgetGuard(client, cap_usd=args.cap_usd)

    artifacts_dir = os.path.join(REPO_ROOT, "studies", "study2_savant", "artifacts")
    corpora_dir = os.path.join(REPO_ROOT, "corpora_cache", "study2_corpora")
    rag_cache_dir = os.path.join(REPO_ROOT, "corpora_cache", "study2_rag")
    out_dir = os.path.join(REPO_ROOT, "private_runs", "study2")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Study 2 v2.1 targeted follow-ups starting | baseline_spend=${budget.baseline_spend_usd:.4f} | cap=+${args.cap_usd:.2f}")

    if args.section in ("cache_boundary", "all"):
        run_cache_boundary_probe(
            client=client,
            budget=budget,
            corpora_dir=corpora_dir,
            out_path=os.path.join(out_dir, "savant-1.4-cache-boundary.jsonl"),
        )

    if args.section in ("bm25_h1_binary", "all"):
        for arm_id, base_key in [
            ("gpt-6-luna-agentic-bm25h1", "gpt-6-luna-agentic-rag"),
            ("claude-sonnet-5.5-agentic-bm25h1", "claude-sonnet-5.5-agentic-rag"),
        ]:
            run_bm25_h1_binary(
                arm_id,
                base_key,
                client=client,
                budget=budget,
                artifacts_dir=artifacts_dir,
                corpora_dir=corpora_dir,
                rag_cache_dir=rag_cache_dir,
                out_dir=out_dir,
            )

    final_delta = budget.refresh_live_spend()
    print(f"\nStudy 2 v2.1 targeted follow-ups complete | additional_spend=${final_delta:.4f}")


if __name__ == "__main__":
    main()
