"""Study 2 follow-up experiments:

1. `savant_headroom`:
   Matched complete 10/10 `max_tokens=2048` vs `max_tokens=8192` headroom comparison on `arena_1m`
   diffuse tasks (same session, warm prefix cache, measuring hidden-reasoning starvation cleanly).

2. `agentic_rag`:
   2-hop iterative Hybrid Dense (`BAAI/bge-small-en-v1.5`, 0%-truncation BGE token-aware chunks) +
   BM25 RRF RAG across ALL 48 tasks (`arena_1m` + `arena_3m`) using the exact same 40-chunk unique
   reading ceiling as 1-hop RAG (20 Hop-1 chunks + up to 20 newly discovered Hop-2 chunks; clearly
   documenting that Hop-2 is a second inference call over Hop-1 + Hop-2):
     - `gpt-6-luna-agentic-rag`
     - `claude-sonnet-5.5-agentic-rag` (Anthropic ephemeral cache on Hop-1 chunk block)
     - `qwen3.6-35b-local-agentic-rag` (local open-weight GPU, gated by shared-GPU calendar)
"""
import argparse
import json
import os
import sys
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from subq_bench.config import load_config
from subq_bench.gateway import BenchClient, ClientError
from subq_bench.guard import BudgetExceededError, BudgetGuard, GpuCalendarGuard, GpuUnavailableError
from subq_bench.rag import (
    BM25Index,
    LiveDenseSearcher,
    chunk_document_bge_tokens,
    ensure_dense_doc_vectors,
    rrf_fuse,
)
from studies.study2_savant.run_study2 import (
    CONTRA_INSTRUCTION,
    DIFFUSE_INSTRUCTION,
    _append_jsonl,
    _estimate_cost,
    _load_jsonl,
    _parse_json_object,
    _save_representative_example,
)


SYS_INSTR = (
    "You are a precise software architecture auditor analyzing a codebase and its git commit history. "
    "Base your answer strictly on the provided repository text. Output valid JSON only."
)

HOP1_PLANNER_INSTRUCTION = (
    "You are performing Step 1 (evidence discovery) of a 2-step repository audit.\n"
    "Inspect the initial retrieved passages and the audit task above.\n"
    "If the retrieved passages already contain ALL evidence needed to answer completely and verify every claim "
    "(including both the `DOC-...` design record AND its matching `CHG-...` change record via the internal `_fn_...` symbol, "
    "or ALL merged `ENGINEERING REVISION` notes for the metric), return:\n"
    '{"sufficient": true, "followup_queries": []}\n'
    "Otherwise, return 1 to 3 concise, targeted follow-up search queries to retrieve the missing evidence "
    "(for example: the exact internal handler symbol `_fn_...` named in the `DOC-...` record, or specific technical "
    "synonym terms for missing engineering revisions):\n"
    '{"sufficient": false, "followup_queries": ["<query 1>", "<query 2>"]}\n'
    "Return ONLY valid JSON."
)


AGENTIC_ARMS = {
    "gpt-6-luna-agentic-rag": {
        "model": "openai/gpt-6-luna",
        "is_local": False,
        "use_cache_control": False,
        "hop1_extra": {"reasoning": {"effort": "low"}, "max_tokens": 512},
        "hop2_extra": {"reasoning": {"effort": "low"}, "max_tokens": 1024},
    },
    "claude-sonnet-5.5-agentic-rag": {
        "model": "anthropic/claude-sonnet-5.5",
        "is_local": False,
        "use_cache_control": True,
        "hop1_extra": {"reasoning": {"effort": "low"}, "max_tokens": 512},
        "hop2_extra": {"reasoning": {"effort": "low"}, "max_tokens": 1024},
    },
    "qwen3.6-35b-local-agentic-rag": {
        "model": "qwen3.6-35b-a3b-fp8",
        "is_local": True,
        "use_cache_control": False,
        "hop1_extra": {"chat_template_kwargs": {"enable_thinking": True}, "max_tokens": 4096, "temperature": 0.0},
        "hop2_extra": {"chat_template_kwargs": {"enable_thinking": True}, "max_tokens": 8192, "temperature": 0.0},
    },
}


def run_savant_headroom(
    *,
    client: BenchClient,
    budget: BudgetGuard,
    artifacts_dir: str,
    corpora_dir: str,
    out_path: str,
    regimes: list[tuple[str, str, int]],
    arenas: list[str],
):
    """Run complete matched `max_tokens` headroom ablation across diffuse tasks."""
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}
    tasks = [
        t for t in _load_jsonl(os.path.join(artifacts_dir, "tasks.jsonl"))
        if t["family"] == "diffuse_aggregation" and t["arena_id"] in arenas
    ]
    print(f"\n=== Savant 1.4 Reality Check Follow-Up A: subq-savant-1.4 Headroom Ablation (tasks={len(tasks)}, regimes={len(regimes)}, resumed={len(done)}) ===")

    for aid in arenas:
        doc = open(os.path.join(corpora_dir, f"{aid}.txt"), "r", encoding="utf-8").read()
        atasks = [t for t in tasks if t["arena_id"] == aid]
        for regime_id, effort, max_toks in regimes:
            print(f"\n  [{aid}] regime={regime_id} (reasoning_effort={effort}, max_tokens={max_toks})")
            for idx, t in enumerate(atasks):
                ekey = f"ablation:{regime_id}:{t['task_id']}"
                if ekey in done:
                    continue
                budget.check(projected_next_usd=(0.35 if aid == "arena_3m" else 0.10))
                messages = [
                    {"role": "system", "content": SYS_INSTR},
                    {"role": "user", "content": doc},
                    {"role": "assistant", "content": "Repository corpus loaded. Ready for audit questions."},
                    {"role": "user", "content": "Audit Task:\n" + t["query"] + "\n\n" + DIFFUSE_INSTRUCTION},
                ]
                body = {
                    "model": "subq-savant-1.4",
                    "messages": messages,
                    "reasoning_effort": effort,
                    "max_tokens": max_toks,
                }
                try:
                    reply, meta = client.chat(
                        body, stream=True, run_name=f"s2v2-ablation-{regime_id}-{aid}", timeout=360, max_retries=4
                    )
                    raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                    parsed = _parse_json_object(raw_txt)
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost("subq-savant-1.4", usage, is_local=False)
                    budget.add_estimate(cost)
                    rec = {
                        "eval_key": ekey,
                        "section": "savant_ablation",
                        "regime_id": regime_id,
                        "reasoning_effort": effort,
                        "max_tokens": max_toks,
                        "model": "subq-savant-1.4",
                        "returned_model": meta.get("returned_model"),
                        "mode": "full_context",
                        "arena_id": aid,
                        "task_id": t["task_id"],
                        "family": t["family"],
                        "parsed": parsed,
                        "parsed_ok": isinstance(parsed, dict),
                        "raw_text": raw_txt,
                        "ttft_s": meta.get("ttft_s"),
                        "first_content_s": meta.get("first_content_s"),
                        "elapsed_s": meta.get("elapsed_s"),
                        "visible_stream_tok_per_s": meta.get("visible_stream_tok_per_s"),
                        "output_tok_per_s": meta.get("output_tok_per_s"),
                        "started_utc": meta.get("started_utc"),
                        "finished_utc": meta.get("finished_utc"),
                        "n_attempts": meta.get("n_attempts", 1),
                        "first_attempt_ok": meta.get("first_attempt_ok", True),
                        "attempts": meta.get("attempts"),
                        "usage": usage,
                        "cost_usd": round(cost, 6),
                        "status": "ok",
                    }
                    _append_jsonl(out_path, rec, lock)
                    done.add(ekey)
                    pt = int(usage.get("prompt_tokens") or 0)
                    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                    rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                    ct = int(usage.get("completion_tokens") or 0)
                    exact = (
                        isinstance(parsed, dict)
                        and parsed.get("net_delta") == t["truth_net_delta"]
                        and parsed.get("event_count") == t["truth_event_count"]
                    )
                    print(
                        f"    {idx+1:2d}/{len(atasks)} {t['task_id']:20s} tok={pt:,} cached={cached:,} "
                        f"ct={ct:4d} rtok={rtok:4d} e2e={rec['elapsed_s']}s cost=${cost:.4f} "
                        f"parsed={rec['parsed_ok']} exact={exact}"
                    )
                except ClientError as e:
                    rec = {
                        "eval_key": ekey, "section": "savant_ablation", "regime_id": regime_id,
                        "reasoning_effort": effort, "max_tokens": max_toks, "model": "subq-savant-1.4",
                        "arena_id": aid, "task_id": t["task_id"], "family": t["family"],
                        "status": "error", "error_status": e.status, "error_code": e.code,
                        "error_message": e.message[:300], "attempts": (e.detail or {}).get("attempts"),
                    }
                    _append_jsonl(out_path, rec, lock)
                    print(f"    {idx+1:2d}/{len(atasks)} {t['task_id']:20s} ERROR: {e}")

        print(f"  [ablation {aid}] live_delta=${budget.refresh_live_spend():.4f}")


def _format_chunks(chunks: list[dict], idxs: list[int]) -> str:
    return "\n\n".join(
        f"--- RETRIEVED CHUNK #{i} (depth={chunks[i]['depth_frac']:.2f}) ---\n{chunks[i]['text']}"
        for i in idxs
    )


def _extract_followup_queries(parsed: dict | None) -> tuple[bool, list[str]]:
    if not isinstance(parsed, dict):
        return False, []
    suff = bool(parsed.get("sufficient", False))
    raw_q = parsed.get("followup_queries") or []
    if not isinstance(raw_q, list):
        return suff, []
    cleaned = []
    seen = set()
    for q in raw_q:
        s = str(q or "").strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            cleaned.append(s[:220])
        if len(cleaned) >= 3:
            break
    return suff, cleaned


def run_agentic_rag_arm(
    arm_id: str,
    *,
    client: BenchClient,
    budget: BudgetGuard,
    gpu_guard: GpuCalendarGuard,
    artifacts_dir: str,
    corpora_dir: str,
    rag_cache_dir: str,
    out_dir: str,
    arenas: list[str],
    hop1_k: int = 20,
    hop2_new_k: int = 20,
):
    spec = AGENTIC_ARMS[arm_id]
    model = spec["model"]
    is_local = spec["is_local"]
    use_cc = spec["use_cache_control"]
    out_path = os.path.join(out_dir, f"{arm_id}.jsonl")
    rep_dir = os.path.join(out_dir, "representative_examples")
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}

    all_tasks = [t for t in _load_jsonl(os.path.join(artifacts_dir, "tasks.jsonl")) if t["arena_id"] in arenas]
    print(f"\n=== Savant 1.4 Reality Check Follow-Up B: 2-Hop Agentic BGE Hybrid RAG `{arm_id}` (tasks={len(all_tasks)}, resumed={len(done)}) ===")

    venv_py = os.path.join(REPO_ROOT, ".venv", "bin", "python")

    for aid in arenas:
        atasks = [t for t in all_tasks if t["arena_id"] == aid]
        if all(f"pareto:{t['task_id']}" in done for t in atasks):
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
        dense_pre = json.load(open(os.path.join(rag_cache_dir, f"dense_bge_{aid}.json"), "r", encoding="utf-8"))
        npy_path = os.path.join(rag_cache_dir, f"doc_vecs_bge_{aid}.npy")
        ensure_dense_doc_vectors(chunks, venv_python=venv_py, npy_path=npy_path)
        searcher = LiveDenseSearcher(venv_python=venv_py, npy_path=npy_path)

        try:
            for idx, t in enumerate(atasks):
                tid = t["task_id"]
                ekey = f"pareto:{tid}"
                if ekey in done:
                    continue
                if is_local:
                    gpu_guard.ensure_available(model)
                else:
                    budget.check(projected_next_usd=0.12)

                # --- HOP 1 RETRIEVAL (Hybrid BGE + BM25 RRF, top_k=hop1_k=20) ---
                t_r1 = time.monotonic()
                bm1 = bm25.search(t["query"], top_k=80)
                dn1 = [(int(i), float(s)) for i, s in dense_pre["rankings"][tid]]
                hyb1 = rrf_fuse([bm1, dn1], k=60, top_k=hop1_k)
                hop1_idxs = sorted({i for i, _ in hyb1})
                hop1_ctx = _format_chunks(chunks, hop1_idxs)
                hop1_ret_ms = round((time.monotonic() - t_r1) * 1000.0 + float((dense_pre.get("timing") or {}).get("per_query_ms") or 0.0), 2)

                ev_truth = t.get("evidence_ids") or []
                hop1_found = [eid for eid in ev_truth if eid in hop1_ctx]
                hop1_recall = round(len(hop1_found) / len(ev_truth), 4) if ev_truth else 1.0

                # --- HOP 1 LLM PLANNER ---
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
                        h1_body, stream=True, run_name=f"s2v2-{arm_id}-h1-{aid}", timeout=240, max_retries=(0 if is_local else 4)
                    )
                except ClientError as e:
                    rec = {
                        "eval_key": ekey, "section": "pareto", "arm_id": arm_id, "model": model,
                        "mode": "agentic_rag", "arena_id": aid, "task_id": tid, "family": t["family"],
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
                h1_cost = _estimate_cost(model, h1_usage, is_local=is_local)
                if not is_local:
                    budget.add_estimate(h1_cost)

                sufficient, followup_queries = _extract_followup_queries(h1_parsed)

                # --- HOP 2 DYNAMIC HYBRID RETRIEVAL ---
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
                total_wp = sum(int(chunks[i].get("wordpieces") or 0) for i in (hop1_idxs + hop2_new_idxs))

                # --- HOP 2 FINAL SYNTHESIS ---
                if is_local:
                    gpu_guard.ensure_available(model)
                else:
                    budget.check(projected_next_usd=0.10)

                fmt_instr = DIFFUSE_INSTRUCTION if t["family"] == "diffuse_aggregation" else CONTRA_INSTRUCTION
                h2_tail = (
                    ("\n\nAdditional retrieved repository passages (Hop 2):\n\n" + hop2_ctx if hop2_ctx else "")
                    + "\n\nAudit Task:\n" + t["query"] + "\n\n" + fmt_instr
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
                        h2_body, stream=True, run_name=f"s2v2-{arm_id}-h2-{aid}", timeout=300, max_retries=(0 if is_local else 4)
                    )
                except ClientError as e:
                    rec = {
                        "eval_key": ekey, "section": "pareto", "arm_id": arm_id, "model": model,
                        "mode": "agentic_rag", "arena_id": aid, "task_id": tid, "family": t["family"],
                        "status": "error", "stage": "hop2", "error_status": e.status,
                        "error_code": e.code, "error_message": e.message[:300],
                        "attempts": (e.detail or {}).get("attempts"),
                    }
                    _append_jsonl(out_path, rec, lock)
                    print(f"    [{arm_id}] {tid} HOP2 ERROR: {e}")
                    continue

                h2_raw = (h2_reply["choices"][0]["message"].get("content") or "").strip()
                h2_parsed = _parse_json_object(h2_raw)
                h2_usage = h2_reply.get("usage") or {}
                h2_cost = _estimate_cost(model, h2_usage, is_local=is_local)
                if not is_local:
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
                    "section": "pareto",
                    "arm_id": arm_id,
                    "model": model,
                    "returned_model": h2_meta.get("returned_model") or h1_meta.get("returned_model"),
                    "mode": "agentic_rag",
                    "arena_id": aid,
                    "task_id": tid,
                    "family": t["family"],
                    "max_tokens": spec["hop2_extra"].get("max_tokens"),
                    "parsed": h2_parsed,
                    "parsed_ok": isinstance(h2_parsed, dict),
                    "raw_text": h2_raw,
                    "retrieval": {
                        "retriever": "agentic_2hop_bge_hybrid_rrf",
                        "hop1_k": hop1_k,
                        "hop2_new_k": len(hop2_new_idxs),
                        "total_chunks": len(hop1_idxs) + len(hop2_new_idxs),
                        "hop1_chunk_ids": hop1_idxs,
                        "hop2_new_chunk_ids": hop2_new_idxs,
                        "hop1_sufficient_claimed": sufficient,
                        "followup_queries": followup_queries,
                        "hop1_evidence_found": hop1_found,
                        "hop1_evidence_recall": hop1_recall,
                        "evidence_found": all_found,
                        "evidence_recall": all_recall,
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
                    {"model": model, "hop1_extra": spec["hop1_extra"], "hop2_extra": spec["hop2_extra"], "system": SYS_INSTR, "hop1_planner": HOP1_PLANNER_INSTRUCTION, "task_id": tid, "query": t["query"]},
                    {"returned_model": rec["returned_model"], "hop1_raw": h1_raw, "followup_queries": followup_queries, "hop2_raw": h2_raw, "parsed": h2_parsed, "usage": rec["usage"], "elapsed_s": total_elapsed_s},
                )
                _append_jsonl(out_path, rec, lock)
                done.add(ekey)
                print(
                    f"    [{arm_id}] {idx+1:2d}/{len(atasks)} {tid:24s} "
                    f"fq={len(followup_queries)} rec={100*hop1_recall:3.0f}%->{100*all_recall:3.0f}% "
                    f"h2_cache={h2_cached:5d} e2e={total_elapsed_s:5.2f}s cost=${total_cost:.4f} parsed={rec['parsed_ok']}"
                )
        finally:
            searcher.close()

        if not is_local:
            print(f"  [{arm_id} {aid}] live_delta=${budget.refresh_live_spend():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=["savant_headroom", "agentic_rag", "all"], default="all")
    ap.add_argument("--arenas", nargs="+", default=["arena_1m", "arena_3m"])
    ap.add_argument("--regimes", nargs="+", default=["mt2k_low"])
    ap.add_argument("--arms", nargs="+", default=[
        "gpt-6-luna-agentic-rag",
        "claude-sonnet-5.5-agentic-rag",
        "qwen3.6-35b-local-agentic-rag",
    ])
    ap.add_argument("--cap-usd", type=float, default=6.0)
    args = ap.parse_args()

    cfg = load_config(REPO_ROOT)
    client = BenchClient(cfg.base_url, cfg.api_key, ca_file=cfg.ca_file, run_header=cfg.run_header, key_status_path=cfg.key_status_path)
    budget = BudgetGuard(client, cap_usd=args.cap_usd)
    gpu_guard = GpuCalendarGuard(client, pre_booking_buffer_seconds=cfg.pre_booking_buffer_seconds)

    artifacts_dir = os.path.join(REPO_ROOT, "studies", "study2_savant", "artifacts")
    corpora_dir = os.path.join(REPO_ROOT, "corpora_cache", "study2_corpora")
    rag_cache_dir = os.path.join(REPO_ROOT, "corpora_cache", "study2_rag")
    out_dir = os.path.join(REPO_ROOT, "private_runs", "study2")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Savant 1.4 Reality Check follow-ups starting | baseline_spend=${budget.baseline_spend_usd:.4f} | cap=+${args.cap_usd:.2f}")

    regime_defs = {
        "mt2k_low": ("mt2k_low", "low", 2048),
        "mt8k_low": ("mt8k_low", "low", 8192),
        "mt8k_high": ("mt8k_high", "high", 8192),
    }

    if args.section in ("savant_headroom", "all"):
        chosen = [regime_defs[r] for r in args.regimes]
        try:
            run_savant_headroom(
                client=client, budget=budget, artifacts_dir=artifacts_dir, corpora_dir=corpora_dir,
                out_path=os.path.join(out_dir, "savant-1.4-ablation.jsonl"),
                regimes=chosen, arenas=["arena_1m"],
            )
        except BudgetExceededError as e:
            print(f"[BUDGET STOP in savant_headroom] {e}")

    if args.section in ("agentic_rag", "all"):
        for arm in args.arms:
            if arm not in AGENTIC_ARMS:
                raise SystemExit(f"Unknown agentic arm: {arm}")
            try:
                run_agentic_rag_arm(
                    arm, client=client, budget=budget, gpu_guard=gpu_guard,
                    artifacts_dir=artifacts_dir, corpora_dir=corpora_dir, rag_cache_dir=rag_cache_dir,
                    out_dir=out_dir, arenas=args.arenas,
                )
            except GpuUnavailableError as e:
                print(f"[GPU YIELD] Skipping/pausing `{arm}`: {e}")
            except BudgetExceededError as e:
                print(f"[BUDGET STOP] {e}")
                break

    final_delta = budget.refresh_live_spend()
    print(f"\nSavant 1.4 Reality Check follow-ups complete | additional_spend=${final_delta:.4f} (total_key_spend=${budget.last_live_spend_usd:.4f})")


if __name__ == "__main__":
    main()
