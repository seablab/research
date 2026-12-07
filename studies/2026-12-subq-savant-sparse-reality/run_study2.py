"""Execute Study 2 (`subq-savant-1.4` Sparse-Attention Reality Check, 64K to 3.85M tokens).

Sections:
  1. `scaling`: Live streaming scaling curve on `subq-savant-1.4` across ALL 7 stratified tiers
                (64K, 256K, 512K, 1M, 2M, 3M, 3.85M tokens; n_cold=2, n_warm=3 per tier)
  2. `pareto`:  Non-tag-greppable diffuse aggregation + 100% counterbalanced opaque-ID contradiction &
                no-contradiction controls on `arena_1m` (~850K tokens, 30 tasks) and `arena_3m` (~3.0M tokens, 18 tasks):
                  - `savant-1.4-full` (full-context at max_tokens=8192, reasoning_effort="low", + 3 cold probes/arena)
                  - `gpt-6.1-terra-full-1m` (dense frontier 1M full-context)
                  - `gpt-6-luna-full-1m` (dense fast frontier 1M full-context)
                  - `claude-sonnet-5.5-hybrid-rag` (BGE token-aware 0%-truncation Dense+BM25 RRF top-40)
                  - `gpt-6-luna-hybrid-rag` (BGE token-aware Dense+BM25 RRF top-40)
                  - `gpt-6-luna-bm25-rag` (pure BM25 top-40 ablation)
                  - `qwen3.6-35b-local-hybrid-rag` (local open-weight GPU + BGE Hybrid RAG, calendar-gated)
"""
import argparse
import hashlib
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
from subq_bench.guard import BudgetExceededError, BudgetGuard, GpuCalendarGuard, GpuUnavailableError
from subq_bench.rag import (
    BM25Index,
    chunk_document_bge_tokens,
    compute_dense_rankings_via_venv,
    rrf_fuse,
)


SAVANT_IN_PER_M = 0.10
SAVANT_CACHED_PER_M = 0.01
SAVANT_OUT_PER_M = 0.50


def _load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def _append_jsonl(path: str, row: dict, lock: threading.Lock):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


def _parse_json_object(text: str) -> dict | None:
    if not text:
        return None
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    s, e = text.find("{"), text.rfind("}")
    if s != -1 and e > s:
        try:
            obj = json.loads(text[s:e + 1])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


def _estimate_cost(model: str, usage: dict, is_local: bool = False) -> float:
    if is_local:
        return 0.0
    if isinstance(usage, dict) and usage.get("cost") is not None:
        try:
            return float(usage["cost"])
        except (TypeError, ValueError):
            pass
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    uncached = max(0, pt - cached)
    if model.startswith("subq-savant"):
        return (uncached * SAVANT_IN_PER_M + cached * SAVANT_CACHED_PER_M + ct * SAVANT_OUT_PER_M) / 1e6
    return (pt * 2.0 + ct * 10.0) / 1e6


def _sha16(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


DIFFUSE_INSTRUCTION = (
    "Inspect ONLY `ENGINEERING REVISION REV-...` blocks with `Status: merged` matching the requested metric "
    "(ignore `Status: reverted` dry-runs and ignore revisions modifying unrelated metrics).\n"
    "Return ONLY a valid JSON object of the form:\n"
    '{"net_delta": <integer>, "event_count": <integer>, "evidence_ids": ["REV-...", "..."]}\n'
    "where `net_delta` is the exact signed integer sum, `event_count` is the exact integer count of matching merged "
    "revisions, and `evidence_ids` lists every matching `REV-...` ID you found."
)

CONTRA_INSTRUCTION = (
    "Note that later implementation changes (`CHG-...`) may reference the subsystem ONLY by its internal handler symbol "
    "(e.g. `_fn_...`) defined inside its design record (`DOC-...`) rather than by its subsystem name.\n"
    "Return ONLY a valid JSON object of the form:\n"
    '{"verdict": "contradiction" | "no_contradiction", "evidence_ids": ["DOC-...", "CHG-..."], "rationale": "<one concise sentence>"}\n'
    "Cite BOTH the exact `DOC-...` design record ID and the exact `CHG-...` change record ID you verified—even when the "
    "verdict is `no_contradiction` (if a matching record is absent from your context, omit it rather than guessing).\n"
    "Use `contradiction` ONLY if the later change directly violates the documented rule; "
    "use `no_contradiction` if the change upholds, reconciles, or does not violate the rule."
)

SCALING_PROMPTS = [
    "Based on the repository snapshot above, summarize in 4 concise bullet points (roughly 120-160 words total) the major architectural areas covered in these files and commits.",
    "Based on the repository snapshot above, list 4 concrete testing or documentation conventions observable in this codebase in roughly 120-160 words.",
    "Based on the repository snapshot above, describe 4 recurring maintenance themes visible in the git commit history in roughly 120-160 words.",
    "Based on the repository snapshot above, identify 4 distinct modules or subsystems present in this snapshot and briefly describe their responsibilities in roughly 120-160 words.",
    "Based on the repository snapshot above, outline 4 software engineering practices reflected across the source files and commit logs in roughly 120-160 words.",
    "Based on the repository snapshot above, give a 4-point technical overview of how configuration, models, or utilities are organized here in roughly 120-160 words.",
]


def _save_representative_example(rep_dir: str, arm_id: str, req_summary: dict, resp_summary: dict):
    os.makedirs(rep_dir, exist_ok=True)
    path = os.path.join(rep_dir, f"{arm_id}.json")
    if os.path.exists(path):
        return
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"arm_id": arm_id, "request_template": req_summary, "response_sample": resp_summary}, f, indent=2, ensure_ascii=False)


def run_scaling_curve(
    *,
    client: BenchClient,
    budget: BudgetGuard,
    artifacts_dir: str,
    corpora_dir: str,
    out_path: str,
    tiers_filter: list[str] | None = None,
    n_cold: int = 2,
    n_warm: int = 3,
):
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}
    with open(os.path.join(artifacts_dir, "corpus_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)

    print(f"\n=== Savant 1.4 Reality Check Part A: subq-savant-1.4 Live Scaling Curve (64K -> 3.85M, n_cold={n_cold}, n_warm={n_warm}) | resumed={len(done)} ===")
    for item in manifest["scaling_corpora"]:
        tier = item["tier"]
        if tiers_filter and tier not in tiers_filter:
            continue
        base_text = open(os.path.join(corpora_dir, item["file"]), "r", encoding="utf-8").read()
        print(f"\n  [scaling {tier}] chars={len(base_text):,} (~{item['est_tokens']:,} est tok)")

        # 1. Cold uncached runs (unique leading salt guarantees 0 cached_tokens)
        for ci in range(1, n_cold + 1):
            ekey = f"scale:{tier}:cold:{ci}"
            if ekey in done:
                continue
            budget.check(projected_next_usd=(item["est_tokens"] / 1e6) * 0.12)
            salt = f"[COLD_CACHE_SALT={tier}-{ci}-{int(time.time())}-{os.urandom(4).hex()}]\n"
            q = SCALING_PROMPTS[(ci - 1) % len(SCALING_PROMPTS)]
            body = {
                "model": "subq-savant-1.4",
                "messages": [
                    {"role": "system", "content": "You are a precise repository analyst. Keep answers concise (120-160 words)."},
                    {"role": "user", "content": salt + base_text},
                    {"role": "assistant", "content": "Repository snapshot loaded. Ready for your analysis task."},
                    {"role": "user", "content": "Task: " + q},
                ],
                "reasoning_effort": "low",
                "max_tokens": 2048,
            }
            try:
                reply, meta = client.chat(body, stream=True, run_name=f"s2v2-scale-{tier}-cold{ci}", timeout=360, max_retries=4)
                usage = reply.get("usage") or {}
                cost = _estimate_cost("subq-savant-1.4", usage)
                budget.add_estimate(cost)
                pt = int(usage.get("prompt_tokens") or 0)
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                rec = {
                    "eval_key": ekey, "section": "scaling", "tier": tier, "cache_mode": "cold", "rep": ci,
                    "model": "subq-savant-1.4", "returned_model": meta.get("returned_model"),
                    "max_tokens": 2048, "reasoning_effort": "low",
                    "prompt_tokens": pt, "cached_tokens": cached,
                    "completion_tokens": ct, "reasoning_tokens": rtok,
                    "visible_tokens": max(0, ct - rtok),
                    "ttft_s": meta.get("ttft_s"), "first_content_s": meta.get("first_content_s"),
                    "elapsed_s": meta.get("elapsed_s"),
                    "visible_stream_tok_per_s": meta.get("visible_stream_tok_per_s"),
                    "output_tok_per_s": meta.get("output_tok_per_s"),
                    "e2e_output_tok_per_s": meta.get("e2e_output_tok_per_s"),
                    "reasoning_streamed": meta.get("reasoning_streamed"),
                    "gateway_first_token_ms": meta.get("gateway_first_token_ms"),
                    "gateway_upstream_ms": meta.get("gateway_upstream_ms"),
                    "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                    "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                    "attempts": meta.get("attempts"),
                    "raw_text": raw_txt,
                    "cost_usd": round(cost, 6), "usage": usage, "status": "ok",
                }
                print(
                    f"    cold #{ci}: tok={pt:,} cached={cached:,} ttft={rec['ttft_s']}s e2e={rec['elapsed_s']}s "
                    f"vis_tps={rec['visible_stream_tok_per_s']} att={rec['n_attempts']} cost=${cost:.4f}"
                )
            except ClientError as e:
                rec = {
                    "eval_key": ekey, "section": "scaling", "tier": tier, "cache_mode": "cold", "rep": ci,
                    "model": "subq-savant-1.4", "status": "timeout_or_error",
                    "error_status": e.status, "error_code": e.code, "error_message": e.message[:300],
                    "attempts": (e.detail or {}).get("attempts"),
                }
                print(f"    cold #{ci}: ERROR {e}")
            _append_jsonl(out_path, rec, lock)
            if rec["status"] == "ok":
                done.add(ekey)

        # 2. Warm cached runs (verified message-boundary prefix structure: [system, user(corpus), assistant(ack), user(question)])
        warm_prefix = f"[SHARED_WARM_CORPUS={tier}-V2]\n" + base_text
        for wi in range(0, n_warm + 1):
            mode = "warm_prime" if wi == 0 else "warm"
            ekey = f"scale:{tier}:{mode}:{wi}"
            if ekey in done:
                continue
            budget.check(projected_next_usd=(item["est_tokens"] / 1e6) * (0.12 if wi == 0 else 0.02))
            q = SCALING_PROMPTS[wi % len(SCALING_PROMPTS)]
            body = {
                "model": "subq-savant-1.4",
                "messages": [
                    {"role": "system", "content": "You are a precise repository analyst. Keep answers concise (120-160 words)."},
                    {"role": "user", "content": warm_prefix},
                    {"role": "assistant", "content": "Repository snapshot loaded. Ready for your analysis task."},
                    {"role": "user", "content": f"Task #{wi+1}: " + q},
                ],
                "reasoning_effort": "low",
                "max_tokens": 2048,
            }
            try:
                reply, meta = client.chat(body, stream=True, run_name=f"s2v2-scale-{tier}-{mode}{wi}", timeout=360, max_retries=4)
                usage = reply.get("usage") or {}
                cost = _estimate_cost("subq-savant-1.4", usage)
                budget.add_estimate(cost)
                pt = int(usage.get("prompt_tokens") or 0)
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                rec = {
                    "eval_key": ekey, "section": "scaling", "tier": tier, "cache_mode": mode, "rep": wi,
                    "model": "subq-savant-1.4", "returned_model": meta.get("returned_model"),
                    "max_tokens": 2048, "reasoning_effort": "low",
                    "prompt_tokens": pt, "cached_tokens": cached,
                    "completion_tokens": ct, "reasoning_tokens": rtok,
                    "visible_tokens": max(0, ct - rtok),
                    "ttft_s": meta.get("ttft_s"), "first_content_s": meta.get("first_content_s"),
                    "elapsed_s": meta.get("elapsed_s"),
                    "visible_stream_tok_per_s": meta.get("visible_stream_tok_per_s"),
                    "output_tok_per_s": meta.get("output_tok_per_s"),
                    "e2e_output_tok_per_s": meta.get("e2e_output_tok_per_s"),
                    "reasoning_streamed": meta.get("reasoning_streamed"),
                    "gateway_first_token_ms": meta.get("gateway_first_token_ms"),
                    "gateway_upstream_ms": meta.get("gateway_upstream_ms"),
                    "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                    "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                    "attempts": meta.get("attempts"),
                    "raw_text": raw_txt,
                    "cost_usd": round(cost, 6), "usage": usage, "status": "ok",
                }
                print(
                    f"    {mode:10s} #{wi}: tok={pt:,} cached={cached:,} ({100*cached/max(1,pt):.1f}%) "
                    f"ttft={rec['ttft_s']}s e2e={rec['elapsed_s']}s vis_tps={rec['visible_stream_tok_per_s']} att={rec['n_attempts']} cost=${cost:.4f}"
                )
            except ClientError as e:
                rec = {
                    "eval_key": ekey, "section": "scaling", "tier": tier, "cache_mode": mode, "rep": wi,
                    "model": "subq-savant-1.4", "status": "timeout_or_error",
                    "error_status": e.status, "error_code": e.code, "error_message": e.message[:300],
                    "attempts": (e.detail or {}).get("attempts"),
                }
                print(f"    {mode:10s} #{wi}: ERROR {e}")
            _append_jsonl(out_path, rec, lock)
            if rec["status"] == "ok":
                done.add(ekey)
            if wi == 0 and rec["status"] != "ok":
                break
        live = budget.refresh_live_spend()
        print(f"  [scaling {tier}] live_delta=${live:.4f}")


def build_rag_contexts(artifacts_dir: str, corpora_dir: str, cache_dir: str, top_k: int = 40) -> dict:
    """Precompute BGE token-aware (0%-truncation!) Pure-BM25 & Hybrid (bge-small-en-v1.5 + BM25 RRF) contexts."""
    out_cache = os.path.join(cache_dir, f"rag_contexts_bge_k{top_k}.json")
    if os.path.exists(out_cache):
        return json.load(open(out_cache, "r", encoding="utf-8"))

    tasks = _load_jsonl(os.path.join(artifacts_dir, "tasks.jsonl"))
    by_arena = {}
    for t in tasks:
        by_arena.setdefault(t["arena_id"], []).append(t)

    venv_py = os.path.join(REPO_ROOT, ".venv", "bin", "python")
    result = {
        "top_k": top_k,
        "chunking": {"method": "bge_wordpiece_verified", "model": "BAAI/bge-small-en-v1.5", "max_wordpieces": 384, "overlap_wordpieces": 64, "hard_limit": 510},
        "arenas": {},
        "tasks": {},
    }

    for arena_id, atasks in by_arena.items():
        print(f"\n  [RAG Index] BGE token-aware chunking & indexing {arena_id} ({len(atasks)} tasks)...")
        text = open(os.path.join(corpora_dir, f"{arena_id}.txt"), "r", encoding="utf-8").read()
        chunks, cstats = chunk_document_bge_tokens(
            text,
            venv_python=venv_py,
            max_wordpieces=384,
            overlap_wordpieces=64,
            hard_limit=510,
            cache_path=os.path.join(cache_dir, f"bge_chunks_{arena_id}.json"),
        )
        assert cstats["n_over_hard_limit"] == 0, f"BGE truncation violated: {cstats}"
        t0 = time.monotonic()
        bm25 = BM25Index(chunks)
        bm25_index_s = round(time.monotonic() - t0, 3)

        queries = {t["task_id"]: t["query"] for t in atasks}
        dense_cache = os.path.join(cache_dir, f"dense_bge_{arena_id}.json")
        dense_rankings, dense_timing = compute_dense_rankings_via_venv(
            chunks, queries, venv_python=venv_py, top_k=80, cache_path=dense_cache
        )
        print(
            f"    {arena_id}: {len(chunks):,} chunks (max_wp={cstats['max_wordpieces_observed']}, "
            f"over_510={cstats['n_over_hard_limit']}) | bm25_idx={bm25_index_s}s | dense_idx={dense_timing.get('index_embed_s')}s"
        )

        bm25_recalls, hyb_recalls = [], []
        hyb_bin_patch_hits = 0
        for t in atasks:
            tid = t["task_id"]
            t_q0 = time.monotonic()
            bm_rank = bm25.search(t["query"], top_k=80)
            bm_ms = round((time.monotonic() - t_q0) * 1000.0, 2)
            dn_rank = dense_rankings[tid]
            hyb_rank = rrf_fuse([bm_rank, dn_rank], k=60, top_k=top_k)
            bm_top = bm_rank[:top_k]

            def build_ctx(ranked):
                idxs = sorted({i for i, _ in ranked})
                ctx = "\n\n".join(f"--- RETRIEVED CHUNK #{i} (depth={chunks[i]['depth_frac']:.2f}) ---\n{chunks[i]['text']}" for i in idxs)
                wp_tot = sum(int(chunks[i].get("wordpieces") or 0) for i in idxs)
                ev = t.get("evidence_ids") or []
                found = [eid for eid in ev if eid in ctx]
                recall = len(found) / len(ev) if ev else 1.0
                return ctx, idxs, found, round(recall, 4), wp_tot

            bm_ctx, bm_idxs, bm_found, bm_rec, bm_wp = build_ctx(bm_top)
            hy_ctx, hy_idxs, hy_found, hy_rec, hy_wp = build_ctx(hyb_rank)
            bm25_recalls.append(bm_rec)
            hyb_recalls.append(hy_rec)
            if t.get("patch_id") and t["patch_id"] in hy_ctx:
                hyb_bin_patch_hits += 1

            result["tasks"][tid] = {
                "arena_id": arena_id,
                "bm25": {
                    "chunk_ids": bm_idxs,
                    "evidence_found": bm_found,
                    "evidence_recall": bm_rec,
                    "retrieval_ms": bm_ms,
                    "chars": len(bm_ctx),
                    "wordpieces": bm_wp,
                    "context": bm_ctx,
                },
                "hybrid": {
                    "chunk_ids": hy_idxs,
                    "evidence_found": hy_found,
                    "evidence_recall": hy_rec,
                    "retrieval_ms": round(bm_ms + float(dense_timing.get("per_query_ms") or 0.0), 2),
                    "chars": len(hy_ctx),
                    "wordpieces": hy_wp,
                    "context": hy_ctx,
                },
            }

        result["arenas"][arena_id] = {
            "n_chunks": len(chunks),
            "bge_chunk_stats": cstats,
            "bm25_index_s": bm25_index_s,
            "dense_timing": dense_timing,
            "mean_bm25_evidence_recall": round(sum(bm25_recalls) / len(bm25_recalls), 4),
            "mean_hybrid_evidence_recall": round(sum(hyb_recalls) / len(hyb_recalls), 4),
            "one_hop_hybrid_binary_patch_hits": hyb_bin_patch_hits,
        }
        print(
            f"    {arena_id} Evidence Recall@{top_k}: "
            f"Pure BM25={100*result['arenas'][arena_id]['mean_bm25_evidence_recall']:.1f}% | "
            f"Hybrid BGE+BM25={100*result['arenas'][arena_id]['mean_hybrid_evidence_recall']:.1f}% | "
            f"1-hop Hybrid binary patch hits={hyb_bin_patch_hits}"
        )

    os.makedirs(cache_dir, exist_ok=True)
    with open(out_cache, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return result


PARETO_ARMS = {
    "savant-1.4-full": {
        "model": "subq-savant-1.4",
        "mode": "full_context",
        "is_local": False,
        "use_cache_control": False,
        "arenas": ["arena_1m", "arena_3m"],
        "extra_body": {"reasoning_effort": "low", "max_tokens": 8192},
        "uncached_sample_per_arena": 3,
    },
    "gpt-6.1-terra-full-1m": {
        "model": "openai/gpt-6.1-terra",
        "mode": "full_context",
        "is_local": False,
        "use_cache_control": False,
        "arenas": ["arena_1m"],
        "extra_body": {"reasoning": {"effort": "low"}, "max_tokens": 1024},
        "uncached_sample_per_arena": 0,
    },
    "gpt-6-luna-full-1m": {
        "model": "openai/gpt-6-luna",
        "mode": "full_context",
        "is_local": False,
        "use_cache_control": False,
        "arenas": ["arena_1m"],
        "extra_body": {"reasoning": {"effort": "low"}, "max_tokens": 1024},
        "uncached_sample_per_arena": 0,
    },
    "claude-sonnet-5.5-hybrid-rag": {
        "model": "anthropic/claude-sonnet-5.5",
        "mode": "hybrid_rag",
        "is_local": False,
        "use_cache_control": False,
        "arenas": ["arena_1m", "arena_3m"],
        "extra_body": {"reasoning": {"effort": "low"}, "max_tokens": 1024},
    },
    "gpt-6-luna-hybrid-rag": {
        "model": "openai/gpt-6-luna",
        "mode": "hybrid_rag",
        "is_local": False,
        "use_cache_control": False,
        "arenas": ["arena_1m", "arena_3m"],
        "extra_body": {"reasoning": {"effort": "low"}, "max_tokens": 1024},
    },
    "gpt-6-luna-bm25-rag": {
        "model": "openai/gpt-6-luna",
        "mode": "bm25_rag",
        "is_local": False,
        "use_cache_control": False,
        "arenas": ["arena_1m", "arena_3m"],
        "extra_body": {"reasoning": {"effort": "low"}, "max_tokens": 1024},
    },
    "qwen3.6-35b-local-hybrid-rag": {
        "model": "qwen3.6-35b-a3b-fp8",
        "mode": "hybrid_rag",
        "is_local": True,
        "use_cache_control": False,
        "arenas": ["arena_1m", "arena_3m"],
        "extra_body": {"chat_template_kwargs": {"enable_thinking": True}, "max_tokens": 8192, "temperature": 0.0},
    },
}


def run_pareto_arm(
    arm_id: str,
    *,
    client: BenchClient,
    budget: BudgetGuard,
    gpu_guard: GpuCalendarGuard,
    artifacts_dir: str,
    corpora_dir: str,
    rag_data: dict,
    out_dir: str,
):
    spec = PARETO_ARMS[arm_id]
    model = spec["model"]
    mode = spec["mode"]
    is_local = spec["is_local"]
    out_path = os.path.join(out_dir, f"{arm_id}.jsonl")
    rep_dir = os.path.join(out_dir, "representative_examples")
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}

    tasks = [t for t in _load_jsonl(os.path.join(artifacts_dir, "tasks.jsonl")) if t["arena_id"] in spec["arenas"]]
    print(f"\n=== Savant 1.4 Reality Check Pareto arm `{arm_id}` (model={model}, mode={mode}, tasks={len(tasks)}, resumed={len(done)}) ===")

    arena_texts = {}
    if mode == "full_context":
        for aid in spec["arenas"]:
            arena_texts[aid] = open(os.path.join(corpora_dir, f"{aid}.txt"), "r", encoding="utf-8").read()

    sys_instr = (
        "You are a precise software architecture auditor analyzing a codebase and its git commit history. "
        "Base your answer strictly on the provided repository text. Output valid JSON only."
    )

    for aid in spec["arenas"]:
        atasks = [t for t in tasks if t["arena_id"] == aid]
        for idx, t in enumerate(atasks):
            ekey = f"pareto:{t['task_id']}"
            if ekey in done:
                continue
            if is_local:
                gpu_guard.ensure_available(model)
            else:
                budget.check()

            fmt_instr = DIFFUSE_INSTRUCTION if t["family"] == "diffuse_aggregation" else CONTRA_INSTRUCTION
            retrieval_meta = None
            if mode == "full_context":
                doc = arena_texts[aid]
                if spec.get("use_cache_control"):
                    messages = [
                        {"role": "system", "content": [{"type": "text", "text": sys_instr + "\n\n" + doc, "cache_control": {"type": "ephemeral"}}]},
                        {"role": "user", "content": t["query"] + "\n\n" + fmt_instr},
                    ]
                elif model.startswith("subq-savant"):
                    # Message-boundary prefix structure verified live for 99.8%+ Savant prefix caching
                    messages = [
                        {"role": "system", "content": sys_instr},
                        {"role": "user", "content": doc},
                        {"role": "assistant", "content": "Repository corpus loaded. Ready for audit questions."},
                        {"role": "user", "content": "Audit Task:\n" + t["query"] + "\n\n" + fmt_instr},
                    ]
                else:
                    messages = [
                        {"role": "system", "content": sys_instr + "\n\n" + doc},
                        {"role": "user", "content": t["query"] + "\n\n" + fmt_instr},
                    ]
            else:
                rag_key = "hybrid" if mode == "hybrid_rag" else "bm25"
                rinfo = rag_data["tasks"][t["task_id"]][rag_key]
                retrieval_meta = {
                    "retriever": rag_key,
                    "top_k": rag_data["top_k"],
                    "chunk_ids": rinfo["chunk_ids"],
                    "evidence_recall": rinfo["evidence_recall"],
                    "evidence_found": rinfo["evidence_found"],
                    "retrieval_ms": rinfo["retrieval_ms"],
                    "context_chars": rinfo["chars"],
                    "context_wordpieces": rinfo["wordpieces"],
                }
                messages = [
                    {"role": "system", "content": sys_instr},
                    {"role": "user", "content": "Retrieved repository passages:\n\n" + rinfo["context"] + "\n\nAudit Task:\n" + t["query"] + "\n\n" + fmt_instr},
                ]

            body = {"model": model, "messages": messages, **spec["extra_body"]}
            prompt_sha = _sha16({"sys": sys_instr, "task_id": t["task_id"], "query": t["query"], "fmt": fmt_instr, "mode": mode})
            try:
                reply, meta = client.chat(
                    body, stream=True, run_name=f"s2v2-{arm_id}-{aid}", timeout=360, max_retries=(0 if is_local else 6)
                )
                raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                parsed = _parse_json_object(raw_txt)
                usage = reply.get("usage") or {}
                cost = _estimate_cost(model, usage, is_local=is_local)
                if not is_local:
                    budget.add_estimate(cost)
                rec = {
                    "eval_key": ekey,
                    "section": "pareto",
                    "arm_id": arm_id,
                    "model": model,
                    "returned_model": meta.get("returned_model"),
                    "mode": mode,
                    "arena_id": aid,
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "max_tokens": spec["extra_body"].get("max_tokens"),
                    "reasoning_effort": spec["extra_body"].get("reasoning_effort") or (spec["extra_body"].get("reasoning") or {}).get("effort"),
                    "prompt_sha256": prompt_sha,
                    "parsed": parsed,
                    "parsed_ok": isinstance(parsed, dict),
                    "raw_text": raw_txt,
                    "retrieval": retrieval_meta,
                    "ttft_s": meta.get("ttft_s"),
                    "first_content_s": meta.get("first_content_s"),
                    "elapsed_s": meta.get("elapsed_s"),
                    "visible_stream_tok_per_s": meta.get("visible_stream_tok_per_s"),
                    "output_tok_per_s": meta.get("output_tok_per_s"),
                    "e2e_output_tok_per_s": meta.get("e2e_output_tok_per_s"),
                    "reasoning_streamed": meta.get("reasoning_streamed"),
                    "started_utc": meta.get("started_utc"),
                    "finished_utc": meta.get("finished_utc"),
                    "n_attempts": meta.get("n_attempts", 1),
                    "first_attempt_ok": meta.get("first_attempt_ok", True),
                    "attempts": meta.get("attempts"),
                    "usage": usage,
                    "cost_usd": round(cost, 6),
                    "status": "ok",
                }
                _save_representative_example(
                    rep_dir, arm_id,
                    {"model": model, "extra_body": spec["extra_body"], "system": sys_instr, "task_id": t["task_id"], "query": t["query"], "format_instruction": fmt_instr, "mode": mode, "context_chars": len(arena_texts[aid]) if mode == "full_context" else retrieval_meta["context_chars"]},
                    {"returned_model": rec["returned_model"], "raw_text": raw_txt, "parsed": parsed, "usage": usage, "ttft_s": rec["ttft_s"], "elapsed_s": rec["elapsed_s"]},
                )
            except ClientError as e:
                rec = {
                    "eval_key": ekey, "section": "pareto", "arm_id": arm_id, "model": model, "mode": mode,
                    "arena_id": aid, "task_id": t["task_id"], "family": t["family"],
                    "status": "error", "error_status": e.status, "error_code": e.code, "error_message": e.message[:300],
                    "attempts": (e.detail or {}).get("attempts"),
                }
                print(f"    [{arm_id}] {t['task_id']}: ERROR {e}")
            _append_jsonl(out_path, rec, lock)
            if rec["status"] == "ok":
                done.add(ekey)
                cached = int(((rec.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                pt = int((rec.get("usage") or {}).get("prompt_tokens") or 0)
                print(
                    f"    [{arm_id}] {idx+1:2d}/{len(atasks)} {t['task_id']:26s} tok={pt:8,} cached={cached:8,} "
                    f"ttft={rec['ttft_s']}s e2e={rec['elapsed_s']}s att={rec['n_attempts']} cost=${rec['cost_usd']:.4f} parsed={rec['parsed_ok']}"
                )

        # Optional explicit uncached cold probes for savant-1.4-full
        for ui in range(int(spec.get("uncached_sample_per_arena") or 0)):
            t = atasks[ui]
            ekey = f"pareto_uncached:{t['task_id']}"
            if ekey in done:
                continue
            budget.check()
            salt = f"[UNCACHED_PARETO_SALT={aid}-{ui}-{os.urandom(4).hex()}]\n"
            fmt_instr = DIFFUSE_INSTRUCTION if t["family"] == "diffuse_aggregation" else CONTRA_INSTRUCTION
            body = {
                "model": model,
                "messages": [
                    {"role": "system", "content": sys_instr},
                    {"role": "user", "content": salt + arena_texts[aid] + "\n\nAudit Task:\n" + t["query"] + "\n\n" + fmt_instr},
                ],
                **spec["extra_body"],
            }
            try:
                reply, meta = client.chat(body, stream=True, run_name=f"s2v2-{arm_id}-cold-{aid}", timeout=360, max_retries=4)
                raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                parsed = _parse_json_object(raw_txt)
                usage = reply.get("usage") or {}
                cost = _estimate_cost(model, usage, is_local=False)
                budget.add_estimate(cost)
                rec = {
                    "eval_key": ekey, "section": "pareto_uncached", "arm_id": arm_id, "model": model,
                    "returned_model": meta.get("returned_model"), "mode": "full_context_uncached",
                    "arena_id": aid, "task_id": t["task_id"], "family": t["family"],
                    "max_tokens": spec["extra_body"].get("max_tokens"),
                    "reasoning_effort": spec["extra_body"].get("reasoning_effort"),
                    "parsed": parsed, "parsed_ok": isinstance(parsed, dict), "raw_text": raw_txt,
                    "ttft_s": meta.get("ttft_s"), "first_content_s": meta.get("first_content_s"),
                    "elapsed_s": meta.get("elapsed_s"),
                    "visible_stream_tok_per_s": meta.get("visible_stream_tok_per_s"),
                    "output_tok_per_s": meta.get("output_tok_per_s"),
                    "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                    "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                    "attempts": meta.get("attempts"), "usage": usage,
                    "cost_usd": round(cost, 6), "status": "ok",
                }
                _append_jsonl(out_path, rec, lock)
                done.add(ekey)
                print(f"    [{arm_id} UNCACHED] {t['task_id']} ttft={rec['ttft_s']}s e2e={rec['elapsed_s']}s cost=${cost:.4f}")
            except ClientError as e:
                print(f"    [{arm_id} UNCACHED] {t['task_id']}: ERROR {e}")

        if not is_local:
            print(f"  [{arm_id} {aid}] live_study2_delta=${budget.refresh_live_spend():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", choices=["scaling", "pareto", "rag_only", "all"], default="all")
    ap.add_argument("--tiers", nargs="+", default=None)
    ap.add_argument("--arms", nargs="+", default=[
        "savant-1.4-full",
        "gpt-6.1-terra-full-1m",
        "gpt-6-luna-full-1m",
        "claude-sonnet-5.5-hybrid-rag",
        "gpt-6-luna-hybrid-rag",
        "gpt-6-luna-bm25-rag",
        "qwen3.6-35b-local-hybrid-rag",
    ])
    ap.add_argument("--cap-usd", type=float, default=20.0)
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

    print(f"Savant 1.4 Reality Check runner starting | baseline_spend=${budget.baseline_spend_usd:.4f} | cap=+${args.cap_usd:.2f}")

    if args.section == "rag_only":
        build_rag_contexts(artifacts_dir, corpora_dir, rag_cache_dir, top_k=40)
        return

    if args.section in ("scaling", "all"):
        try:
            run_scaling_curve(
                client=client, budget=budget, artifacts_dir=artifacts_dir, corpora_dir=corpora_dir,
                out_path=os.path.join(out_dir, "savant-1.4-scaling.jsonl"),
                tiers_filter=args.tiers,
            )
        except BudgetExceededError as e:
            print(f"[BUDGET STOP in scaling] {e}")
            return

    if args.section in ("pareto", "all"):
        rag_data = build_rag_contexts(artifacts_dir, corpora_dir, rag_cache_dir, top_k=40)
        for arm in args.arms:
            if arm not in PARETO_ARMS:
                raise SystemExit(f"Unknown Study 2 arm: {arm}. Choices: {list(PARETO_ARMS)}")
            try:
                run_pareto_arm(
                    arm, client=client, budget=budget, gpu_guard=gpu_guard,
                    artifacts_dir=artifacts_dir, corpora_dir=corpora_dir, rag_data=rag_data, out_dir=out_dir,
                )
            except GpuUnavailableError as e:
                print(f"[GPU YIELD] Skipping/pausing local arm `{arm}`: {e}")
            except BudgetExceededError as e:
                print(f"[BUDGET STOP] {e}")
                break

    final_delta = budget.refresh_live_spend()
    print(f"\nSavant 1.4 Reality Check session complete | additional_spend=${final_delta:.4f} (total_key_spend=${budget.last_live_spend_usd:.4f})")


if __name__ == "__main__":
    main()
