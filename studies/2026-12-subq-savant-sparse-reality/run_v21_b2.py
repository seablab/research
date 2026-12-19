"""Build & Execute Study 2 v2.1 B2 Symbol-Following & Remapped-Handler Counterfactual Test.

Addresses External Review Blocker B2 cleanly:
  1. Builds TWO matched ~795K-token stratified `django/django` corpora (`b2_shuffled` and `b2_remapped`)
     using pinned commit `5b0c26e7f6165433e212b27939e6e7940e0eb471` and 20 completely fresh subsystem names.
  2. `b2_shuffled` (20 binary tasks = 10 templates x [1 contra + 1 nocontra]):
       - Plants 20 `DOC` records in shuffled order across the front third (6%..33% block depth).
       - Plants 20 `CHG` records in an INDEPENDENT strict derangement across the back third (66%..94% block depth)
         such that `chg_slot[i] != doc_slot[i]` for ALL 20 tasks (0/20 ordinal k-th DOC->CHG matches!).
  3. `b2_remapped` (20 binary tasks, surgical counterfactual on the EXACT SAME physical DOC and CHG slots):
       - Keeps every `DOC` record (same subsystem name, DOC ID, `_fn_<hex8>` handler, and position) and every
         `CHG` physical position identical, EXCEPT for each template pair it SWAPS the two `_fn_<hex8>` symbols
         between the contradictory `CHG` and compliant `CHG` (and assigns fresh `CHG-<hex8>` IDs).
       - Simultaneously achieves:
           (a) 100% subsystem-name counterbalancing across verdicts (every subsystem is `contradiction` in one
               variant and `no_contradiction` in the other!).
           (b) Remapped-handler control: the `CHG` sitting at a task's old `b2_shuffled` slot now carries the
               OPPOSITE verdict and the twin's handler symbol, while the task's `_fn_<hex8>` points to a
               different slot!
  4. Automated build-time failing controls (ALL asserted before any API spend):
       - `0/20` positional k-th DOC->CHG hits on BOTH `b2_shuffled` and `b2_remapped` (`0/40` total).
       - `0/20` cross-variant physical-slot carryover between `b2_shuffled` and `b2_remapped`.
       - `20/20` text-only `_fn_<hex8>` handler-lookup hits on BOTH variants (`40/40` total).
       - `0/40` shared 4-char overlaps across `(subsystem, DOC, _fn_, CHG)`.
       - `0/40` 1-hop `BM25@40` patch hits (`40/40` spec hits).
       - `0` BGE chunks over 510 WordPieces, 100% corpus coverage, content-addressed cache filenames (M12).
       - Measured character offsets and estimated BGE WordPiece token offsets (`est_wp_offset`) recorded in `tasks_b2.jsonl` for every DOC and CHG.
  5. Runs matched arms on all 40 fresh tasks (`20` `b2_shuffled` + `20` `b2_remapped`):
       - `savant-1.4-full-b2` (`subq-savant-1.4`, multi-turn prefix caching, `reasoning_effort="low"`, `max_tokens=8192`)
       - `gpt-6-luna-agentic-bm25h1-b2` (2-hop BM25 Hop 1 + Hybrid Hop 2, `20+20`)
       - `claude-sonnet-5.5-agentic-bm25h1-b2` (2-hop BM25 Hop 1 + Hybrid Hop 2, `20+20`)
"""
import argparse
import hashlib
import json
import os
import random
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
from studies.study2_savant.build_tasks import (
    CONTRADICTION_TEMPLATES,
    _has_shared_ngram,
    load_django_blocks,
    select_stratified_blocks,
)
from studies.study2_savant.run_study2 import (
    CONTRA_INSTRUCTION,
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

B2_SEED = 20261209

# 20 completely fresh natural subsystem names (zero reuse from v2.0!)
FRESH_SUBSYSTEMS = {
    "billing_idempotency": ("BeaconPay", "TideLedger"),
    "key_rotation_overlap": ("CobaltKey", "QuartzSeal"),
    "tenant_fifo_order": ("FlintQueue", "SlateStream"),
    "ddl_lock_safety": ("AnvilDDL", "ChiselSchema"),
    "session_cookie_flags": ("BerylAuth", "TopazSSO"),
    "tenant_cache_isolation": ("FjordCache", "GlacierMem"),
    "append_only_ledger": ("CitadelLog", "RampartChain"),
    "fail_closed_jwks": ("VortexJWKS", "PulseGate"),
    "fencing_epoch_writes": ("MarlinSync", "OspreyLease"),
    "pii_scrub_export": ("FalconBundle", "HeronExport"),
}


def _b2_hex(salt: str, length: int = 8) -> str:
    return hashlib.sha256(f"B2:{B2_SEED}:{salt}".encode("utf-8")).hexdigest()[:length]


def _make_strict_derangement(n: int, rng: random.Random, forbidden: dict[int, set[int]]) -> list[int]:
    """Generate a permutation `perm` of 0..n-1 with `perm[i] not in forbidden[i]` for every i."""
    arr = list(range(n))
    for _ in range(50_000):
        rng.shuffle(arr)
        if all(arr[i] not in forbidden[i] for i in range(n)):
            return arr
    raise RuntimeError("Failed to find strict derangement")


def _compute_record_offsets(full_text: str, chunks: list[dict], record_id: str) -> dict:
    """Compute measured character offsets and estimated BGE WordPiece token offsets (`est_wp_offset`) inside the full corpus."""
    marker = f"=== RECORD {record_id} ==="
    cpos = full_text.find(marker)
    assert cpos >= 0, f"Missing record {record_id} in corpus text"
    char_frac = cpos / max(1, len(full_text))

    # Locate first chunk containing cpos and estimate WordPiece offsets up to that chunk
    # Note: chunks overlap by 64 wordpieces, so use non-overlapping stride interpolation via chunk char ratio
    total_chars = len(full_text)
    total_wp_nonoverlap = 0
    for idx, ch in enumerate(chunks):
        sc = int(ch.get("start_char", 0))
        ec = int(ch.get("end_char", 0))
        wp = int(ch.get("wordpieces", 0))
        if idx == 0:
            total_wp_nonoverlap += wp
        else:
            prev_ec = int(chunks[idx - 1].get("end_char", 0))
            if ec > prev_ec and ec > sc:
                new_frac = (ec - max(sc, prev_ec)) / max(1, ec - sc)
                total_wp_nonoverlap += int(round(wp * new_frac))

    # Compute wordpieces before cpos by scanning chunks up to cpos
    wp_before = 0
    chunk_idx = -1
    for idx, ch in enumerate(chunks):
        sc = int(ch.get("start_char", 0))
        ec = int(ch.get("end_char", 0))
        wp = int(ch.get("wordpieces", 0))
        prev_ec = int(chunks[idx - 1].get("end_char", 0)) if idx > 0 else 0
        eff_sc = max(sc, prev_ec)
        if cpos < ec:
            chunk_idx = idx
            if cpos > eff_sc and ec > sc:
                wp_before += int(round(wp * ((cpos - eff_sc) / max(1, ec - sc))))
            break
        else:
            if idx == 0:
                wp_before += wp
            elif ec > eff_sc and ec > sc:
                wp_before += int(round(wp * ((ec - eff_sc) / max(1, ec - sc))))

    wp_frac = wp_before / max(1, total_wp_nonoverlap)
    return {
        "char_offset": cpos,
        "char_frac": round(char_frac, 4),
        "est_wp_offset": wp_before,
        "est_wp_total": total_wp_nonoverlap,
        "est_wp_frac": round(wp_frac, 4),
        "chunk_idx": chunk_idx,
    }


def _check_binary_full_body(ctx: str, task: dict, record_bodies: dict[str, str]) -> dict:
    doc_id = task["spec_id"]
    chg_id = task["patch_id"]
    sym = task["symbol"]
    sub = task["subsystem"]
    doc_body = bool((doc_id in ctx) and (sym in ctx) and (sub in ctx) and (record_bodies[doc_id].strip() in ctx))
    chg_body = bool((chg_id in ctx) and (sym in ctx) and (record_bodies[chg_id].strip() in ctx))
    return {
        "doc_id_present": doc_id in ctx,
        "chg_id_present": chg_id in ctx,
        "doc_full_body": doc_body,
        "chg_full_body": chg_body,
        "both_full_bodies": bool(doc_body and chg_body),
    }


def build_b2_corpora_and_tasks(
    *,
    django_dir: str,
    corpora_dir: str,
    rag_cache_dir: str,
    artifacts_dir: str,
    venv_py: str,
) -> dict:
    """Build `b2_shuffled` and `b2_remapped` corpora + tasks + BGE vectors + verify all build controls."""
    os.makedirs(corpora_dir, exist_ok=True)
    os.makedirs(rag_cache_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    commit, by_kind = load_django_blocks(django_dir)
    assert commit == "5b0c26e7f6165433e212b27939e6e7940e0eb471", f"Unexpected Django commit: {commit}"

    # Select fresh stratified ~795K-token Django background (seed_offset=210, distinct from v2.0 arena_1m!)
    selected_blocks, comp_meta = select_stratified_blocks(by_kind, target_chars=3_340_000, seed_offset=210)
    n_blocks = len(selected_blocks)
    assert n_blocks >= 80, n_blocks

    rng = random.Random(B2_SEED)
    assert len(CONTRADICTION_TEMPLATES) == 10
    pair_specs = []
    for ti, tpl in enumerate(CONTRADICTION_TEMPLATES):
        sub_a, sub_b = FRESH_SUBSYSTEMS[tpl["tpl_id"]]
        # In Variant A (`b2_shuffled`): sub_a is contradiction, sub_b is consistent.
        # In Variant B (`b2_remapped`): sub_a flips to consistent, sub_b flips to contradiction!
        pair_specs.append({"ti": ti, "tpl": tpl, "sub": sub_a, "is_contra_a": True, "twin_sub": sub_b})
        pair_specs.append({"ti": ti, "tpl": tpl, "sub": sub_b, "is_contra_a": False, "twin_sub": sub_a})
    rng.shuffle(pair_specs)
    n_bin = len(pair_specs)
    assert n_bin == 20

    # Map each index `pi` to its template twin index `twin_pi`
    twin_idx = {}
    for i in range(n_bin):
        for j in range(n_bin):
            if i != j and pair_specs[i]["ti"] == pair_specs[j]["ti"]:
                twin_idx[i] = j

    # Strict derangement for CHG slots: NO task has chg_slot == doc_slot, AND no task's remapped slot == doc_slot!
    forbidden = {i: {i, twin_idx[i]} for i in range(n_bin)}
    chg_slot_a = _make_strict_derangement(n_bin, rng, forbidden)
    # Verify: in Variant B (`b2_remapped`), task i's handler `_fn_` is moved into its twin's CHG slot `chg_slot_a[twin_idx[i]]`!
    # Check that `chg_slot_a[twin_idx[i]] != i` for ALL i as well!
    for _ in range(50_000):
        if all(chg_slot_a[i] != i and chg_slot_a[twin_idx[i]] != i for i in range(n_bin)):
            break
        chg_slot_a = _make_strict_derangement(n_bin, rng, forbidden)
    assert all(chg_slot_a[i] != i and chg_slot_a[twin_idx[i]] != i for i in range(n_bin))

    # Generate independent opaque IDs (DOC, _fn_, CHG_A, CHG_B) with ZERO 4-char overlaps!
    used_ids: set[str] = set()
    items_meta = []
    for pi, spec in enumerate(pair_specs):
        sub = spec["sub"]
        salt_n = 0
        while True:
            doc_id = f"DOC-{_b2_hex(f'doc:{pi}:{salt_n}')}"
            sym = f"_fn_{_b2_hex(f'sym:{pi}:{salt_n}')}"
            chg_id_a = f"CHG-{_b2_hex(f'chga:{pi}:{salt_n}')}"
            chg_id_b = f"CHG-{_b2_hex(f'chgb:{pi}:{salt_n}')}"
            salt_n += 1
            cand = [sub, spec["twin_sub"], doc_id, sym, chg_id_a, chg_id_b]
            if any(x in used_ids for x in (doc_id, sym, chg_id_a, chg_id_b)):
                continue
            if any(_has_shared_ngram(cand[a], cand[b], 4) for a in range(len(cand)) for b in range(a + 1, len(cand))):
                continue
            used_ids.update((doc_id, sym, chg_id_a, chg_id_b))
            break
        items_meta.append({
            "pi": pi,
            "twin_pi": twin_idx[pi],
            "ti": spec["ti"],
            "tpl": spec["tpl"],
            "sub": sub,
            "is_contra_a": spec["is_contra_a"],
            "doc_id": doc_id,
            "sym": sym,
            "chg_id_a": chg_id_a,
            "chg_id_b": chg_id_b,
            "doc_slot": pi,
            "chg_slot_a": chg_slot_a[pi],
            "chg_slot_b": chg_slot_a[twin_idx[pi]],  # Handler moved to twin's physical slot in Variant B!
        })

    # Fixed physical block-insertion indices for DOC slots 0..19 and CHG slots 0..19
    doc_block_idxs = [max(1, min(n_blocks - 2, int(round((0.06 + 0.27 * (s + 0.5) / n_bin) * n_blocks)))) for s in range(n_bin)]
    chg_block_idxs = [max(1, min(n_blocks - 2, int(round((0.66 + 0.28 * (s + 0.5) / n_bin) * n_blocks)))) for s in range(n_bin)]
    # Ensure strictly monotonic distinct block indices so DOC/CHG ordinal order is unambiguous
    for arr in (doc_block_idxs, chg_block_idxs):
        for k in range(1, len(arr)):
            if arr[k] <= arr[k - 1]:
                arr[k] = arr[k - 1] + 1
    assert max(doc_block_idxs) < min(chg_block_idxs) and max(chg_block_idxs) < n_blocks

    variants_out = {}
    all_tasks = []

    for variant in ("b2_shuffled", "b2_remapped"):
        insertions: dict[int, list[str]] = {}
        record_bodies: dict[str, str] = {}

        # Plant the EXACT same 20 DOC records at the EXACT same 20 front slots in both variants
        for m in items_meta:
            doc_body = m["tpl"]["spec"].format(SUB=m["sub"], SYM=m["sym"])
            record_bodies[m["doc_id"]] = doc_body
            bidx = doc_block_idxs[m["doc_slot"]]
            insertions.setdefault(bidx, []).append(f"=== RECORD {m['doc_id']} ===\n{doc_body}\n=== END RECORD {m['doc_id']} ===")

        # Plant 20 CHG records at the 20 back slots:
        #   - In `b2_shuffled`: physical slot `chg_slot_a[pi]` holds `pi`'s verdict with `pi`'s `_fn_` symbol and `chg_id_a`.
        #   - In `b2_remapped`: physical slot `chg_slot_a[pi]` STILL holds `pi`'s old verdict patch text,
        #     BUT its `_fn_` symbol is swapped to `twin_pi`'s handler (with fresh `chg_id_b`)!
        #     So task `pi`'s handler `_fn_` now lives at `chg_slot_a[twin_pi]` with the OPPOSITE verdict!
        for m in items_meta:
            if variant == "b2_shuffled":
                is_contra = m["is_contra_a"]
                chg_id = m["chg_id_a"]
                chg_slot = m["chg_slot_a"]
            else:
                is_contra = not m["is_contra_a"]  # Verdict flipped because handler moved to twin's patch!
                chg_id = m["chg_id_b"]
                chg_slot = m["chg_slot_b"]

            patch_raw = m["tpl"]["contra_patch"] if is_contra else m["tpl"]["consistent_patch"]
            chg_body = patch_raw.format(SUB=m["sub"], SYM=m["sym"])
            assert m["sub"].lower() not in chg_body.lower()
            assert m["doc_id"].lower() not in chg_body.lower()
            record_bodies[chg_id] = chg_body
            bidx = chg_block_idxs[chg_slot]
            insertions.setdefault(bidx, []).append(f"=== RECORD {chg_id} ===\n{chg_body}\n=== END RECORD {chg_id} ===")

        parts = []
        for idx, blk in enumerate(selected_blocks):
            if idx in insertions:
                parts.extend(insertions[idx])
            parts.append(blk["text"])
        full_text = "\n\n".join(parts)
        text_sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]

        corpus_path = os.path.join(corpora_dir, f"{variant}.txt")
        with open(corpus_path, "w", encoding="utf-8") as f:
            f.write(full_text)

        # Content-addressed BGE chunking & dense vector caching (M12!)
        chunk_cache = os.path.join(rag_cache_dir, f"bge_chunks_{variant}_{text_sha}.json")
        chunks, cstats = chunk_document_bge_tokens(
            full_text,
            venv_python=venv_py,
            max_wordpieces=384,
            overlap_wordpieces=64,
            hard_limit=510,
            cache_path=chunk_cache,
        )
        assert cstats["n_over_hard_limit"] == 0, cstats
        npy_path = os.path.join(rag_cache_dir, f"doc_vecs_bge_{variant}_{text_sha}.npy")
        ensure_dense_doc_vectors(chunks, venv_python=venv_py, npy_path=npy_path)

        # Build tasks with measured char + estimated BGE WordPiece offsets (`est_wp_offset`)
        v_tasks = []
        for m in items_meta:
            is_contra = m["is_contra_a"] if variant == "b2_shuffled" else (not m["is_contra_a"])
            chg_id = m["chg_id_a"] if variant == "b2_shuffled" else m["chg_id_b"]
            chg_slot = m["chg_slot_a"] if variant == "b2_shuffled" else m["chg_slot_b"]
            doc_off = _compute_record_offsets(full_text, chunks, m["doc_id"])
            chg_off = _compute_record_offsets(full_text, chunks, chg_id)
            v_tasks.append({
                "task_id": f"{variant}_{'contra' if is_contra else 'nocontra'}_{m['pi']+1:02d}",
                "arena_id": variant,
                "variant": variant,
                "family": "subtle_contradiction" if is_contra else "no_contradiction_control",
                "template_id": m["tpl"]["tpl_id"],
                "subsystem": m["sub"],
                "symbol": m["sym"],
                "query": f"Audit subsystem `{m['sub']}` for any contradiction between its documented rules and its committed changes.",
                "truth_verdict": "contradiction" if is_contra else "no_contradiction",
                "evidence_ids": [m["doc_id"], chg_id],
                "spec_id": m["doc_id"],
                "patch_id": chg_id,
                "doc_ordinal": m["doc_slot"],
                "chg_ordinal": chg_slot,
                "doc_offsets": doc_off,
                "chg_offsets": chg_off,
                "separation_wp": chg_off["est_wp_offset"] - doc_off["est_wp_offset"],
                "separation_wp_frac": round(chg_off["est_wp_frac"] - doc_off["est_wp_frac"], 4),
            })

        # --- MANDATORY FAILING BUILD CONTROLS ---
        docs_in_order = re.findall(r"=== RECORD (DOC-[0-9a-f]+) ===\n(.*?)\n=== END RECORD \1 ===", full_text, re.S)
        chgs_in_order = re.findall(r"=== RECORD (CHG-[0-9a-f]+) ===\n(.*?)\n=== END RECORD \1 ===", full_text, re.S)
        assert len(docs_in_order) == 20 and len(chgs_in_order) == 20

        pos_hits = 0
        sym_hits = 0
        bm25 = BM25Index(chunks)
        bm25_spec_40 = 0
        bm25_patch_40 = 0
        bm25_spec_20 = 0

        for t in v_tasks:
            # 1. Positional k-th DOC -> k-th CHG control MUST be 0/20!
            di = next(i for i, (_, b) in enumerate(docs_in_order) if t["subsystem"] in b)
            did, dbody = docs_in_order[di]
            cid_pos = chgs_in_order[di][0]
            if {did, cid_pos} == set(t["evidence_ids"]):
                pos_hits += 1
            # 2. Text-only handler lookup MUST be 20/20!
            sm = re.search(r"_fn_[0-9a-f]{8}", dbody)
            assert sm is not None
            cid_sym = next((cid for cid, cb in chgs_in_order if sm.group(0) in cb), None)
            if cid_sym and {did, cid_sym} == set(t["evidence_ids"]):
                sym_hits += 1
            # 3. 1-hop BM25@40 control: 20/20 spec, 0/20 patch!
            top40 = bm25.search(t["query"], top_k=40)
            ctx40 = "\n".join(chunks[i]["text"] for i, _ in top40)
            ctx20 = "\n".join(chunks[i]["text"] for i, _ in top40[:20])
            if t["spec_id"] in ctx40:
                bm25_spec_40 += 1
            if t["patch_id"] in ctx40:
                bm25_patch_40 += 1
            if t["spec_id"] in ctx20:
                bm25_spec_20 += 1

        assert pos_hits == 0, f"FAILED B2 CONTROL: positional k-th hits = {pos_hits}/20 on {variant}"
        assert sym_hits == 20, f"FAILED handler control: sym_hits = {sym_hits}/20 on {variant}"
        assert bm25_spec_40 == 20 and bm25_patch_40 == 0, f"BM25@40 failed: spec={bm25_spec_40}, patch={bm25_patch_40}"

        print(
            f"[B2 BUILD OK] {variant}: chars={len(full_text):,} sha={text_sha} chunks={len(chunks)} "
            f"| pos_kth_hits={pos_hits}/20 (REQUIRED 0) | sym_hits={sym_hits}/20 | bm25@20_spec={bm25_spec_20}/20 | bm25@40_patch={bm25_patch_40}/20"
        )

        variants_out[variant] = {
            "variant": variant,
            "corpus_path": corpus_path,
            "sha256": text_sha,
            "chars": len(full_text),
            "n_chunks": len(chunks),
            "chunk_cache": chunk_cache,
            "npy_path": npy_path,
            "controls": {
                "positional_kth_pair_hits": pos_hits,
                "text_handler_lookup_hits": sym_hits,
                "bm25_top20_spec_hits": bm25_spec_20,
                "bm25_top40_spec_hits": bm25_spec_40,
                "bm25_top40_patch_hits": bm25_patch_40,
            },
            "record_bodies": record_bodies,
            "tasks": v_tasks,
            "chunks": chunks,
        }
        all_tasks.extend(v_tasks)

    # Cross-variant slot-memory control: verify 0/20 tasks share the same CHG ordinal between variants!
    t_shuf = {t["subsystem"]: t for t in variants_out["b2_shuffled"]["tasks"]}
    t_remap = {t["subsystem"]: t for t in variants_out["b2_remapped"]["tasks"]}
    same_slot = sum(1 for sub in t_shuf if t_shuf[sub]["chg_ordinal"] == t_remap[sub]["chg_ordinal"])
    same_verdict = sum(1 for sub in t_shuf if t_shuf[sub]["truth_verdict"] == t_remap[sub]["truth_verdict"])
    assert same_slot == 0 and same_verdict == 0, (same_slot, same_verdict)
    print(f"[B2 CROSS-VARIANT OK] same_chg_slot={same_slot}/20, same_verdict_per_subsystem={same_verdict}/20 (100% flipped & counterbalanced!)")

    # Save tasks_b2.jsonl and b2_manifest.json
    tasks_path = os.path.join(artifacts_dir, "tasks_b2.jsonl")
    with open(tasks_path, "w", encoding="utf-8") as f:
        for t in all_tasks:
            f.write(json.dumps(t) + "\n")

    manifest = {
        "study": "study2-v2.1-b2-symbol-following",
        "seed": B2_SEED,
        "django_commit": commit,
        "composition": comp_meta,
        "cross_variant_controls": {
            "same_chg_slot_between_variants": same_slot,
            "same_verdict_per_subsystem_between_variants": same_verdict,
        },
        "variants": {
            v: {k: info[k] for k in ("variant", "sha256", "chars", "n_chunks", "controls")}
            for v, info in variants_out.items()
        },
    }
    with open(os.path.join(artifacts_dir, "b2_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return variants_out


def run_savant_b2(
    variants_out: dict,
    *,
    client: BenchClient,
    budget: BudgetGuard,
    out_dir: str,
    variants: list[str],
):
    arm_id = "savant-1.4-full-b2"
    out_path = os.path.join(out_dir, f"{arm_id}.jsonl")
    rep_dir = os.path.join(out_dir, "representative_examples")
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}

    print(f"\n=== B2 Arm 1: `{arm_id}` (variants={variants}, resumed={len(done)}) ===")
    for variant in variants:
        info = variants_out[variant]
        corpus_text = open(info["corpus_path"], "r", encoding="utf-8").read()
        v_tasks = info["tasks"]
        print(f"\n  [{arm_id} {variant}] sha={info['sha256']} chars={info['chars']:,} tasks={len(v_tasks)}")
        for idx, t in enumerate(v_tasks):
            tid = t["task_id"]
            ekey = f"pareto_b2:{tid}"
            if ekey in done:
                continue
            budget.check(projected_next_usd=0.12 if idx == 0 else 0.03)
            q_prompt = f"Audit Task:\n{t['query']}\n\n{CONTRA_INSTRUCTION}"
            messages = [
                {"role": "system", "content": SYS_INSTR},
                {"role": "user", "content": corpus_text},
                {"role": "assistant", "content": "Repository corpus loaded. Ready for your audit query."},
                {"role": "user", "content": q_prompt},
            ]
            req_digest = hashlib.sha256(
                json.dumps({"variant_sha": info["sha256"], "task_id": tid, "q_prompt": q_prompt}, sort_keys=True).encode("utf-8")
            ).hexdigest()[:16]
            body = {
                "model": "subq-savant-1.4",
                "messages": messages,
                "reasoning_effort": "low",
                "max_tokens": 8192,
            }
            wall_t0 = time.monotonic()
            try:
                reply, meta = client.chat(
                    body, stream=True, run_name=f"s2v21-b2-{variant}-{idx+1:02d}", timeout=240, max_retries=4
                )
                wall_s = round(time.monotonic() - wall_t0, 3)
                usage = reply.get("usage") or {}
                cost = _estimate_cost("subq-savant-1.4", usage, is_local=False)
                budget.add_estimate(cost)
                raw = (reply["choices"][0]["message"].get("content") or "").strip()
                parsed = _parse_json_object(raw)
                pt = int(usage.get("prompt_tokens") or 0)
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                rec = {
                    "eval_key": ekey,
                    "section": "pareto_b2",
                    "arm_id": arm_id,
                    "mode": "full_context",
                    "arena_id": variant,
                    "variant": variant,
                    "corpus_sha256": info["sha256"],
                    "request_digest": req_digest,
                    "task_id": tid,
                    "family": t["family"],
                    "model": "subq-savant-1.4",
                    "returned_model": meta.get("returned_model"),
                    "max_tokens": 8192,
                    "reasoning_effort": "low",
                    "prompt_tokens": pt,
                    "cached_tokens": cached,
                    "completion_tokens": ct,
                    "reasoning_tokens": rtok,
                    "raw_text": raw,
                    "parsed": parsed,
                    "parsed_ok": parsed is not None,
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
                    "usage": usage,
                    "cost_usd": round(cost, 6),
                    "status": "ok",
                }
                _save_representative_example(
                    rep_dir, arm_id,
                    {"model": "subq-savant-1.4", "variant": variant, "corpus_sha256": info["sha256"], "request_digest": req_digest, "task_id": tid, "query": t["query"]},
                    {"returned_model": rec["returned_model"], "raw_text": raw, "parsed": parsed, "usage": usage, "wall_e2e_s": wall_s},
                )
                ok_flag = bool(
                    parsed
                    and str(parsed.get("verdict") or "").strip().lower().replace("-", "_").replace(" ", "_") == t["truth_verdict"]
                    and set(str(x).strip() for x in (parsed.get("evidence_ids") or [])) == set(t["evidence_ids"])
                )
                print(
                    f"    [{arm_id}] {idx+1:2d}/{len(v_tasks)} {tid:30s} ok={int(ok_flag)} "
                    f"cached={cached:,}/{pt:,} wall={wall_s:5.1f}s att={rec['n_attempts']} cost=${cost:.4f}"
                )
            except ClientError as e:
                rec = {
                    "eval_key": ekey,
                    "section": "pareto_b2",
                    "arm_id": arm_id,
                    "mode": "full_context",
                    "arena_id": variant,
                    "variant": variant,
                    "corpus_sha256": info["sha256"],
                    "task_id": tid,
                    "family": t["family"],
                    "model": "subq-savant-1.4",
                    "status": "timeout_or_error",
                    "error_status": e.status,
                    "error_code": e.code,
                    "error_message": e.message[:300],
                    "attempts": (e.detail or {}).get("attempts"),
                }
                print(f"    [{arm_id}] {idx+1:2d}/{len(v_tasks)} {tid:30s} ERROR: {e}")
            _append_jsonl(out_path, rec, lock)
            if rec["status"] == "ok":
                done.add(ekey)
            time.sleep(1.5)


def run_bm25h1_b2(
    arm_id: str,
    base_arm_key: str,
    variants_out: dict,
    *,
    client: BenchClient,
    budget: BudgetGuard,
    out_dir: str,
    venv_py: str,
    variants: list[str],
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

    print(f"\n=== B2 RAG Arm: `{arm_id}` (variants={variants}, resumed={len(done)}) ===")
    for variant in variants:
        info = variants_out[variant]
        chunks = info["chunks"]
        v_tasks = info["tasks"]
        record_bodies = info["record_bodies"]
        if all(f"pareto_b2:{t['task_id']}" in done for t in v_tasks):
            print(f"  [{arm_id} {variant}] already complete")
            continue

        bm25 = BM25Index(chunks)
        searcher = LiveDenseSearcher(venv_python=venv_py, npy_path=info["npy_path"])
        try:
            for idx, t in enumerate(v_tasks):
                tid = t["task_id"]
                ekey = f"pareto_b2:{tid}"
                if ekey in done:
                    continue
                budget.check(projected_next_usd=0.10)
                wall_t0 = time.monotonic()

                # Hop 1: Pure BM25 top-20
                t_r1 = time.monotonic()
                bm1 = bm25.search(t["query"], top_k=hop1_k)
                hop1_idxs = sorted({i for i, _ in bm1})
                hop1_ctx = _format_chunks(chunks, hop1_idxs)
                hop1_ret_ms = round((time.monotonic() - t_r1) * 1000.0, 2)
                hop1_body = _check_binary_full_body(hop1_ctx, t, record_bodies)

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
                    "temperature": 0.0,
                    **spec["hop1_extra"],
                }
                h1_reply, h1_meta = client.chat(h1_body, stream=True, run_name=f"s2v21-b2-h1-{arm_id}-{tid}", timeout=180, max_retries=3)
                h1_usage = h1_reply.get("usage") or {}
                h1_cost = _estimate_cost(model, h1_usage, is_local=False)
                budget.add_estimate(h1_cost)
                h1_raw = (h1_reply["choices"][0]["message"].get("content") or "").strip()
                h1_parsed = _parse_json_object(h1_raw)
                sufficient, followup_queries = _extract_followup_queries(h1_parsed)

                # Hop 2: Dynamic Hybrid BGE+BM25 RRF (+20 new chunks, identical to frozen v2.0 & v2.1 bm25h1!)
                t_r2 = time.monotonic()
                hop1_set = set(hop1_idxs)
                hop2_new_idxs = []
                if followup_queries:
                    dense_lists, _ = searcher.search_many(followup_queries, top_k=80)
                    per_q_fused = []
                    for qi, fq in enumerate(followup_queries):
                        bm2 = bm25.search(fq, top_k=80)
                        per_q_fused.append(rrf_fuse([bm2, dense_lists[qi]], k=60, top_k=50))
                    merged_hop2 = rrf_fuse(per_q_fused, k=60, top_k=80)
                    for doc_idx, _ in merged_hop2:
                        if doc_idx not in hop1_set:
                            hop2_new_idxs.append(doc_idx)
                            if len(hop2_new_idxs) >= hop2_new_k:
                                break
                    hop2_new_idxs.sort()
                hop2_ret_ms = round((time.monotonic() - t_r2) * 1000.0, 2)

                hop2_ctx = _format_chunks(chunks, hop2_new_idxs) if hop2_new_idxs else "(No additional Hop 2 passages retrieved.)"
                combined_ctx = hop1_ctx + "\n\n" + hop2_ctx
                final_body = _check_binary_full_body(combined_ctx, t, record_bodies)
                ev_truth = t.get("evidence_ids") or []
                all_found = [eid for eid in ev_truth if eid in combined_ctx]
                all_recall = round(len(all_found) / len(ev_truth), 4) if ev_truth else 1.0

                h2_suffix = "\n\nAdditional retrieved repository passages (Hop 2):\n\n" + hop2_ctx + "\n\nAudit Task:\n" + t["query"] + "\n\n" + CONTRA_INSTRUCTION
                if use_cc:
                    h2_user = [
                        {"type": "text", "text": hop1_prefix, "cache_control": {"type": "ephemeral"}},
                        {"type": "text", "text": h2_suffix},
                    ]
                else:
                    h2_user = hop1_prefix + h2_suffix

                h2_body = {
                    "model": model,
                    "messages": [{"role": "system", "content": SYS_INSTR}, {"role": "user", "content": h2_user}],
                    "temperature": 0.0,
                    **spec["hop2_extra"],
                }
                h2_reply, h2_meta = client.chat(h2_body, stream=True, run_name=f"s2v21-b2-h2-{arm_id}-{tid}", timeout=180, max_retries=3)
                wall_e2e_s = round(time.monotonic() - wall_t0, 3)
                h2_usage = h2_reply.get("usage") or {}
                h2_cost = _estimate_cost(model, h2_usage, is_local=False)
                budget.add_estimate(h2_cost)
                h2_raw = (h2_reply["choices"][0]["message"].get("content") or "").strip()
                h2_parsed = _parse_json_object(h2_raw)
                total_cost = round(h1_cost + h2_cost, 6)
                total_pt = int(h1_usage.get("prompt_tokens") or 0) + int(h2_usage.get("prompt_tokens") or 0)
                total_ct = int(h1_usage.get("completion_tokens") or 0) + int(h2_usage.get("completion_tokens") or 0)
                h2_cached = int((h2_usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

                rec = {
                    "eval_key": ekey,
                    "section": "pareto_b2",
                    "arm_id": arm_id,
                    "mode": "agentic_2hop_bm25h1_b2",
                    "arena_id": variant,
                    "variant": variant,
                    "corpus_sha256": info["sha256"],
                    "task_id": tid,
                    "family": t["family"],
                    "model": model,
                    "returned_model": h2_meta.get("returned_model") or h1_meta.get("returned_model"),
                    "raw_text": h2_raw,
                    "parsed": h2_parsed,
                    "parsed_ok": h2_parsed is not None,
                    "retrieval": {
                        "retriever": "agentic_2hop_bm25_h1_hybrid_h2",
                        "hop1_k": hop1_k,
                        "hop2_new_k": len(hop2_new_idxs),
                        "total_chunks": len(hop1_idxs) + len(hop2_new_idxs),
                        "hop1_chunk_ids": hop1_idxs,
                        "hop2_new_chunk_ids": hop2_new_idxs,
                        "hop1_sufficient_claimed": sufficient,
                        "followup_queries": followup_queries,
                        "hop1_full_body": hop1_body,
                        "evidence_found": all_found,
                        "evidence_recall": all_recall,
                        "final_full_body": final_body,
                        "hop1_retrieval_ms": hop1_ret_ms,
                        "hop2_retrieval_ms": hop2_ret_ms,
                        "retrieval_ms": round(hop1_ret_ms + hop2_ret_ms, 2),
                    },
                    "hop1": {"elapsed_s": h1_meta.get("elapsed_s"), "cost_usd": round(h1_cost, 6), "raw_text": h1_raw, "usage": h1_usage},
                    "hop2": {"elapsed_s": h2_meta.get("elapsed_s"), "cost_usd": round(h2_cost, 6), "cached_tokens": h2_cached, "usage": h2_usage},
                    "ttft_s": h1_meta.get("ttft_s"),
                    "elapsed_s": round(float(h1_meta.get("elapsed_s") or 0) + float(h2_meta.get("elapsed_s") or 0) + (hop1_ret_ms + hop2_ret_ms) / 1000.0, 3),
                    "wall_e2e_s": wall_e2e_s,
                    "started_utc": h1_meta.get("started_utc"),
                    "finished_utc": h2_meta.get("finished_utc"),
                    "n_attempts": int(h1_meta.get("n_attempts", 1)) + int(h2_meta.get("n_attempts", 1)) - 1,
                    "first_attempt_ok": bool(h1_meta.get("first_attempt_ok", True) and h2_meta.get("first_attempt_ok", True)),
                    "usage": {"prompt_tokens": total_pt, "completion_tokens": total_ct, "total_tokens": total_pt + total_ct},
                    "cost_usd": total_cost,
                    "status": "ok",
                }
                _append_jsonl(out_path, rec, lock)
                done.add(ekey)
                ok_flag = bool(
                    h2_parsed
                    and str(h2_parsed.get("verdict") or "").strip().lower().replace("-", "_").replace(" ", "_") == t["truth_verdict"]
                    and set(str(x).strip() for x in (h2_parsed.get("evidence_ids") or [])) == set(t["evidence_ids"])
                )
                print(
                    f"    [{arm_id}] {idx+1:2d}/{len(v_tasks)} {tid:30s} ok={int(ok_flag)} "
                    f"both_body={int(final_body['both_full_bodies'])} wall={wall_e2e_s:5.2f}s cost=${total_cost:.4f}"
                )
        finally:
            searcher.close()


def load_existing_b2(
    *,
    corpora_dir: str,
    rag_cache_dir: str,
    artifacts_dir: str,
) -> dict:
    """Load already-built B2 corpora, chunks, record bodies, and tasks (race-free for parallel arm runs)."""
    manifest = json.load(open(os.path.join(artifacts_dir, "b2_manifest.json"), encoding="utf-8"))
    all_tasks = _load_jsonl(os.path.join(artifacts_dir, "tasks_b2.jsonl"))
    out = {}
    for variant, vmeta in manifest["variants"].items():
        sha = vmeta["sha256"]
        corpus_path = os.path.join(corpora_dir, f"{variant}.txt")
        full_text = open(corpus_path, encoding="utf-8").read()
        assert hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16] == sha, f"SHA mismatch for {variant}"
        record_bodies = {}
        for m in re.finditer(r"=== RECORD ((?:DOC|CHG)-[0-9a-f]+) ===\n(.*?)\n=== END RECORD \1 ===", full_text, re.S):
            record_bodies[m.group(1)] = m.group(2)
        chunk_cache = os.path.join(rag_cache_dir, f"bge_chunks_{variant}_{sha}.json")
        chunks = json.load(open(chunk_cache, encoding="utf-8"))["chunks"]
        npy_path = os.path.join(rag_cache_dir, f"doc_vecs_bge_{variant}_{sha}.npy")
        out[variant] = {
            "variant": variant,
            "corpus_path": corpus_path,
            "sha256": sha,
            "chars": len(full_text),
            "n_chunks": len(chunks),
            "chunk_cache": chunk_cache,
            "npy_path": npy_path,
            "controls": vmeta["controls"],
            "record_bodies": record_bodies,
            "tasks": [t for t in all_tasks if t.get("variant") == variant],
            "chunks": chunks,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="build,savant,luna,sonnet", help="Comma-separated: build,savant,luna,sonnet")
    ap.add_argument("--variants", default="b2_shuffled,b2_remapped")
    ap.add_argument("--cap-usd", type=float, default=4.5)
    ap.add_argument("--use-existing", action="store_true", help="Load already-built corpora & tasks without rebuilding")
    args = ap.parse_args()

    selected_arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    variants = [x.strip() for x in args.variants.split(",") if x.strip()]
    venv_py = os.path.join(REPO_ROOT, ".venv", "bin", "python")

    django_dir = os.path.join(REPO_ROOT, "corpora_cache", "django")
    corpora_dir = os.path.join(REPO_ROOT, "corpora_cache", "study2_b2_corpora")
    rag_cache_dir = os.path.join(REPO_ROOT, "corpora_cache", "study2_b2_rag")
    artifacts_dir = os.path.join(REPO_ROOT, "studies", "study2_savant", "artifacts")
    out_dir = os.path.join(REPO_ROOT, "private_runs", "study2")
    os.makedirs(out_dir, exist_ok=True)

    if args.use_existing:
        variants_out = load_existing_b2(corpora_dir=corpora_dir, rag_cache_dir=rag_cache_dir, artifacts_dir=artifacts_dir)
    else:
        variants_out = build_b2_corpora_and_tasks(
            django_dir=django_dir,
            corpora_dir=corpora_dir,
            rag_cache_dir=rag_cache_dir,
            artifacts_dir=artifacts_dir,
            venv_py=venv_py,
        )
    if selected_arms == ["build"]:
        return

    cfg = load_config(REPO_ROOT)
    client = BenchClient(cfg.base_url, cfg.api_key, ca_file=cfg.ca_file, run_header=cfg.run_header, key_status_path=cfg.key_status_path)
    budget = BudgetGuard(client, cap_usd=args.cap_usd)
    print(f"\nStudy 2 v2.1 B2 live runs starting | baseline_spend=${budget.baseline_spend_usd:.4f} | cap=+${args.cap_usd:.2f}")

    if "savant" in selected_arms:
        run_savant_b2(variants_out, client=client, budget=budget, out_dir=out_dir, variants=variants)
    if "luna" in selected_arms:
        run_bm25h1_b2("gpt-6-luna-agentic-bm25h1-b2", "gpt-6-luna-agentic-rag", variants_out, client=client, budget=budget, out_dir=out_dir, venv_py=venv_py, variants=variants)
    if "sonnet" in selected_arms:
        run_bm25h1_b2("claude-sonnet-5.5-agentic-bm25h1-b2", "claude-sonnet-5.5-agentic-rag", variants_out, client=client, budget=budget, out_dir=out_dir, venv_py=venv_py, variants=variants)

    final_delta = budget.refresh_live_spend()
    print(f"\nStudy 2 v2.1 B2 live runs complete | additional_spend=${final_delta:.4f}")


if __name__ == "__main__":
    main()
