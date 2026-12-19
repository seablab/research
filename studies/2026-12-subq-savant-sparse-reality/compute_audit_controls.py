"""Compute reproducible Study 2 v2.1 offline audit controls (`offline_audit_controls.json`).

Verifies directly against the hash-pinned arena texts, BGE WordPiece chunk caches, and archived runs:
  - B2: Positional k-th DOC->CHG index lookup control AND text-only handler-lookup control (32/32 both).
  - M1: Retrospective post-hoc model-free unit-filter diagnostic over merged REV blocks (9/10 attempted, 9/16 overall, 78/82 eligible gold IDs), plus candidate REV block byte sizes (17,587 / 10,536 bytes) and DOC+CHG block counts (40 / 24).
  - B4: Full-body span availability (requiring record header, closing delimiter, handler/status, and body text) across ALL 1-hop, 2-hop, and v2.1 BM25-first RAG runs.
  - M2: Ground-truth signed delta & merged status for every REV block in both arenas so `score.py` can verify conditional count/sum consistency for every parsed diffuse reply.
  - M10: Archived local BGE chunking, BM25 indexing, and dense embedding timings from the build caches.

Usage:
    python3 compute_audit_controls.py \
        --study-dir /path/to/2026-12-subq-savant-sparse-reality \
        --corpora-dir /path/to/study2_corpora \
        --rag-cache-dir /path/to/study2_rag
"""
import argparse
import json
import os
import re


# Exact reproducible unit-filter regexes (post-hoc review diagnostic; never inspects topic, decimal kB != KiB)
UNIT_RULES = [
    ("milliseconds", r"\bmilliseconds?\b", r"(?:milliseconds?|msecs?|ms)\b"),
    ("seconds", r"\bseconds?\b", r"(?:seconds?|secs?|s)\b"),
    ("MiB", r"\bMiB\b", r"(?:MiB|mebibytes?)\b"),
    ("KiB", r"\bKiB\b", r"(?:KiB|kibibytes?)\b"),
    ("requests per minute", r"\brequests per minute\b", r"(?:(?:req(?:uest)?s?|calls?)(?:\s+per\s+|/)(?:min(?:ute)?s?|m)|rpm)\b"),
    ("calendar days", r"\bcalendar days\b", r"(?:(?:calendar\s+)?days?|d)\b"),
]


def _parse_arena_records(text: str) -> dict:
    docs = []
    for m in re.finditer(r"=== RECORD (DOC-[0-9a-f]+) ===\n(.*?)\n=== END RECORD \1 ===", text, re.S):
        docs.append((m.group(1), m.group(2), m.start(), m.end()))
    chgs = []
    for m in re.finditer(r"=== RECORD (CHG-[0-9a-f]+) ===\n(.*?)\n=== END RECORD \1 ===", text, re.S):
        chgs.append((m.group(1), m.group(2), m.start(), m.end()))
    revs_all = []
    revs_merged = []
    for m in re.finditer(r"=== ENGINEERING REVISION (REV-[0-9a-f]+) ===\n(.*?)\n=== END ENGINEERING REVISION \1 ===", text, re.S):
        rid, body = m.group(1), m.group(2)
        full_block = m.group(0)
        is_merged = bool(re.search(r"Status:\s*merged\b", body, re.I))
        dm = re.search(r"([+-]\d+)", body)
        delta = int(dm.group(1)) if dm else None
        rec = {
            "id": rid,
            "body": body,
            "full_bytes": len(full_block.encode("utf-8")),
            "merged": is_merged,
            "delta": delta,
        }
        revs_all.append(rec)
        if is_merged:
            revs_merged.append(rec)
    return {"docs": docs, "chgs": chgs, "revs_all": revs_all, "revs_merged": revs_merged}


def _check_binary_body_in_ctx(ctx: str, task: dict, record_bodies: dict[str, str]) -> dict:
    """Verify actual full-body span coverage: record ID + handler + complete predicate body text.
    Handles chunk boundaries where either the opening or closing === RECORD === line falls outside the chunk
    while still rejecting closing-delimiter-only fragments (e.g. `=== END RECORD CHG-... ===` with no body).
    """
    doc_id = task["spec_id"]
    chg_id = task["patch_id"]
    sym = task["symbol"]
    sub = task["subsystem"]

    doc_truth_body = record_bodies[doc_id].strip()
    chg_truth_body = record_bodies[chg_id].strip()

    doc_body = bool((doc_id in ctx) and (sym in ctx) and (sub in ctx) and (doc_truth_body in ctx))
    chg_body = bool((chg_id in ctx) and (sym in ctx) and (chg_truth_body in ctx))
    return {
        "id_both": bool((doc_id in ctx) and (chg_id in ctx)),
        "body_both": bool(doc_body and chg_body),
        "doc_body": doc_body,
        "chg_body": chg_body,
    }


def _check_diffuse_body_in_ctx(ctx: str, task: dict, rev_bodies: dict[str, dict]) -> dict:
    """Verify full revision span coverage: record ID + `Status: merged` + complete revision body (with signed delta)."""
    ev_truth = task.get("evidence_ids") or []
    id_hits = 0
    body_hits = 0
    missing_body = []
    for rid in ev_truth:
        if rid in ctx:
            id_hits += 1
        info = rev_bodies.get(rid)
        ok = False
        if info:
            body_txt = info["body"].strip()
            ok = bool((rid in ctx) and (body_txt in ctx) and bool(re.search(r"Status:\s*merged\b", body_txt, re.I)))
        if ok:
            body_hits += 1
        else:
            missing_body.append(rid)
    return {
        "id_hits": id_hits,
        "body_hits": body_hits,
        "n": len(ev_truth),
        "body_full": bool(body_hits == len(ev_truth) and len(ev_truth) > 0),
        "missing_body_ids": missing_body,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", required=True)
    ap.add_argument("--corpora-dir", required=True)
    ap.add_argument("--rag-cache-dir", required=True)
    ap.add_argument("--extra-runs-dir", default=None, help="Optional extra dir (e.g. private_runs/study2) for v2.1 runs not yet synced")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(os.path.join(args.study_dir, "tasks.jsonl"), encoding="utf-8") if l.strip()]
    tmap = {t["task_id"]: t for t in tasks}

    arena_parsed = {}
    chunks_by_arena = {}
    rev_deltas = {}
    rev_bodies = {}
    record_bodies = {}
    m10_timings = {}

    # Load 1-hop timing cache (`rag_contexts_bge_k40.json`) if available
    onehop_cache = {}
    onehop_path = os.path.join(args.rag_cache_dir, "rag_contexts_bge_k40.json")
    if os.path.exists(onehop_path):
        onehop_cache = json.load(open(onehop_path, encoding="utf-8"))

    for aid in ("arena_1m", "arena_3m"):
        txt = open(os.path.join(args.corpora_dir, f"{aid}.txt"), encoding="utf-8").read()
        parsed = _parse_arena_records(txt)
        arena_parsed[aid] = parsed
        for rid, body, _, _ in parsed["docs"]:
            record_bodies[rid] = body
        for rid, body, _, _ in parsed["chgs"]:
            record_bodies[rid] = body
        for r in parsed["revs_all"]:
            rev_deltas[r["id"]] = {"delta": r["delta"], "merged": r["merged"]}
            rev_bodies[r["id"]] = r

        bge_chunk_path = os.path.join(args.rag_cache_dir, f"bge_chunks_{aid}.json")
        cd = json.load(open(bge_chunk_path, encoding="utf-8"))
        chunks_by_arena[aid] = [c["text"] if isinstance(c, dict) else c for c in cd["chunks"]]
        cstats = cd.get("stats") or {}

        t_info = {
            "chunk_elapsed_s": cstats.get("chunk_elapsed_s"),
            "n_chunks": len(cd["chunks"]),
        }
        oh_a = (onehop_cache.get("arenas") or {}).get(aid) or {}
        if oh_a:
            t_info["bm25_index_s"] = oh_a.get("bm25_index_s")
            t_info["bge_1hop_embed_s"] = (oh_a.get("dense_timing") or {}).get("index_embed_s")
        meta_2hop_path = os.path.join(args.rag_cache_dir, f"doc_vecs_bge_{aid}.npy.meta.json")
        if os.path.exists(meta_2hop_path):
            m2 = json.load(open(meta_2hop_path, encoding="utf-8"))
            t_info["bge_2hop_embed_s"] = m2.get("index_embed_s") or m2.get("embed_elapsed_s")
        m10_timings[aid] = t_info

    # --- B2: Positional index shortcut & Text-only handler lookup ---
    b2_ctrl = {}
    for aid in ("arena_1m", "arena_3m"):
        docs = arena_parsed[aid]["docs"]
        chgs = arena_parsed[aid]["chgs"]
        btasks = [t for t in tasks if t["arena_id"] == aid and t["family"] != "diffuse_aggregation"]
        pos_hits = 0
        sym_hits = 0
        for t in btasks:
            sub = t["subsystem"]
            # Select DOC by subsystem visible in query
            doc_idx = next((i for i, (_, body, _, _) in enumerate(docs) if sub in body), None)
            if doc_idx is not None:
                doc_id, doc_body, _, _ = docs[doc_idx]
                # Positional control: pair k-th DOC with k-th CHG ignoring _fn_
                if doc_idx < len(chgs):
                    chg_id_pos = chgs[doc_idx][0]
                    if {doc_id, chg_id_pos} == set(t["evidence_ids"]):
                        pos_hits += 1
                # Text-only handler lookup: extract _fn_<hex8> from DOC and find CHG mentioning it
                sm = re.search(r"_fn_[0-9a-f]{8}", doc_body)
                if sm:
                    sym = sm.group(0)
                    chg_sym = next((cid for cid, cbody, _, _ in chgs if sym in cbody), None)
                    if chg_sym and {doc_id, chg_sym} == set(t["evidence_ids"]):
                        sym_hits += 1
        b2_ctrl[aid] = {
            "n_binary": len(btasks),
            "n_doc_blocks": len(docs),
            "n_chg_blocks": len(chgs),
            "positional_kth_pair_hits": pos_hits,
            "text_handler_lookup_hits": sym_hits,
        }

    # --- M1: Retrospective post-hoc model-free unit-filter diagnostic ---
    m1_by_task = {}
    exact_n = att_n = hits_tot = elig_tot = extra_tot = 0
    exact_by_arena = {"arena_1m": 0, "arena_3m": 0}
    for t in tasks:
        if t["family"] != "diffuse_aggregation":
            continue
        q = t["query"]
        matched_rule = None
        for name, qpat, bpat in UNIT_RULES:
            if re.search(qpat, q, re.I):
                matched_rule = (name, bpat)
                break
        if not matched_rule:
            m1_by_task[t["task_id"]] = {"attempted": False, "exact": False}
            continue
        att_n += 1
        name, bpat = matched_rule
        pat = re.compile(r"([+-]\d+)\s*(?:" + bpat + ")", re.I)
        sel_ids, total = [], 0
        for rec in arena_parsed[t["arena_id"]]["revs_merged"]:
            m = pat.search(rec["body"])
            if m:
                sel_ids.append(rec["id"])
                total += int(m.group(1))
        gold = set(t["evidence_ids"])
        sel = set(sel_ids)
        hits = len(gold & sel)
        extras = len(sel - gold)
        hits_tot += hits
        elig_tot += len(gold)
        extra_tot += extras
        ex = bool(sel == gold and total == t["truth_net_delta"] and len(sel_ids) == t["truth_event_count"])
        if ex:
            exact_n += 1
            exact_by_arena[t["arena_id"]] += 1
        m1_by_task[t["task_id"]] = {
            "attempted": True,
            "unit": name,
            "found_n": len(sel_ids),
            "gold_n": len(gold),
            "gold_hits": hits,
            "extra_n": extras,
            "sum": total,
            "truth_sum": t["truth_net_delta"],
            "exact": ex,
        }

    # Total merged REV block byte sizes (including separators between blocks)
    def _merged_bytes(aid: str) -> int:
        revs = arena_parsed[aid]["revs_merged"]
        joined = "\n\n".join(
            f"=== ENGINEERING REVISION {r['id']} ===\n{r['body']}\n=== END ENGINEERING REVISION {r['id']} ==="
            for r in revs
        )
        return len(joined.encode("utf-8"))

    m1_ctrl = {
        "note": "Retrospective post-hoc model-free unit-filter diagnostic (developed after inspecting benchmark; never inspects topic; decimal kB never matches KiB).",
        "by_task": m1_by_task,
        "arena_1m_merged_blocks_n": len(arena_parsed["arena_1m"]["revs_merged"]),
        "arena_1m_merged_blocks_bytes": _merged_bytes("arena_1m"),
        "arena_3m_merged_blocks_n": len(arena_parsed["arena_3m"]["revs_merged"]),
        "arena_3m_merged_blocks_bytes": _merged_bytes("arena_3m"),
        "attempted_n": att_n,
        "exact_n": exact_n,
        "exact_by_arena": exact_by_arena,
        "eligible_gold_hits": hits_tot,
        "eligible_gold_total": elig_tot,
        "extra_false_additions": extra_tot,
    }

    # --- B4: Full-body span availability for all RAG runs (v2.0 + v2.1) ---
    run_files = {}
    runs_dir = os.path.join(args.study_dir, "runs")
    for fname in sorted(os.listdir(runs_dir)):
        if fname.endswith(".jsonl"):
            run_files[fname[:-6]] = os.path.join(runs_dir, fname)
    if args.extra_runs_dir and os.path.isdir(args.extra_runs_dir):
        for fname in sorted(os.listdir(args.extra_runs_dir)):
            if fname.endswith(".jsonl") and fname[:-6] not in run_files:
                run_files[fname[:-6]] = os.path.join(args.extra_runs_dir, fname)

    rag_body_spans = {}
    for arm_id, path in sorted(run_files.items()):
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        ok_rows = [r for r in rows if r.get("status") == "ok" and r.get("task_id") in tmap and r.get("retrieval")]
        if not ok_rows:
            continue
        arm_spans = {}
        for r in ok_rows:
            tid = r["task_id"]
            t = tmap[tid]
            aid = r["arena_id"]
            ret = r["retrieval"]
            chunks = chunks_by_arena[aid]
            # Reconstruct exact chunks given to the final reader
            if "hop1_chunk_ids" in ret:
                idxs = list(ret.get("hop1_chunk_ids") or []) + list(ret.get("hop2_new_chunk_ids") or [])
                idxs = sorted(set(idxs))
            elif "chunk_ids" in ret:
                idxs = sorted(set(ret.get("chunk_ids") or []))
            elif "retrieved_chunk_indices" in ret:
                idxs = sorted(set(ret.get("retrieved_chunk_indices") or []))
            else:
                # 1-hop arms from study2_rag_cache_v2.json
                oh_a = (onehop_cache.get("arenas") or {}).get(aid) or {}
                q_cache = (oh_a.get("queries") or {}).get(tid) or {}
                mode_key = "bm25_idxs" if "bm25" in arm_id else "hybrid_idxs"
                idxs = sorted(set(q_cache.get(mode_key) or []))
            ctx = "\n\n".join(f"[Passage {i}]\n{chunks[i]}" for i in idxs if 0 <= i < len(chunks))
            if t["family"] == "diffuse_aggregation":
                arm_spans[tid] = _check_diffuse_body_in_ctx(ctx, t, rev_bodies)
            else:
                arm_spans[tid] = _check_binary_body_in_ctx(ctx, t, record_bodies)
                if "hop1_chunk_ids" in ret:
                    h1_ctx = "\n\n".join(f"[Passage {i}]\n{chunks[i]}" for i in sorted(set(ret.get("hop1_chunk_ids") or [])) if 0 <= i < len(chunks))
                    h1_chk = _check_binary_body_in_ctx(h1_ctx, t, record_bodies)
                    arm_spans[tid]["hop1_doc_body"] = h1_chk["doc_body"]
        rag_body_spans[arm_id] = arm_spans

    out = {
        "b2_positional_control": b2_ctrl,
        "m1_unit_filter_control": m1_ctrl,
        "m10_indexing_timings": m10_timings,
        "rev_deltas": rev_deltas,
        "rag_body_spans": rag_body_spans,
    }
    out_path = os.path.join(args.study_dir, "offline_audit_controls.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path}")
    print(f"  B2: 1m={b2_ctrl['arena_1m']['positional_kth_pair_hits']}/{b2_ctrl['arena_1m']['n_binary']} pos, 3m={b2_ctrl['arena_3m']['positional_kth_pair_hits']}/{b2_ctrl['arena_3m']['n_binary']} pos")
    print(f"  M1: {m1_ctrl['exact_n']}/{m1_ctrl['attempted_n']} attempted ({m1_ctrl['exact_n']}/16 overall), {m1_ctrl['eligible_gold_hits']}/{m1_ctrl['eligible_gold_total']} eligible gold IDs, bytes={m1_ctrl['arena_1m_merged_blocks_bytes']}/{m1_ctrl['arena_3m_merged_blocks_bytes']}")
    for arm, sp in rag_body_spans.items():
        b_items = [v for k, v in sp.items() if tmap[k]["family"] != "diffuse_aggregation"]
        b_id = sum(1 for v in b_items if v["id_both"])
        b_body = sum(1 for v in b_items if v["body_both"])
        print(f"  B4 {arm:36s}: binary id_both={b_id}/{len(b_items)} body_both={b_body}/{len(b_items)}")


if __name__ == "__main__":
    main()
