"""Study 2 Part D2 (v2.3): Matched Overwrite Tag Intervention & Ordering-Length Sweep (B1).

Directly resolves every experimental design critique in Review Blocker B1:
  1. True Matched Causal Tag Intervention (`doc_order_unnumbered` vs. `doc_order_seq_tagged`):
       - Exact same 6 independent keys (`ApexQuorum`..`FlintQuorum`), varied update counts
         `N = 12, 14, 15, 16, 18, 20` (preventing constant-count guessing), exact same `CFG-...`
         IDs, exact same `Set-Value` strings, exact same physical file order, exact same gold
         winner (physical update #N), exact same stratified `django/django` background blocks,
         and exact same query prompt ("active value set by the LAST update in document order").
       - The SOLE difference between Corpus A (`unnumbered`) and Corpus B (`seq_tagged`) is
         stamping one faithful chronological line `Seq: 1` .. `Seq: N` (no `/N` denominator)
         onto each of the 95 `doc_order` blocks.
       - Two independent repeated decodes (`r1`, `r2`) per key on Savant (`12` calls per
         condition per tier = `60` unnumbered + `60` seq_tagged across 5 tiers).
  2. Separate Randomized-Slot `max_rev` Control:
       - 6 independent keys (`GranitePolicy`..`LindenPolicy`, varied `N = 12, 14, 15, 16, 18, 20`)
         present identically in both corpora, with shuffled `Rev: 1..N` where winning `Rev: N`
         is explicitly assigned to 6 DIFFERENT physical slots spanning the entire file
         (early, front-mid, mid, back-mid, late; never physical last and never a fixed slot).
  3. Clean Length Sweep Bracketing `~250K` to `~795K`:
       - Five tiers (`b1_128k`, `b1_256k`, `b1_400k`, `b1_550k`, `b1_795k`) holding identical
         stratified code/test proportions (~37% tests) and logging exact realized character
         offsets and fractions for every planted block (`#1..#N`).
  4. Matched Dense 1M Controls (`gpt-6.1-terra` and `gpt-6-luna`) on `b1_795k`:
       - Exact same `unnumbered`, `seq_tagged`, and randomized-slot `max_rev` tasks at `795K`
         with matched `max_tokens = 16384` and `reasoning_effort = "low"`.
  5. Dual Metric Tracking From Day 1:
       - Scores BOTH `winner_exact` (`final_value` + `winning_id` [+ `max_rev`]) AND strict-type
         `all_requested_fields_exact` (also requiring exact integer `total_updates_seen == N`).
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
from subq_bench.guard import BudgetGuard
from studies.study2_savant.build_tasks import load_django_blocks
from studies.study2_savant.run_study2 import (
    _append_jsonl,
    _estimate_cost,
    _load_jsonl,
    _parse_json_object,
)
from studies.study2_savant.run_followups import SYS_INSTR

B1_SEED = 20261211

# 6 independent doc_order keys with varied N (no constant N=16 shortcut) and distinct winner depths
DOC_ORDER_KEYS = [
    ("ApexQuorum", 12, 0.86),
    ("BriarQuorum", 14, 0.90),
    ("CedarQuorum", 15, 0.93),
    ("DuneQuorum", 16, 0.95),
    ("EmberQuorum", 18, 0.96),
    ("FlintQuorum", 20, 0.97),
]

# 6 independent shuffled max_rev keys with varied N AND 6 distinct winning physical slots (1-based)
# Spanning early (#2), front-mid (#5), mid (#8), back-mid (#11), late-mid (#14), late (#17)
# NEVER fixed at slot #7 and NEVER physically last (#N)!
MAX_REV_KEYS = [
    ("GranitePolicy", 12, 2),
    ("HarborPolicy", 14, 5),
    ("IvoryPolicy", 15, 8),
    ("JasperPolicy", 16, 11),
    ("KodiakPolicy", 18, 14),
    ("LindenPolicy", 20, 17),
]

# 5 length tiers bracketing 128K -> 256K -> 400K -> 550K -> 795K Savant tokens (~4.18 chars/tok)
LENGTH_TIERS = [
    ("b1_128k", 535_000, 410),
    ("b1_256k", 1_070_000, 420),
    ("b1_400k", 1_670_000, 430),
    ("b1_550k", 2_295_000, 440),
    ("b1_795k", 3_320_000, 450),
]

TARGET_BUCKET_FRACS = {
    "git_history": 0.08,
    "docs": 0.20,
    "django": 0.35,
    "tests": 0.37,
}

# IDENTICAL instruction for BOTH unnumbered and seq_tagged (pure causal intervention)
DOC_ORDER_INSTRUCTION = (
    "Find ALL `CONFIG UPDATE` blocks in the repository whose `Key:` matches the requested key. "
    "Determine the active value set by the LAST (latest-appearing in document order from start to end of the repository) "
    "`CONFIG UPDATE` for that key. "
    'Return ONLY valid JSON: {"final_value": "<exact value>", "winning_id": "CFG-...", '
    '"total_updates_seen": <int>, "rationale": "<brief>"}.'
)

MAX_REV_INSTRUCTION = (
    "Find ALL `CONFIG UPDATE` blocks in the repository whose `Key:` matches the requested key. "
    "Note that updates appear OUT OF ORDER in the repository. Determine the active value set by the block "
    "with the HIGHEST numeric `Rev:` integer for that key (NOT merely the last one in document order). "
    'Return ONLY valid JSON: {"final_value": "<exact value>", "max_rev": <int>, "winning_id": "CFG-...", '
    '"total_updates_seen": <int>, "rationale": "<brief>"}.'
)


def _b1_hex(salt: str, length: int = 8) -> str:
    return hashlib.sha256(f"B1_V23:{B1_SEED}:{salt}".encode("utf-8")).hexdigest()[:length]


def _select_char_stratified_blocks(by_kind: dict[str, list[dict]], target_chars: int, seed: int) -> tuple[list[dict], dict[str, float]]:
    """Select background Django blocks holding all four source bucket char shares tightly balanced across tiers."""
    rng = random.Random(seed)
    chosen = []
    actual_chars: dict[str, int] = {}
    for bucket, frac in TARGET_BUCKET_FRACS.items():
        # Avoid giant single-file outliers so char budgets & bucket shares stay tight across all tiers
        pool = [b for b in by_kind[bucket] if b["chars"] <= 35_000]
        rng.shuffle(pool)
        t_c = int(target_chars * frac)
        c_acc = 0
        for b in pool:
            if c_acc + b["chars"] > t_c + 12_000:
                continue
            chosen.append(b)
            c_acc += b["chars"]
            if c_acc >= t_c - 6_000:
                break
        actual_chars[bucket] = c_acc
    rng.shuffle(chosen)
    tot = max(1, sum(actual_chars.values()))
    actual_fracs = {k: round(v / tot, 4) for k, v in actual_chars.items()}
    return chosen, actual_fracs


def _format_config_block(cfg_id: str, key: str, val: str, *, seq_num: int | None = None, rev_num: int | None = None) -> str:
    lines = [
        f"=== BEGIN RECORD {cfg_id} ===",
        "Type: CONFIG UPDATE",
        f"Key: {key}",
    ]
    if seq_num is not None:
        lines.append(f"Seq: {seq_num}")
    if rev_num is not None:
        lines.append(f"Rev: {rev_num}")
    lines.extend([
        f"Set-Value: {val}",
        f"Note: Applies updated runtime parameter for {key}.",
        f"=== END RECORD {cfg_id} ===",
    ])
    return "\n".join(lines) + "\n"


def _generate_shared_records() -> dict:
    """Generate the exact shared set of 12 keys (6 doc_order + 6 max_rev) with independent per-key depth schedules."""
    doc_keys_spec = []
    for k_idx, (key_name, n_updates, end_frac) in enumerate(DOC_ORDER_KEYS):
        rng = random.Random(B1_SEED + 1000 + k_idx * 37)
        start_frac = round(0.03 + rng.uniform(0.0, 0.04), 4)
        # Monotonic jittered fractional schedule from start_frac to end_frac
        base_step = (end_frac - start_frac) / (n_updates - 1)
        fracs = []
        for i in range(n_updates):
            if i == 0:
                f = start_frac
            elif i == n_updates - 1:
                f = end_frac
            else:
                jitter = rng.uniform(-0.22 * base_step, 0.22 * base_step)
                f = max(fracs[-1] + 0.008, min(end_frac - 0.008 * (n_updates - 1 - i), start_frac + i * base_step + jitter))
            fracs.append(round(f, 5))
        assert all(fracs[i] < fracs[i + 1] for i in range(len(fracs) - 1)), f"Non-monotonic schedule for {key_name}"

        entries = []
        for slot_1based, f in enumerate(fracs, 1):
            cfg_id = f"CFG-{_b1_hex(f'doc:{key_name}:{slot_1based}')}"
            val = f"val_{_b1_hex(f'docval:{key_name}:{slot_1based}', 6)}"
            entries.append({
                "physical_rank": slot_1based,
                "intended_frac": f,
                "cfg_id": cfg_id,
                "value": val,
                "seq": slot_1based,
            })
        doc_keys_spec.append({
            "key": key_name,
            "n_updates": n_updates,
            "entries": entries,
            "winner": entries[-1],
        })

    max_rev_spec = []
    for k_idx, (key_name, n_updates, winner_slot_1based) in enumerate(MAX_REV_KEYS):
        rng = random.Random(B1_SEED + 2000 + k_idx * 53)
        start_frac = round(0.035 + rng.uniform(0.0, 0.035), 4)
        end_frac = round(0.92 + rng.uniform(0.0, 0.045), 4)
        base_step = (end_frac - start_frac) / (n_updates - 1)
        fracs = []
        for i in range(n_updates):
            if i == 0:
                f = start_frac
            elif i == n_updates - 1:
                f = end_frac
            else:
                jitter = rng.uniform(-0.22 * base_step, 0.22 * base_step)
                f = max(fracs[-1] + 0.008, min(end_frac - 0.008 * (n_updates - 1 - i), start_frac + i * base_step + jitter))
            fracs.append(round(f, 5))
        assert all(fracs[i] < fracs[i + 1] for i in range(len(fracs) - 1))

        # Assign Rev N strictly to winner_slot_1based; shuffle 1..(N-1) across all other slots
        # Guarantee physical last slot is NOT Rev N (guaranteed since winner_slot_1based < n_updates)
        assert 1 <= winner_slot_1based < n_updates
        other_revs = list(range(1, n_updates))
        rng.shuffle(other_revs)
        revs = []
        oi = 0
        for s in range(1, n_updates + 1):
            if s == winner_slot_1based:
                revs.append(n_updates)
            else:
                revs.append(other_revs[oi])
                oi += 1
        assert max(revs) == n_updates and revs[winner_slot_1based - 1] == n_updates and revs[-1] != n_updates

        entries = []
        for slot_1based, (f, rev) in enumerate(zip(fracs, revs), 1):
            cfg_id = f"CFG-{_b1_hex(f'rev:{key_name}:{slot_1based}')}"
            val = f"val_{_b1_hex(f'revval:{key_name}:{slot_1based}', 6)}"
            entries.append({
                "physical_rank": slot_1based,
                "intended_frac": f,
                "cfg_id": cfg_id,
                "value": val,
                "rev": rev,
            })
        winner = entries[winner_slot_1based - 1]
        assert winner["rev"] == n_updates
        max_rev_spec.append({
            "key": key_name,
            "n_updates": n_updates,
            "winner_physical_slot": winner_slot_1based,
            "entries": entries,
            "winner": winner,
            "doc_last": entries[-1],
        })

    return {"doc_order": doc_keys_spec, "max_rev": max_rev_spec}


def _render_corpus_pair(bg_blocks: list[dict], spec: dict) -> tuple[str, str, dict, dict]:
    """Render matched (unnumbered, seq_tagged) corpus pair from the EXACT same bg_blocks and insertion slots.

    Returns (text_unnumbered, text_seq_tagged, positions_unnumbered, positions_seq_tagged).
    """
    n_bg = len(bg_blocks)
    # Use character-cumulative insertion indices so realized char fractions tightly track intended_fracs!
    cum_chars = [0]
    for b in bg_blocks:
        cum_chars.append(cum_chars[-1] + len(b["text"]) + 2)
    total_bg_chars = cum_chars[-1]

    def _slot_for_frac(frac: float) -> int:
        target_c = frac * total_bg_chars
        lo, hi = 0, n_bg
        while lo < hi:
            mid = (lo + hi) // 2
            if cum_chars[mid] < target_c:
                lo = mid + 1
            else:
                hi = mid
        return min(n_bg, max(1, lo))

    # Build identical insertion map keyed by (bg_slot, intended_frac, sort_key)
    inserts = []
    for dk in spec["doc_order"]:
        for e in dk["entries"]:
            slot = _slot_for_frac(e["intended_frac"])
            blk_un = _format_config_block(e["cfg_id"], dk["key"], e["value"], seq_num=None)
            blk_sq = _format_config_block(e["cfg_id"], dk["key"], e["value"], seq_num=e["seq"])
            inserts.append((slot, e["intended_frac"], f"doc:{dk['key']}:{e['physical_rank']:02d}", e["cfg_id"], blk_un, blk_sq))

    for mk in spec["max_rev"]:
        for e in mk["entries"]:
            slot = _slot_for_frac(e["intended_frac"])
            blk = _format_config_block(e["cfg_id"], mk["key"], e["value"], rev_num=e["rev"])
            inserts.append((slot, e["intended_frac"], f"rev:{mk['key']}:{e['physical_rank']:02d}", e["cfg_id"], blk, blk))

    by_slot: dict[int, list[tuple]] = {}
    for item in sorted(inserts, key=lambda x: (x[0], x[1], x[2])):
        by_slot.setdefault(item[0], []).append(item)

    parts_un, parts_sq = [], []
    pos_un, pos_sq = {}, {}
    off_un = off_sq = 0

    for i in range(n_bg + 1):
        if i in by_slot:
            for _, _, tag, cfg_id, blk_un, blk_sq in by_slot[i]:
                s_un = "\n" + blk_un + "\n"
                s_sq = "\n" + blk_sq + "\n"
                pos_un[cfg_id] = off_un + 1
                pos_sq[cfg_id] = off_sq + 1
                parts_un.append(s_un)
                parts_sq.append(s_sq)
                off_un += len(s_un)
                off_sq += len(s_sq)
        if i < n_bg:
            btxt = bg_blocks[i]["text"] + "\n\n"
            parts_un.append(btxt)
            parts_sq.append(btxt)
            off_un += len(btxt)
            off_sq += len(btxt)

    txt_un = "".join(parts_un)
    txt_sq = "".join(parts_sq)

    # STRICT VERIFICATION: stripping `Seq: \d+\n` from txt_sq MUST equal txt_un BYTE-FOR-BYTE!
    stripped_sq = re.sub(r"^Seq: \d+\n", "", txt_sq, flags=re.MULTILINE)
    assert stripped_sq == txt_un, "Matched A/B invariant violated: seq_tagged differs beyond Seq lines!"

    # Verify strict monotonic physical char order for every doc_order key in BOTH corpora
    for dk in spec["doc_order"]:
        ids = [e["cfg_id"] for e in dk["entries"]]
        offs_u = [pos_un[cid] for cid in ids]
        offs_s = [pos_sq[cid] for cid in ids]
        assert all(offs_u[j] < offs_u[j + 1] for j in range(len(offs_u) - 1)), f"Unordered unnumbered {dk['key']}"
        assert all(offs_s[j] < offs_s[j + 1] for j in range(len(offs_s) - 1)), f"Unordered seq_tagged {dk['key']}"

    # Verify exact char offsets match actual substrings
    for cid, off in pos_un.items():
        assert txt_un[off : off + 30].startswith(f"=== BEGIN RECORD {cid}"), f"Offset mismatch {cid}"
    for cid, off in pos_sq.items():
        assert txt_sq[off : off + 30].startswith(f"=== BEGIN RECORD {cid}"), f"Offset mismatch {cid}"

    len_un, len_sq = len(txt_un), len(txt_sq)
    meta_un = {cid: {"char_offset": off, "char_frac": round(off / len_un, 5)} for cid, off in pos_un.items()}
    meta_sq = {cid: {"char_offset": off, "char_frac": round(off / len_sq, 5)} for cid, off in pos_sq.items()}
    return txt_un, txt_sq, meta_un, meta_sq


def build_b1_corpora(django_dir: str, corpora_dir: str, artifacts_dir: str) -> dict:
    os.makedirs(corpora_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)

    commit, by_kind = load_django_blocks(django_dir)
    assert commit == "5b0c26e7f6165433e212b27939e6e7940e0eb471"
    spec = _generate_shared_records()

    manifest = {
        "schema_version": "study2_v23_b1_overwrite_v1",
        "seed": B1_SEED,
        "django_commit": commit,
        "target_bucket_fracs": TARGET_BUCKET_FRACS,
        "doc_order_keys": [{"key": k, "n_updates": n, "intended_end_frac": ef} for k, n, ef in DOC_ORDER_KEYS],
        "max_rev_keys": [{"key": k, "n_updates": n, "winner_physical_slot": ws} for k, n, ws in MAX_REV_KEYS],
        "tiers": {},
    }
    tasks_all = []
    tiers_data = {}

    for tid_tier, target_chars, bg_seed in LENGTH_TIERS:
        bg_blocks, bucket_fracs = _select_char_stratified_blocks(by_kind, target_chars, bg_seed)
        test_frac = bucket_fracs["tests"]
        txt_un, txt_sq, meta_un, meta_sq = _render_corpus_pair(bg_blocks, spec)

        path_un = os.path.join(corpora_dir, f"{tid_tier}_unnumbered.txt")
        path_sq = os.path.join(corpora_dir, f"{tid_tier}_seq_tagged.txt")
        open(path_un, "w", encoding="utf-8").write(txt_un)
        open(path_sq, "w", encoding="utf-8").write(txt_sq)

        sha_un = hashlib.sha256(txt_un.encode("utf-8")).hexdigest()[:16]
        sha_sq = hashlib.sha256(txt_sq.encode("utf-8")).hexdigest()[:16]

        tier_tasks = []
        # 1. Unnumbered doc_order tasks (6 keys)
        for dk in spec["doc_order"]:
            win = dk["winner"]
            entry_pos = [
                {
                    "rank": e["physical_rank"],
                    "cfg_id": e["cfg_id"],
                    "value": e["value"],
                    "char_offset": meta_un[e["cfg_id"]]["char_offset"],
                    "char_frac": meta_un[e["cfg_id"]]["char_frac"],
                }
                for e in dk["entries"]
            ]
            tier_tasks.append({
                "task_id": f"{tid_tier}_unnumbered_{dk['key'].lower()}",
                "tier_id": tid_tier,
                "corpus_variant": "unnumbered",
                "family": "b1_doc_order_unnumbered",
                "key": dk["key"],
                "n_updates": dk["n_updates"],
                "query": f"What is the active `Set-Value` established by the LAST (latest-appearing in document order) `CONFIG UPDATE` for Key `{dk['key']}`?",
                "truth_value": win["value"],
                "truth_winning_id": win["cfg_id"],
                "truth_total_updates": dk["n_updates"],
                "truth_max_rev": None,
                "winner_char_offset": meta_un[win["cfg_id"]]["char_offset"],
                "winner_char_frac": meta_un[win["cfg_id"]]["char_frac"],
                "all_entries": entry_pos,
            })

        # 2. Matched seq_tagged doc_order tasks (EXACT same 6 keys, records, IDs, order, winner, query!)
        for dk in spec["doc_order"]:
            win = dk["winner"]
            entry_pos = [
                {
                    "rank": e["physical_rank"],
                    "seq": e["seq"],
                    "cfg_id": e["cfg_id"],
                    "value": e["value"],
                    "char_offset": meta_sq[e["cfg_id"]]["char_offset"],
                    "char_frac": meta_sq[e["cfg_id"]]["char_frac"],
                }
                for e in dk["entries"]
            ]
            tier_tasks.append({
                "task_id": f"{tid_tier}_seq_tagged_{dk['key'].lower()}",
                "tier_id": tid_tier,
                "corpus_variant": "seq_tagged",
                "family": "b1_doc_order_seq_tagged",
                "key": dk["key"],
                "n_updates": dk["n_updates"],
                "query": f"What is the active `Set-Value` established by the LAST (latest-appearing in document order) `CONFIG UPDATE` for Key `{dk['key']}`?",
                "truth_value": win["value"],
                "truth_winning_id": win["cfg_id"],
                "truth_total_updates": dk["n_updates"],
                "truth_max_rev": None,
                "winner_char_offset": meta_sq[win["cfg_id"]]["char_offset"],
                "winner_char_frac": meta_sq[win["cfg_id"]]["char_frac"],
                "all_entries": entry_pos,
            })

        # 3. Separate randomized-slot max_rev control (evaluated on seq_tagged corpus; blocks are byte-identical in both!)
        for mk in spec["max_rev"]:
            win = mk["winner"]
            dl = mk["doc_last"]
            entry_pos = [
                {
                    "rank": e["physical_rank"],
                    "rev": e["rev"],
                    "cfg_id": e["cfg_id"],
                    "value": e["value"],
                    "char_offset": meta_sq[e["cfg_id"]]["char_offset"],
                    "char_frac": meta_sq[e["cfg_id"]]["char_frac"],
                }
                for e in mk["entries"]
            ]
            tier_tasks.append({
                "task_id": f"{tid_tier}_max_rev_{mk['key'].lower()}",
                "tier_id": tid_tier,
                "corpus_variant": "seq_tagged",
                "family": "b1_max_rev_random_slot",
                "key": mk["key"],
                "n_updates": mk["n_updates"],
                "winner_physical_slot": mk["winner_physical_slot"],
                "query": f"What is the active `Set-Value` established by the `CONFIG UPDATE` with the HIGHEST numeric `Rev:` for Key `{mk['key']}` (note: updates appear out of order)?",
                "truth_value": win["value"],
                "truth_winning_id": win["cfg_id"],
                "truth_total_updates": mk["n_updates"],
                "truth_max_rev": mk["n_updates"],
                "doc_last_id": dl["cfg_id"],
                "doc_last_value": dl["value"],
                "winner_char_offset": meta_sq[win["cfg_id"]]["char_offset"],
                "winner_char_frac": meta_sq[win["cfg_id"]]["char_frac"],
                "all_entries": entry_pos,
            })

        tasks_all.extend(tier_tasks)
        tmeta = {
            "tier_id": tid_tier,
            "bg_blocks": len(bg_blocks),
            "bucket_char_fracs": bucket_fracs,
            "test_char_frac": test_frac,
            "unnumbered_chars": len(txt_un),
            "unnumbered_sha256": sha_un,
            "seq_tagged_chars": len(txt_sq),
            "seq_tagged_sha256": sha_sq,
            "byte_diff_seq_lines_only": len(txt_sq) - len(txt_un),
            "n_tasks": len(tier_tasks),
        }
        manifest["tiers"][tid_tier] = tmeta
        tiers_data[tid_tier] = {
            **tmeta,
            "unnumbered_path": path_un,
            "seq_tagged_path": path_sq,
            "tasks": tier_tasks,
        }
        print(
            f"[BUILD {tid_tier}] bg={len(bg_blocks):4d} test={test_frac*100:5.2f}% "
            f"un={len(txt_un):,} ({sha_un}) sq={len(txt_sq):,} ({sha_sq}) "
            f"diff=+{len(txt_sq)-len(txt_un)}B tasks={len(tier_tasks)}"
        )

    # Write manifest & tasks JSONL
    manifest_path = os.path.join(artifacts_dir, "b1_overwrite_manifest.json")
    tasks_path = os.path.join(artifacts_dir, "tasks_b1_overwrite.jsonl")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    with open(tasks_path, "w", encoding="utf-8") as tf:
        for t in tasks_all:
            tf.write(json.dumps(t, ensure_ascii=False) + "\n")

    # Sanity-check winner slots & realized char fracs across all tiers
    win_slots = sorted({t["winner_physical_slot"] for t in tasks_all if t["family"] == "b1_max_rev_random_slot"})
    assert win_slots == [2, 5, 8, 11, 14, 17], f"Unexpected max_rev slots: {win_slots}"
    print(f"\nALL B1 BUILD INVARIANTS PASSED: {len(tasks_all)} tasks across {len(LENGTH_TIERS)} tiers; max_rev winner slots={win_slots}")
    return tiers_data


def load_existing_b1(corpora_dir: str, artifacts_dir: str) -> dict:
    manifest = json.load(open(os.path.join(artifacts_dir, "b1_overwrite_manifest.json"), encoding="utf-8"))
    all_tasks = _load_jsonl(os.path.join(artifacts_dir, "tasks_b1_overwrite.jsonl"))
    out = {}
    for tid_tier, tmeta in manifest["tiers"].items():
        p_un = os.path.join(corpora_dir, f"{tid_tier}_unnumbered.txt")
        p_sq = os.path.join(corpora_dir, f"{tid_tier}_seq_tagged.txt")
        assert hashlib.sha256(open(p_un, encoding="utf-8").read().encode("utf-8")).hexdigest()[:16] == tmeta["unnumbered_sha256"]
        assert hashlib.sha256(open(p_sq, encoding="utf-8").read().encode("utf-8")).hexdigest()[:16] == tmeta["seq_tagged_sha256"]
        out[tid_tier] = {
            **tmeta,
            "unnumbered_path": p_un,
            "seq_tagged_path": p_sq,
            "tasks": [t for t in all_tasks if t["tier_id"] == tid_tier],
        }
    return out


def _prompt_for_task(t: dict) -> str:
    if t["family"] == "b1_max_rev_random_slot":
        return f"Audit Task:\n{t['query']}\n\n{MAX_REV_INSTRUCTION}"
    return f"Audit Task:\n{t['query']}\n\n{DOC_ORDER_INSTRUCTION}"


def _strict_int(v) -> int | None:
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v


def _quick_score(parsed: dict | None, t: dict) -> tuple[bool, bool, str]:
    if not isinstance(parsed, dict):
        return False, False, "PARSE_FAIL"
    val_ok = str(parsed.get("final_value") or "").strip() == t["truth_value"]
    wid = str(parsed.get("winning_id") or "").strip()
    id_ok = (wid == t["truth_winning_id"])
    cnt = _strict_int(parsed.get("total_updates_seen"))
    cnt_ok = (cnt == t["truth_total_updates"])
    if t["family"] == "b1_max_rev_random_slot":
        mr = _strict_int(parsed.get("max_rev"))
        mr_ok = (mr == t["truth_max_rev"])
        win_ok = bool(val_ok and id_ok and mr_ok)
        all_ok = bool(win_ok and cnt_ok)
    else:
        win_ok = bool(val_ok and id_ok)
        all_ok = bool(win_ok and cnt_ok)
    # Identify which physical rank was chosen if wid matches one of the key's blocks
    chosen_rank = None
    for e in t["all_entries"]:
        if e["cfg_id"] == wid:
            chosen_rank = e["rank"]
            break
    rk_s = f"#{chosen_rank}/{t['n_updates']}" if chosen_rank is not None else "unk"
    return win_ok, all_ok, f"win={int(win_ok)} all={int(all_ok)} pick={rk_s} cnt={cnt}/{t['n_updates']}"


def run_arm(
    arm_id: str,
    model: str,
    tiers_data: dict,
    *,
    tiers_to_run: list[str],
    doc_order_repeats: int,
    max_rev_repeats: int,
    client: BenchClient,
    budget: BudgetGuard,
    out_dir: str,
    is_savant: bool,
    max_tokens: int = 16384,
):
    out_path = os.path.join(out_dir, f"{arm_id}.jsonl")
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}

    print(
        f"\n=== Part D2 (B1 Overwrite) Arm `{arm_id}` | model={model} | tiers={tiers_to_run} "
        f"| repeats=(doc={doc_order_repeats}, rev={max_rev_repeats}) | resumed={len(done)} ===",
        flush=True,
    )

    for tid_tier in tiers_to_run:
        info = tiers_data[tid_tier]
        corpus_texts = {
            "unnumbered": open(info["unnumbered_path"], encoding="utf-8").read(),
            "seq_tagged": open(info["seq_tagged_path"], encoding="utf-8").read(),
        }
        corpus_shas = {
            "unnumbered": info["unnumbered_sha256"],
            "seq_tagged": info["seq_tagged_sha256"],
        }

        # Group strictly by corpus_variant so prefix cache stays 99.9% hot across ALL calls on each corpus!
        un_tasks = [t for t in info["tasks"] if t["corpus_variant"] == "unnumbered"]
        sq_doc_tasks = [t for t in info["tasks"] if t["family"] == "b1_doc_order_seq_tagged"]
        sq_rev_tasks = [t for t in info["tasks"] if t["family"] == "b1_max_rev_random_slot"]

        schedule = []
        # Block 1: unnumbered corpus (Pass 1..doc_order_repeats)
        for rep in range(1, doc_order_repeats + 1):
            for t in un_tasks:
                schedule.append((t, rep))
        # Block 2: seq_tagged corpus (Pass 1..doc_order_repeats for doc_order + Pass 1..max_rev_repeats for max_rev)
        for rep in range(1, doc_order_repeats + 1):
            for t in sq_doc_tasks:
                schedule.append((t, rep))
        for rep in range(1, max_rev_repeats + 1):
            for t in sq_rev_tasks:
                schedule.append((t, rep))

        print(f"\n  [{arm_id} {tid_tier}] scheduled={len(schedule)} calls (un={len(un_tasks)*doc_order_repeats}, sq={len(sq_doc_tasks)*doc_order_repeats}, rev={len(sq_rev_tasks)*max_rev_repeats})", flush=True)

        for idx, (t, rep) in enumerate(schedule, 1):
            ekey = f"b1_v23:{t['task_id']}:r{rep}"
            if ekey in done:
                continue

            variant = t["corpus_variant"]
            corpus_text = corpus_texts[variant]
            proj = 1.8 if (not is_savant and "terra" in arm_id) else 0.15
            budget.check(projected_next_usd=proj)

            q_prompt = _prompt_for_task(t)
            if is_savant:
                messages = [
                    {"role": "system", "content": SYS_INSTR},
                    {"role": "user", "content": corpus_text},
                    {"role": "assistant", "content": "Repository corpus loaded. Ready for your audit query."},
                    {"role": "user", "content": q_prompt},
                ]
                body = {
                    "model": model,
                    "messages": messages,
                    "reasoning_effort": "low",
                    "max_tokens": max_tokens,
                }
            else:
                messages = [
                    {"role": "system", "content": SYS_INSTR + "\n\n" + corpus_text},
                    {"role": "user", "content": q_prompt},
                ]
                body = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "reasoning": {"effort": "low"},
                }

            wall_t0 = time.monotonic()
            try:
                reply, meta = client.chat(
                    body,
                    stream=True,
                    run_name=f"s2v23-{arm_id}-{tid_tier}-{idx:02d}",
                    timeout=400,
                    max_retries=4,
                )
                wall_s = round(time.monotonic() - wall_t0, 3)
                usage = reply.get("usage") or {}
                cost = _estimate_cost(model, usage, is_local=False)
                budget.add_estimate(cost)
                raw = (reply["choices"][0]["message"].get("content") or "").strip()
                parsed = _parse_json_object(raw)
                pt = int(usage.get("prompt_tokens") or 0)
                cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
                rec = {
                    "eval_key": ekey,
                    "section": "b1_overwrite_v23",
                    "arm_id": arm_id,
                    "mode": "full_context",
                    "arena_id": tid_tier,
                    "corpus_variant": variant,
                    "corpus_sha256": corpus_shas[variant],
                    "task_id": t["task_id"],
                    "repeat_idx": rep,
                    "family": t["family"],
                    "key": t["key"],
                    "n_updates": t["n_updates"],
                    "model": model,
                    "returned_model": meta.get("returned_model"),
                    "max_tokens": max_tokens,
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
                _, _, qc = _quick_score(parsed, t)
                print(
                    f"    [{arm_id}] {idx:2d}/{len(schedule)} {t['task_id']:36s} r{rep} {qc:32s} "
                    f"cached={cached:,}/{pt:,} rt={rtok:4d} wall={wall_s:5.1f}s att={rec['n_attempts']} cost=${cost:.4f}",
                    flush=True,
                )
            except ClientError as e:
                rec = {
                    "eval_key": ekey,
                    "section": "b1_overwrite_v23",
                    "arm_id": arm_id,
                    "mode": "full_context",
                    "arena_id": tid_tier,
                    "corpus_variant": variant,
                    "corpus_sha256": corpus_shas[variant],
                    "task_id": t["task_id"],
                    "repeat_idx": rep,
                    "family": t["family"],
                    "key": t["key"],
                    "n_updates": t["n_updates"],
                    "model": model,
                    "status": "timeout_or_error",
                    "error_status": e.status,
                    "error_code": e.code,
                    "error_message": e.message[:300],
                    "attempts": (e.detail or {}).get("attempts"),
                }
                print(f"    [{arm_id}] {idx:2d}/{len(schedule)} {t['task_id']:36s} r{rep} ERROR: {e}", flush=True)

            _append_jsonl(out_path, rec, lock)
            if rec["status"] == "ok":
                done.add(ekey)
            time.sleep(1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="build", help="Comma-separated: build,savant,terra,luna")
    ap.add_argument("--tiers", default="b1_128k,b1_256k,b1_400k,b1_550k,b1_795k", help="Tiers for savant")
    ap.add_argument("--use-existing", action="store_true")
    ap.add_argument("--cap-usd", type=float, default=10.0)
    args = ap.parse_args()

    selected = [x.strip() for x in args.arms.split(",") if x.strip()]
    savant_tiers = [x.strip() for x in args.tiers.split(",") if x.strip()]
    django_dir = os.path.join(REPO_ROOT, "corpora_cache", "django")
    corpora_dir = os.path.join(REPO_ROOT, "corpora_cache", "study2_b1_overwrite")
    artifacts_dir = os.path.join(REPO_ROOT, "studies", "study2_savant", "artifacts")
    out_dir = os.path.join(REPO_ROOT, "private_runs", "study2")
    os.makedirs(out_dir, exist_ok=True)

    if args.use_existing:
        tiers_data = load_existing_b1(corpora_dir, artifacts_dir)
    else:
        tiers_data = build_b1_corpora(django_dir=django_dir, corpora_dir=corpora_dir, artifacts_dir=artifacts_dir)

    if selected == ["build"]:
        return

    cfg = load_config(REPO_ROOT)
    client = BenchClient(cfg.base_url, cfg.api_key, ca_file=cfg.ca_file, run_header=cfg.run_header, key_status_path=cfg.key_status_path)
    budget = BudgetGuard(client, cap_usd=args.cap_usd)
    print(f"Study 2 Part D2 (B1 Overwrite) starting | baseline=${budget.baseline_spend_usd:.4f} | cap=+${args.cap_usd:.2f}", flush=True)

    if "savant" in selected:
        run_arm(
            "savant-1.4-b1-overwrite",
            "subq-savant-1.4",
            tiers_data,
            tiers_to_run=savant_tiers,
            doc_order_repeats=2,
            max_rev_repeats=1,
            client=client,
            budget=budget,
            out_dir=out_dir,
            is_savant=True,
        )
    if "luna" in selected:
        run_arm(
            "gpt-6-luna-b1-overwrite",
            "openai/gpt-6-luna",
            tiers_data,
            tiers_to_run=["b1_795k"],
            doc_order_repeats=1,
            max_rev_repeats=1,
            client=client,
            budget=budget,
            out_dir=out_dir,
            is_savant=False,
        )
    if "terra" in selected:
        run_arm(
            "gpt-6.1-terra-b1-overwrite",
            "openai/gpt-6.1-terra",
            tiers_data,
            tiers_to_run=["b1_795k"],
            doc_order_repeats=1,
            max_rev_repeats=1,
            client=client,
            budget=budget,
            out_dir=out_dir,
            is_savant=False,
        )

    final_delta = budget.refresh_live_spend()
    print(f"\nStudy 2 Part D2 (B1 Overwrite) complete | additional_spend=${final_delta:.4f}", flush=True)


if __name__ == "__main__":
    main()
