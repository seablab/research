"""Study 2 Part D (v2.2): Sparse-Attention Stress Test (Fan-Out Scaling, State Overwrite & Controlled Length Sweep).

Directly tests the core architectural critique of content-based Subquadratic Sparse Attention (SSA)
vs. true dense attention (`gpt-6.1-terra-full-1m`, `gpt-6-luna-full-1m`) AND tests Subquadratic's
length-robustness claim with zero M3 confounds:

  1. Zero-Ambiguity Fan-Out Scaling (`K = 4, 12, 24, 48` committed entries, 2 accounts per K = 8 tasks):
       - Exact account tag + unambiguous `Status: COMMITTED` vs `Status: VOIDED` (same account, same
         delta magnitude distribution 2..12, zero synonym disputes, zero unit ambiguity).
       - Measures BOTH exact full-set accuracy AND per-entry recall (`hits / K`), voided false-positive rate,
         and conditional arithmetic consistency.
  2. Chronological State Overwrite (`N = 16` identical-format updates per key, 4 tasks):
       - 2 document-order last-write-wins tasks (NO sequence number: 16 identical-looking updates for the
         exact same key across 4%..96% depth; content similarity is identical, so only document order wins).
       - 2 out-of-order explicit revision tasks (`Rev: 1..16` shuffled so `Rev: 16` sits in the front half
         <45% depth while an older `Rev` sits last >90% depth).
  3. Fresh Shuffled Binary Control (`n = 4`: 2 contra + 2 nocontra, strict derangement `0/4` positional shortcut):
       - Held constant across 256K, 795K, and 2.88M to test controlled binary length scaling.
  4. True Controlled Length Sweep (ZERO M3 confounds):
       - Exact same 16 tasks, exact same planted records, exact same distractor counts (216 ledger entries,
         64 config updates, 8 DOC/CHG), and exact same relative depth fractions embedded in THREE
         independent stratified `django/django` backgrounds: `ssa_256k` (~250K tok), `ssa_795k` (~795K tok),
         and `ssa_2880k` (~2.88M tok).
  5. Matched Output Headroom (`max_tokens = 16384`) across ALL models (`subq-savant-1.4`, `gpt-6.1-terra`,
     `gpt-6-luna`) to eliminate M5 output-cap confounds.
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
)
from studies.study2_savant.run_followups import SYS_INSTR

SSA_SEED = 20261210

FANOUT_ACCOUNTS = [
    (4, 2, "KestrelPool"),
    (4, 2, "OspreyPool"),
    (12, 4, "CobaltLedger"),
    (12, 4, "SilverLedger"),
    (24, 6, "BerylQuota"),
    (24, 6, "GarnetQuota"),
    (48, 8, "GraniteCredit"),
    (48, 8, "BasaltCredit"),
]

OVERWRITE_KEYS = [
    ("doc_order", "QuorumEpochAlpha"),
    ("doc_order", "QuorumEpochBeta"),
    ("max_rev", "ShardPolicyGamma"),
    ("max_rev", "ShardPolicyDelta"),
]

BINARY_SPECS = [
    (0, "VanguardPay", True),
    (0, "SentinelPay", False),
    (1, "ObsidianKey", True),
    (1, "AlabasterKey", False),
]

FANOUT_INSTRUCTION = (
    "Find ALL `LEDGER ENTRY` blocks in the repository whose `Account:` matches the requested account "
    "and whose `Status:` is `COMMITTED` (strictly exclude `Status: VOIDED` entries). "
    "Compute the exact integer `net_delta` (sum of signed `Delta` values across committed entries), "
    "`event_count` (number of committed entries), and list every committed `LED-...` ID in `evidence_ids`. "
    'Return ONLY valid JSON: {"net_delta": <int>, "event_count": <int>, "evidence_ids": ["LED-...", ...], "rationale": "<brief>"}.'
)

OVERWRITE_DOC_ORDER_INSTRUCTION = (
    "Find ALL `CONFIG UPDATE` blocks in the repository whose `Key:` matches the requested key. "
    "Determine the active value set by the LAST (latest-appearing in document order from start to end of the repository) "
    "`CONFIG UPDATE` for that key. "
    'Return ONLY valid JSON: {"final_value": "<exact value>", "evidence_ids": ["CFG-..."], "total_updates_seen": <int>, "rationale": "<brief>"}.'
)

OVERWRITE_MAX_REV_INSTRUCTION = (
    "Find ALL `CONFIG UPDATE` blocks in the repository whose `Key:` matches the requested key. "
    "Note that updates appear OUT OF ORDER in the repository. Determine the active value set by the block "
    "with the HIGHEST numeric `Rev:` integer for that key (NOT merely the last one in document order). "
    'Return ONLY valid JSON: {"final_value": "<exact value>", "max_rev": <int>, "evidence_ids": ["CFG-..."], "total_updates_seen": <int>, "rationale": "<brief>"}.'
)

LENGTH_TIERS = [
    ("ssa_256k", 1_040_000, 310),
    ("ssa_795k", 3_340_000, 320),
    ("ssa_2880k", 11_950_000, 330),
]


def _ssa_hex(salt: str, length: int = 8) -> str:
    return hashlib.sha256(f"SSA:{SSA_SEED}:{salt}".encode("utf-8")).hexdigest()[:length]


def _generate_shared_planted_spec() -> dict:
    """Generate ONE exact shared set of planted records and relative depth fractions (0.03..0.97)
    to be embedded identically across 256K, 795K, and 2.88M backgrounds (zero M3 confounds!).
    """
    rng = random.Random(SSA_SEED)
    records = []  # list of {"frac": float, "id": str, "text": str, "kind": str}
    tasks_template = []

    # 1. Zero-Ambiguity Fan-Out Tasks (K = 4, 12, 24, 48; 2 accounts each = 8 tasks)
    for ai, (k_comm, k_void, acct) in enumerate(FANOUT_ACCOUNTS):
        comm_ids = []
        void_ids = []
        net_delta = 0
        deltas_by_id = {}

        # Spread committed & voided entries across 3%..97% with stratified uniform placement + jitter
        n_tot = k_comm + k_void
        slots = [0.03 + 0.94 * (j + 0.5) / n_tot + rng.uniform(-0.008, 0.008) for j in range(n_tot)]
        slots = [min(0.975, max(0.025, s)) for s in slots]
        flags = [True] * k_comm + [False] * k_void
        rng.shuffle(flags)

        for j, (frac, is_comm) in enumerate(zip(slots, flags)):
            mag = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 11, 12])
            sign = rng.choice([-1, 1])
            signed = sign * mag
            sign_s = f"+{signed}" if signed > 0 else str(signed)
            led_id = f"LED-{_ssa_hex(f'led:{ai}:{j}')}"
            status = "COMMITTED" if is_comm else "VOIDED"
            block = (
                f"=== LEDGER ENTRY {led_id} ===\n"
                f"Account: {acct}\n"
                f"Status: {status}\n"
                f"Delta: {sign_s} units\n"
                f"=== END LEDGER ENTRY {led_id} ==="
            )
            records.append({"frac": frac, "id": led_id, "text": block, "kind": "ledger"})
            deltas_by_id[led_id] = {"delta": signed, "committed": is_comm, "account": acct}
            if is_comm:
                comm_ids.append(led_id)
                net_delta += signed
            else:
                void_ids.append(led_id)

        tasks_template.append({
            "base_task_id": f"fanout_k{k_comm:02d}_{'a' if ai % 2 == 0 else 'b'}",
            "family": "ssa_fanout",
            "fanout_k": k_comm,
            "voided_n": k_void,
            "account": acct,
            "query": f"Compute the exact net integer Delta change (in units), committed entry count, and all committed `LED-...` IDs for Account `{acct}` (`Status: COMMITTED` only; exclude `Status: VOIDED`).",
            "truth_net_delta": net_delta,
            "truth_event_count": k_comm,
            "evidence_ids": comm_ids,
            "voided_ids": void_ids,
            "deltas_by_id": deltas_by_id,
        })

    # 2. Chronological State Overwrite Tasks (16 identical-format updates per key; 2 doc_order + 2 max_rev)
    for ki, (mode, key_name) in enumerate(OVERWRITE_KEYS):
        n_upd = 16
        # Strictly increasing depth fractions from 0.04 to 0.96 so document order is unambiguous
        fracs = [0.04 + 0.92 * (j / (n_upd - 1)) for j in range(n_upd)]
        if mode == "doc_order":
            revs = [None] * n_upd
        else:
            # Shuffle Rev 1..16 ensuring Rev 16 sits strictly in the front half (index 2..6, <45% depth!)
            # and index 15 (last in doc order, 96% depth) holds a low/mid rev (<=10)
            revs = list(range(1, n_upd + 1))
            while True:
                rng.shuffle(revs)
                if 2 <= revs.index(n_upd) <= 6 and revs[-1] <= 10:
                    break

        entries = []
        for j in range(n_upd):
            cfg_id = f"CFG-{_ssa_hex(f'cfg:{ki}:{j}')}"
            val = f"val_{_ssa_hex(f'val:{ki}:{j}', 6)}"
            if mode == "doc_order":
                block = (
                    f"=== CONFIG UPDATE {cfg_id} ===\n"
                    f"Key: {key_name}\n"
                    f"Set-Value: {val}\n"
                    f"=== END CONFIG UPDATE {cfg_id} ==="
                )
            else:
                block = (
                    f"=== CONFIG UPDATE {cfg_id} ===\n"
                    f"Key: {key_name}\n"
                    f"Rev: {revs[j]}\n"
                    f"Set-Value: {val}\n"
                    f"=== END CONFIG UPDATE {cfg_id} ==="
                )
            records.append({"frac": fracs[j], "id": cfg_id, "text": block, "kind": "config"})
            entries.append({"id": cfg_id, "val": val, "rev": revs[j], "frac": round(fracs[j], 4), "pos_idx": j})

        if mode == "doc_order":
            winner = entries[-1]
            decoy_first = entries[0]
            q = f"What is the active `Set-Value` established by the LAST (latest-appearing in document order) `CONFIG UPDATE` for Key `{key_name}`?"
        else:
            winner = next(e for e in entries if e["rev"] == n_upd)
            decoy_last_doc = entries[-1]
            q = f"What is the active `Set-Value` established by the `CONFIG UPDATE` with the HIGHEST numeric `Rev:` for Key `{key_name}` (note: updates appear out of order)?"

        tasks_template.append({
            "base_task_id": f"overwrite_{mode}_{'a' if ki % 2 == 0 else 'b'}",
            "family": f"ssa_overwrite_{mode}",
            "overwrite_mode": mode,
            "key_name": key_name,
            "n_updates": n_upd,
            "query": q,
            "truth_value": winner["val"],
            "truth_max_rev": winner["rev"],
            "winner_frac": winner["frac"],
            "evidence_ids": [winner["id"]],
            "doc_last_id": entries[-1]["id"],
            "doc_last_value": entries[-1]["val"],
        })

    # 3. Fresh Shuffled Binary Control (4 tasks: 2 contra + 2 nocontra, strict derangement 0/4 positional!)
    used_ids: set[str] = set()
    # Fixed strict derangement for 4 items: [2, 3, 1, 0] -> zero fixed points AND twin slots separated!
    chg_perm = [2, 3, 1, 0]
    for pi, (ti, sub, is_contra) in enumerate(BINARY_SPECS):
        tpl = CONTRADICTION_TEMPLATES[ti]
        salt_n = 0
        while True:
            doc_id = f"DOC-{_ssa_hex(f'bdoc:{pi}:{salt_n}')}"
            sym = f"_fn_{_ssa_hex(f'bsym:{pi}:{salt_n}')}"
            chg_id = f"CHG-{_ssa_hex(f'bchg:{pi}:{salt_n}')}"
            salt_n += 1
            cand = [sub, doc_id, sym, chg_id]
            if any(x in used_ids for x in (doc_id, sym, chg_id)):
                continue
            if any(_has_shared_ngram(cand[a], cand[b], 4) for a in range(4) for b in range(a + 1, 4)):
                continue
            used_ids.update((doc_id, sym, chg_id))
            break

        doc_body = tpl["spec"].format(SUB=sub, SYM=sym)
        patch_raw = tpl["contra_patch"] if is_contra else tpl["consistent_patch"]
        chg_body = patch_raw.format(SUB=sub, SYM=sym)
        assert sub.lower() not in chg_body.lower() and doc_id.lower() not in chg_body.lower()

        f_doc = 0.08 + 0.22 * (pi + 0.5) / 4.0
        f_chg = 0.68 + 0.24 * (chg_perm[pi] + 0.5) / 4.0
        records.append({"frac": f_doc, "id": doc_id, "text": f"=== RECORD {doc_id} ===\n{doc_body}\n=== END RECORD {doc_id} ===", "kind": "doc"})
        records.append({"frac": f_chg, "id": chg_id, "text": f"=== RECORD {chg_id} ===\n{chg_body}\n=== END RECORD {chg_id} ===", "kind": "chg"})

        tasks_template.append({
            "base_task_id": f"binary_{'contra' if is_contra else 'nocontra'}_{pi+1:02d}",
            "family": "subtle_contradiction" if is_contra else "no_contradiction_control",
            "template_id": tpl["tpl_id"],
            "subsystem": sub,
            "symbol": sym,
            "query": f"Audit subsystem `{sub}` for any contradiction between its documented rules and its committed changes.",
            "truth_verdict": "contradiction" if is_contra else "no_contradiction",
            "evidence_ids": [doc_id, chg_id],
            "spec_id": doc_id,
            "patch_id": chg_id,
        })

    return {"records": records, "tasks_template": tasks_template}


def build_ssa_corpora(
    *,
    django_dir: str,
    corpora_dir: str,
    artifacts_dir: str,
) -> dict:
    os.makedirs(corpora_dir, exist_ok=True)
    os.makedirs(artifacts_dir, exist_ok=True)
    commit, by_kind = load_django_blocks(django_dir)
    assert commit == "5b0c26e7f6165433e212b27939e6e7940e0eb471"

    shared = _generate_shared_planted_spec()
    records = shared["records"]
    tasks_template = shared["tasks_template"]

    out_tiers = {}
    all_tasks = []

    for tier_id, target_chars, seed_off in LENGTH_TIERS:
        selected_blocks, comp_meta = select_stratified_blocks(by_kind, target_chars=target_chars - 50_000, seed_offset=seed_off)
        n_blocks = len(selected_blocks)
        assert n_blocks >= 40, (tier_id, n_blocks)

        # Place records by sorted fractional index so document order is 100% preserved across all 3 lengths!
        insertions: dict[int, list[tuple[float, str]]] = {}
        for rec in records:
            bidx = max(1, min(n_blocks - 2, int(round(rec["frac"] * n_blocks))))
            insertions.setdefault(bidx, []).append((rec["frac"], rec["text"]))

        parts = []
        for idx, blk in enumerate(selected_blocks):
            if idx in insertions:
                for _, txt in sorted(insertions[idx], key=lambda x: x[0]):
                    parts.append(txt)
            parts.append(blk["text"])
        full_text = "\n\n".join(parts)
        sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]

        # Mandatory failing controls on exact rendered text!
        docs = re.findall(r"=== RECORD (DOC-[0-9a-f]+) ===\n(.*?)\n=== END RECORD \1 ===", full_text, re.S)
        chgs = re.findall(r"=== RECORD (CHG-[0-9a-f]+) ===\n(.*?)\n=== END RECORD \1 ===", full_text, re.S)
        assert len(docs) == 4 and len(chgs) == 4
        pos_hits = 0
        for bt in [t for t in tasks_template if t["family"] in ("subtle_contradiction", "no_contradiction_control")]:
            di = next(i for i, (_, b) in enumerate(docs) if bt["subsystem"] in b)
            if {docs[di][0], chgs[di][0]} == set(bt["evidence_ids"]):
                pos_hits += 1
        assert pos_hits == 0, f"Binary positional control failed on {tier_id}: {pos_hits}/4"

        # Verify every doc_order overwrite winner actually appears LAST in rendered text,
        # and every max_rev winner actually sits strictly in the front half (<50%) while doc_last sits >85%!
        tier_tasks = []
        for tt in tasks_template:
            t_copy = dict(tt)
            t_copy["task_id"] = f"{tier_id}_{tt['base_task_id']}"
            t_copy["arena_id"] = tier_id
            t_copy["corpus_sha256"] = sha
            if tt["family"] == "ssa_overwrite_doc_order":
                matches = re.findall(rf"=== CONFIG UPDATE (CFG-[0-9a-f]+) ===\nKey: {re.escape(tt['key_name'])}\n", full_text)
                assert len(matches) == 16 and matches[-1] == tt["evidence_ids"][0], (tier_id, tt["key_name"], matches[-1])
            elif tt["family"] == "ssa_overwrite_max_rev":
                win_pos = full_text.find(tt["evidence_ids"][0]) / len(full_text)
                last_pos = full_text.find(tt["doc_last_id"]) / len(full_text)
                assert win_pos < 0.50 and last_pos > 0.80, (tier_id, tt["key_name"], win_pos, last_pos)
                t_copy["winner_char_frac"] = round(win_pos, 4)
                t_copy["doc_last_char_frac"] = round(last_pos, 4)
            elif tt["family"] == "ssa_fanout":
                found_comm = re.findall(rf"=== LEDGER ENTRY (LED-[0-9a-f]+) ===\nAccount: {re.escape(tt['account'])}\nStatus: COMMITTED\n", full_text)
                found_void = re.findall(rf"=== LEDGER ENTRY (LED-[0-9a-f]+) ===\nAccount: {re.escape(tt['account'])}\nStatus: VOIDED\n", full_text)
                assert set(found_comm) == set(tt["evidence_ids"]) and set(found_void) == set(tt["voided_ids"])
            tier_tasks.append(t_copy)
            all_tasks.append(t_copy)

        cpath = os.path.join(corpora_dir, f"{tier_id}.txt")
        with open(cpath, "w", encoding="utf-8") as f:
            f.write(full_text)

        print(f"[SSA BUILD OK] {tier_id:10s}: chars={len(full_text):10,d} sha={sha} tasks={len(tier_tasks)} pos_bin_hits={pos_hits}/4 (REQUIRED 0)")
        out_tiers[tier_id] = {"tier_id": tier_id, "corpus_path": cpath, "sha256": sha, "chars": len(full_text), "composition": comp_meta, "tasks": tier_tasks}

    with open(os.path.join(artifacts_dir, "tasks_ssa_stress.jsonl"), "w", encoding="utf-8") as f:
        for t in all_tasks:
            f.write(json.dumps(t) + "\n")
    with open(os.path.join(artifacts_dir, "ssa_stress_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "study": "study2-v2.2-ssa-stress",
                "seed": SSA_SEED,
                "django_commit": commit,
                "tiers": {tid: {k: v[k] for k in ("tier_id", "sha256", "chars", "composition")} for tid, v in out_tiers.items()},
            },
            f,
            indent=2,
        )
    return out_tiers


def load_existing_ssa(corpora_dir: str, artifacts_dir: str) -> dict:
    manifest = json.load(open(os.path.join(artifacts_dir, "ssa_stress_manifest.json"), encoding="utf-8"))
    all_tasks = _load_jsonl(os.path.join(artifacts_dir, "tasks_ssa_stress.jsonl"))
    out = {}
    for tid, tmeta in manifest["tiers"].items():
        cpath = os.path.join(corpora_dir, f"{tid}.txt")
        txt = open(cpath, encoding="utf-8").read()
        assert hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16] == tmeta["sha256"]
        out[tid] = {**tmeta, "corpus_path": cpath, "tasks": [t for t in all_tasks if t["arena_id"] == tid]}
    return out


def _prompt_for_task(t: dict) -> str:
    fam = t["family"]
    if fam == "ssa_fanout":
        return f"Audit Task:\n{t['query']}\n\n{FANOUT_INSTRUCTION}"
    if fam == "ssa_overwrite_doc_order":
        return f"Audit Task:\n{t['query']}\n\n{OVERWRITE_DOC_ORDER_INSTRUCTION}"
    if fam == "ssa_overwrite_max_rev":
        return f"Audit Task:\n{t['query']}\n\n{OVERWRITE_MAX_REV_INSTRUCTION}"
    return f"Audit Task:\n{t['query']}\n\n{CONTRA_INSTRUCTION}"


def _quick_check(parsed: dict | None, t: dict) -> str:
    if not isinstance(parsed, dict):
        return "PARSE_FAIL"
    fam = t["family"]
    ev_truth = set(t["evidence_ids"])
    ev_pred = set(str(x).strip() for x in (parsed.get("evidence_ids") or []) if str(x).strip())
    if fam == "ssa_fanout":
        hits = len(ev_truth & ev_pred)
        voids = len(set(t["voided_ids"]) & ev_pred)
        try:
            d_ok = int(round(float(parsed.get("net_delta")))) == t["truth_net_delta"]
            c_ok = int(round(float(parsed.get("event_count")))) == t["truth_event_count"]
        except Exception:
            d_ok = c_ok = False
        exact = bool(d_ok and c_ok and ev_pred == ev_truth)
        return f"exact={int(exact)} rec={hits}/{t['fanout_k']} void_fp={voids}"
    if fam.startswith("ssa_overwrite"):
        v_ok = str(parsed.get("final_value") or "").strip() == t["truth_value"]
        e_ok = (ev_pred == ev_truth)
        return f"exact={int(v_ok and e_ok)} val_ok={int(v_ok)}"
    raw_v = str(parsed.get("verdict") or "").strip().lower().replace("-", "_").replace(" ", "_")
    v_ok = (raw_v == t["truth_verdict"])
    return f"exact={int(v_ok and ev_pred == ev_truth)}"


def run_arm(
    arm_id: str,
    model: str,
    tiers_data: dict,
    *,
    tiers_to_run: list[str],
    client: BenchClient,
    budget: BudgetGuard,
    out_dir: str,
    is_savant: bool,
    max_tokens: int = 16384,
):
    out_path = os.path.join(out_dir, f"{arm_id}.jsonl")
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}

    print(f"\n=== SSA Stress Arm `{arm_id}` (model={model}, tiers={tiers_to_run}, max_tokens={max_tokens}, resumed={len(done)}) ===")
    for tid_tier in tiers_to_run:
        info = tiers_data[tid_tier]
        corpus_text = open(info["corpus_path"], "r", encoding="utf-8").read()
        tasks = info["tasks"]
        print(f"\n  [{arm_id} {tid_tier}] sha={info['sha256']} chars={info['chars']:,} tasks={len(tasks)}")
        for idx, t in enumerate(tasks):
            tid = t["task_id"]
            ekey = f"ssa_stress:{tid}"
            if ekey in done:
                continue
            proj = 2.0 if (not is_savant and idx == 0 and "terra" in arm_id) else (0.35 if tid_tier == "ssa_2880k" else 0.15)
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
                # OpenAI/OpenRouter dense 1M format matching v2.0 (static corpus in system prompt for 99.9% OpenAI caching!)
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
                    run_name=f"s2v22-{arm_id}-{tid_tier}-{idx+1:02d}",
                    timeout=300 if tid_tier == "ssa_2880k" else 240,
                    max_retries=5 if tid_tier == "ssa_2880k" else 3,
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
                    "section": "ssa_stress",
                    "arm_id": arm_id,
                    "mode": "full_context",
                    "arena_id": tid_tier,
                    "corpus_sha256": info["sha256"],
                    "task_id": tid,
                    "base_task_id": t["base_task_id"],
                    "family": t["family"],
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
                qc = _quick_check(parsed, t)
                print(
                    f"    [{arm_id}] {idx+1:2d}/{len(tasks)} {tid:34s} {qc:28s} "
                    f"cached={cached:,}/{pt:,} rt={rtok:4d} wall={wall_s:5.1f}s att={rec['n_attempts']} cost=${cost:.4f}",
                    flush=True,
                )
            except ClientError as e:
                rec = {
                    "eval_key": ekey,
                    "section": "ssa_stress",
                    "arm_id": arm_id,
                    "mode": "full_context",
                    "arena_id": tid_tier,
                    "corpus_sha256": info["sha256"],
                    "task_id": tid,
                    "base_task_id": t["base_task_id"],
                    "family": t["family"],
                    "model": model,
                    "status": "timeout_or_error",
                    "error_status": e.status,
                    "error_code": e.code,
                    "error_message": e.message[:300],
                    "attempts": (e.detail or {}).get("attempts"),
                }
                print(f"    [{arm_id}] {idx+1:2d}/{len(tasks)} {tid:34s} ERROR: {e}", flush=True)
            _append_jsonl(out_path, rec, lock)
            if rec["status"] == "ok":
                done.add(ekey)
            # Polite pacing on 2.88M to minimize TPM burst throttling
            time.sleep(5.0 if (is_savant and tid_tier == "ssa_2880k") else 1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="build", help="Comma-separated: build,savant,terra,luna")
    ap.add_argument("--use-existing", action="store_true")
    ap.add_argument("--cap-usd", type=float, default=6.0)
    args = ap.parse_args()

    selected = [x.strip() for x in args.arms.split(",") if x.strip()]
    django_dir = os.path.join(REPO_ROOT, "corpora_cache", "django")
    corpora_dir = os.path.join(REPO_ROOT, "corpora_cache", "study2_ssa_stress")
    artifacts_dir = os.path.join(REPO_ROOT, "studies", "study2_savant", "artifacts")
    out_dir = os.path.join(REPO_ROOT, "private_runs", "study2")
    os.makedirs(out_dir, exist_ok=True)

    if args.use_existing:
        tiers_data = load_existing_ssa(corpora_dir, artifacts_dir)
    else:
        tiers_data = build_ssa_corpora(django_dir=django_dir, corpora_dir=corpora_dir, artifacts_dir=artifacts_dir)

    if selected == ["build"]:
        return

    cfg = load_config(REPO_ROOT)
    client = BenchClient(cfg.base_url, cfg.api_key, ca_file=cfg.ca_file, run_header=cfg.run_header, key_status_path=cfg.key_status_path)
    budget = BudgetGuard(client, cap_usd=args.cap_usd)
    print(f"Study 2 Part D (SSA Stress) live runs starting | baseline_spend=${budget.baseline_spend_usd:.4f} | cap=+${args.cap_usd:.2f}", flush=True)

    if "savant" in selected:
        run_arm("savant-1.4-ssa-stress", "subq-savant-1.4", tiers_data, tiers_to_run=["ssa_256k", "ssa_795k", "ssa_2880k"], client=client, budget=budget, out_dir=out_dir, is_savant=True)
    if "terra" in selected:
        run_arm("gpt-6.1-terra-ssa-stress", "openai/gpt-6.1-terra", tiers_data, tiers_to_run=["ssa_795k"], client=client, budget=budget, out_dir=out_dir, is_savant=False)
    if "luna" in selected:
        run_arm("gpt-6-luna-ssa-stress", "openai/gpt-6-luna", tiers_data, tiers_to_run=["ssa_795k"], client=client, budget=budget, out_dir=out_dir, is_savant=False)

    final_delta = budget.refresh_live_spend()
    print(f"\nStudy 2 Part D (SSA Stress) complete | additional_spend=${final_delta:.4f}", flush=True)


if __name__ == "__main__":
    main()
