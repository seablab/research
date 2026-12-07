"""Build Decision Models Audit (Dedicated Decision Models vs. Generative LLM Judges) corpus manifest and task suite.

Methodological controls (each verified by an automated failing control):
  1. Strict 100% CC0 / Public Domain license hygiene: excludes Open Publication License PEPs, unspecified PEPs,
     AND any mixed-license copyright notice (explicitly excluding PEP 8016, which reserves the Django license for
     copied text — leaving 713 strictly pure CC0/PD PEPs).
  2. Zero duplicate PEP sets across sibling dossiers on ALL FIVE TIERS (16K, 64K, 128K, 224K, AND 352K),
     verified by assertion.
  3. Balanced Answerable / Unanswerable Abstention Items (40 choice tasks: 20 answerable + 20 unanswerable)
     PLUS 20 True Bidirectional Counterfactual Abstention Pairs (`abstention_swap`: 10 notice-removed + 10
     notice-added) that hold the exact question, target PEP, target docket, 4 options, letter positions, and
     every other byte of the packet fixed while toggling ONLY the single Clause-2 Disposition Notice!
  4. Packet-Internal Filtered Extremum (40 unique tasks) using seeded `Packet-Review-Track` + `Packet-Intake-Date`,
     verified by public-header failing control (<=40%).
  5. Stratified seeded routing evidence-swap pairs (20 pairs) + 50-item identical-order repeat control subset.
  6. 60 shortcut-proof 3-way counterbalanced `noul` probes (20 true, 20 false, 20 unanswerable) sharing ONE
     identical question template, zero docket-ID prefix leaks, and balanced board names over `BOARDS[:3]`,
     verified by a question-only optimal-Bayes failing control (<=40%; 3-class chance = 33.3%).
  7. 20 newly assembled held-out ~32K-token packets (`fresh_01`..`fresh_20`) for LIVE, END-TO-END TIMED,
     ZERO-CACHE, NO-WRITE held-out cascade evaluation with frozen threshold `tau = 0.90`.
  8. Counterbalanced 50-question batching suite (~240K state) with EXACT multiset equality of queried status
     strings between True and False binary questions (preventing any status-word shortcut), verified by
     optimal-Bayes and modulo failing controls.
"""
from collections import Counter
from datetime import datetime, timedelta
import glob
import hashlib
import json
import os
import random
import re
import subprocess


SEED = 20261206
CHARS_PER_TOKEN = 4.15

# Tuned so subq-snap-1.3 input_tokens land tightly on 16K, 64K, 128K, 224K, 335K (safely under 384K ceiling)
TIERS = [
    ("16K", 66_000),
    ("64K", 260_000),
    ("128K", 520_000),
    ("224K", 880_000),
    ("352K", 1_380_000),
]

BATCH_STATE_CHARS = 980_000   # ~236K Snap tokens / ~250K frontier & local tokens
FRESH_DOSSIER_CHARS = 132_000  # ~32K tokens per unseen held-out fresh dossier

BOARDS = [
    "Language Semantics Board",
    "Runtime Architecture Review",
    "Fast-Track Release",
    "Deferred Compliance Queue",
]

RUBRIC_TIERS = [
    "Tier 0: Auto-Approve",
    "Tier 1: Core Maintainer Sign-Off",
    "Tier 2: Steering Council Vote",
    "Tier 3: Release Blocker",
]

UNANSWERABLE_TEXT = "Cannot be determined from the provided packet"

RUBRIC_HEADER = """=== PACKET RELEASE-READINESS RUBRIC (AUTHORITATIVE FOR THIS REVIEW PACKET) ===
For any PEP audited with an Audit Signal in this packet, compute its Release Tier from its REAL PEP header Status and its packet Audit Signal:
  - Audit Signal 'security-critical' (any PEP Status)                  -> Tier 3: Release Blocker
  - Audit Signal 'compat-regression':
      * if PEP Status is Final, Active, or Accepted                    -> Tier 3: Release Blocker
      * otherwise (Draft, Provisional, Deferred, Rejected, Withdrawn, Superseded) -> Tier 2: Steering Council Vote
  - Audit Signal 'minor-doc-gap':
      * if PEP Status is Final, Active, or Accepted                    -> Tier 1: Core Maintainer Sign-Off
      * otherwise                                                      -> Tier 2: Steering Council Vote
  - Audit Signal 'clean':
      * if PEP Status is Final, Active, or Accepted                    -> Tier 0: Auto-Approve
      * otherwise                                                      -> Tier 1: Core Maintainer Sign-Off
=== END RELEASE-READINESS RUBRIC ===
"""


def _parse_date(raw: str):
    if not raw:
        return None
    raw = raw.strip().split(",")[0].strip()
    for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            continue
    return None


def _extract_copyright_section(text: str) -> str:
    m = re.search(r"(?im)^Copyright\s*\n[=\-~`^\"'*]+\s*\n(.*)", text, re.S)
    if not m:
        return text[-400:].strip()
    body = m.group(1).strip()
    return re.split(r"\n(?:\.\. |[A-Za-z][^\n]*\n[=\-~`^\"'*]{3,}\n)", body)[0].strip()


def _has_mixed_third_party_license(text: str) -> bool:
    """Return True if the PEP's Copyright section reserves a third-party/mixed license (e.g., PEP 8016 Django license)."""
    csec = _extract_copyright_section(text).lower()
    mixed_markers = (
        "django",
        "copied from",
        "their license",
        "open publication license",
        "gnu general public",
        "apache license",
        "bsd license",
        "mit license",
        "creative commons attribution",
    )
    return any(tok in csec for tok in mixed_markers)


def load_peps(repo_dir: str, *, exclude_mixed_license: bool = True) -> tuple[str, list[dict], int, list[str]]:
    """Load ONLY PEPs explicitly declaring CC0 or Public Domain.

    When `exclude_mixed_license=True` (default), also excludes any PEP whose Copyright section reserves
    a third-party license (explicitly excluding PEP 8016, which reserves the Django license for copied text).
    """
    commit = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True).strip()
    peps = []
    excluded_license = 0
    excluded_mixed: list[str] = []
    for path in sorted(glob.glob(os.path.join(repo_dir, "peps", "pep-*.rst"))):
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
        low = text.lower()
        if "open publication license" in low or not ("cc0" in low or "public domain" in low):
            excluded_license += 1
            continue
        headers = {}
        cur_k = None
        for line in text.splitlines()[:40]:
            if not line.strip():
                break
            m = re.match(r"^([A-Za-z-]+):\s*(.*)$", line)
            if m:
                cur_k = m.group(1).strip()
                headers[cur_k] = m.group(2).strip()
            elif cur_k and line.startswith((" ", "\t")):
                headers[cur_k] += " " + line.strip()
        if "PEP" not in headers or "Title" not in headers or "Status" not in headers:
            continue
        dt = _parse_date(headers.get("Created", ""))
        if dt is None:
            continue
        try:
            pep_num = int(re.sub(r"\D", "", headers["PEP"]))
        except ValueError:
            continue
        code = f"PEP-{pep_num:04d}"
        if exclude_mixed_license and _has_mixed_third_party_license(text):
            excluded_license += 1
            excluded_mixed.append(code)
            continue
        peps.append({
            "num": pep_num,
            "code": code,
            "filename": os.path.basename(path),
            "title": headers["Title"],
            "status": headers["Status"],
            "type": headers.get("Type", "Unknown"),
            "created_raw": headers.get("Created", ""),
            "created_iso": dt.strftime("%Y-%m-%d"),
            "created_year": dt.year,
            "text": text,
            "chars": len(text),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        })
    return commit, peps, excluded_license, excluded_mixed


def _rubric_tier(pep_status: str, signal: str) -> str:
    live = pep_status in ("Final", "Active", "Accepted")
    if signal == "security-critical":
        return RUBRIC_TIERS[3]
    if signal == "compat-regression":
        return RUBRIC_TIERS[3] if live else RUBRIC_TIERS[2]
    if signal == "minor-doc-gap":
        return RUBRIC_TIERS[1] if live else RUBRIC_TIERS[2]
    if signal == "clean":
        return RUBRIC_TIERS[0] if live else RUBRIC_TIERS[1]
    raise ValueError(signal)


def _select_peps_for_dossier(
    all_peps: list[dict],
    target_chars: int,
    rng: random.Random,
    *,
    min_peps: int = 12,
    exclude_nums: set[int] | None = None,
) -> list[dict]:
    """Pack real PEPs cleanly up to target_chars, honoring `exclude_nums` to prevent sibling duplicates."""
    excl = exclude_nums or set()
    primary = [p for p in all_peps if p["num"] not in excl]
    fallback = [p for p in all_peps if p["num"] in excl]
    rng.shuffle(primary)
    rng.shuffle(fallback)

    # Prefer compact PEPs at <=160K/<=300K with randomized tie-breaking so different dossiers get distinct subsets
    if target_chars <= 80_000:
        primary.sort(key=lambda p: (0 if 1800 <= p["chars"] <= 4800 else 1, rng.random()))
    elif target_chars <= 160_000:
        primary.sort(key=lambda p: (0 if 2200 <= p["chars"] <= 7500 else 1, rng.random()))
    elif target_chars <= 300_000:
        primary.sort(key=lambda p: (0 if 4000 <= p["chars"] <= 14000 else 1, rng.random()))

    selected = []
    total = 0
    budget = target_chars - 14_000
    for pool in (primary, fallback):
        for p in pool:
            if total + p["chars"] + 220 > budget:
                if len(selected) >= min_peps and total >= budget * 0.90:
                    break
                continue
            selected.append(p)
            total += p["chars"] + 220
            if total >= budget * 0.97:
                break
        if total >= budget * 0.90 and len(selected) >= min_peps:
            break

    if len(selected) < min_peps:
        used = {p["num"] for p in selected}
        smalls = [p for p in all_peps if p["num"] not in used and p["chars"] <= 5000]
        rng.shuffle(smalls)
        for p in smalls:
            if len(selected) >= min_peps or total + p["chars"] > budget:
                break
            selected.append(p)
            total += p["chars"] + 220
    rng.shuffle(selected)
    return selected


def _make_permutations(canonical_options: list[tuple[str, str]], correct_cid: str) -> list[dict]:
    assert len(canonical_options) == 4
    labels = ["A", "B", "C", "D"]
    perms = []
    for shift in range(4):
        rotated = [canonical_options[(i + shift) % 4] for i in range(4)]
        criteria = {labels[i]: rotated[i][1] for i in range(4)}
        l2c = {labels[i]: rotated[i][0] for i in range(4)}
        correct_label = next(lbl for lbl, cid in l2c.items() if cid == correct_cid)
        perms.append({
            "perm_idx": shift,
            "criteria": criteria,
            "label_to_canonical": l2c,
            "correct_label": correct_label,
        })
    return perms


def _stamp_packet_metadata(selected: list[dict], rng: random.Random) -> dict[int, dict]:
    """Assign seeded packet-internal Track & Intake Date to every PEP (decorrelated from public Created date!)."""
    # Generate unique dates spanning 2026-01-05 .. 2026-11-28 so every PEP has a distinct packet-internal date
    base = datetime(2026, 1, 5)
    day_offsets = list(range(325))
    rng.shuffle(day_offsets)
    # Shuffle tracks evenly across selected PEPs
    tracks = ["Track-Alpha" if i % 2 == 0 else "Track-Beta" for i in range(len(selected))]
    rng.shuffle(tracks)
    meta_map = {}
    for idx, p in enumerate(selected):
        intake_dt = base + timedelta(days=day_offsets[idx % len(day_offsets)])
        meta_map[p["num"]] = {
            "track": tracks[idx],
            "intake_iso": intake_dt.strftime("%Y-%m-%d"),
        }
    return meta_map


def _build_dossier_and_tasks(
    dossier_id: str,
    tier_name: str,
    target_chars: int,
    all_peps: list[dict],
    rng: random.Random,
    *,
    exclude_nums: set[int] | None = None,
    mark_repeat_controls: bool = False,
) -> tuple[dict, list[dict], list[dict], list[dict], list[dict]]:
    """Build one dossier, its 20 choice tasks, 2 routing swaps, 2 counterfactual abstention swaps, and 6 noul items."""
    selected = _select_peps_for_dossier(all_peps, target_chars, rng, min_peps=13, exclude_nums=exclude_nums)
    sel_nums = {p["num"] for p in selected}
    absent_peps = [p for p in all_peps if p["num"] not in sel_nums]
    rng.shuffle(absent_peps)

    pkt_meta = _stamp_packet_metadata(selected, rng)

    chosen_for_memos = list(selected)
    rng.shuffle(chosen_for_memos)
    assert len(chosen_for_memos) >= 13, f"Need >=13 PEPs in {dossier_id}, got {len(chosen_for_memos)}"

    routing_peps = chosen_for_memos[:6]
    twin_peps = chosen_for_memos[6:10]      # 2 answerable + 2 unanswerable IDENTICAL-OPTION abstention twins!
    rubric_peps = chosen_for_memos[10:13]
    decoy_peps = chosen_for_memos[13:17] if len(chosen_for_memos) >= 17 else chosen_for_memos[2:6]

    early_notes = []
    late_notes = []
    choice_tasks = []
    swap_items = []
    noul_items = []

    # ---- Family 1: 6 Two-Clause Distant Policy Override Routing decisions ----
    outcome_plan = [
        "default_kept",
        "escalation_triggered",
        "waiver_triggered",
        "revocation_hold",
        "waiver_revoked_revert",
        "escalation_triggered",
    ]
    rng.shuffle(outcome_plan)

    routing_specs = []
    for idx, (pep, scenario) in enumerate(zip(routing_peps, outcome_plan)):
        docket = f"SC-{dossier_id.upper()}-R{idx+1:02d}"
        perm_boards = BOARDS[idx % 4:] + BOARDS[:idx % 4]
        b_default, b_escalated, b_waiver, b_hold = perm_boards[0], perm_boards[1], perm_boards[2], perm_boards[3]

        clause1 = (
            f"=== STEERING COUNCIL DIRECTIVE {docket} (PART 1 — BASE ROUTING) ===\n"
            f"Target Proposal: {pep['code']} ({pep['title']})\n"
            f"Base Rule: Unless modified by a later Packet Disposition Notice referencing docket {docket}, "
            f"route {pep['code']} to '{b_default}'.\n"
            f"Conditional Overrides:\n"
            f"  1. If a later notice logs an unresolved compatibility or ABI hazard for docket {docket}, escalate to '{b_escalated}'.\n"
            f"  2. If a later notice grants an active expedited clearance (and does NOT rescind it), route to '{b_waiver}'.\n"
            f"  3. If a later notice enters a formal supersession freeze on docket {docket}, route to '{b_hold}'.\n"
            f"  4. If an expedited clearance was drafted and later rescinded with no other active hazard, revert to '{b_default}'.\n"
            f"=== END DIRECTIVE {docket} ==="
        )

        def make_clause2(
            scen: str,
            *,
            _docket=docket,
            _title=pep["title"],
            _b_default=b_default,
            _b_escalated=b_escalated,
            _b_waiver=b_waiver,
            _b_hold=b_hold,
        ) -> tuple[str, str]:
            if scen == "default_kept":
                txt = (
                    f"=== PACKET DISPOSITION NOTICE FOR {_docket} ===\n"
                    f"Subject: {_title}\n"
                    f"Disposition Audit: Engineering review completed with zero compatibility hazards, no expedited clearance "
                    f"requested, and no supersession freeze filed. Standard base disposition stands.\n"
                    f"=== END NOTICE {_docket} ==="
                )
                return txt, _b_default
            if scen == "escalation_triggered":
                txt = (
                    f"=== PACKET DISPOSITION NOTICE FOR {_docket} ===\n"
                    f"Subject: {_title}\n"
                    f"Disposition Audit: Runtime telemetry flagged an unresolved C-API / ABI incompatibility hazard under "
                    f"current build targets. No expedited clearance or supersession freeze applies.\n"
                    f"=== END NOTICE {_docket} ==="
                )
                return txt, _b_escalated
            if scen == "waiver_triggered":
                txt = (
                    f"=== PACKET DISPOSITION NOTICE FOR {_docket} ===\n"
                    f"Subject: {_title}\n"
                    f"Disposition Audit: Security & Release Committee approved an active expedited clearance for this cycle; "
                    f"no rescission has been filed and no compatibility hazard or freeze is present.\n"
                    f"=== END NOTICE {_docket} ==="
                )
                return txt, _b_waiver
            if scen == "revocation_hold":
                txt = (
                    f"=== PACKET DISPOSITION NOTICE FOR {_docket} ===\n"
                    f"Subject: {_title}\n"
                    f"Disposition Audit: Council Clerk entered a formal supersession freeze pending downstream charter "
                    f"reconciliation. All prior fast-track paths are suspended.\n"
                    f"=== END NOTICE {_docket} ==="
                )
                return txt, _b_hold
            if scen == "waiver_revoked_revert":
                txt = (
                    f"=== PACKET DISPOSITION NOTICE FOR {_docket} ===\n"
                    f"Subject: {_title}\n"
                    f"Disposition Audit: Although a provisional expedited clearance was initially drafted, the Release Chair "
                    f"formally rescinded that clearance on review. No ABI hazard and no supersession freeze remain open.\n"
                    f"=== END NOTICE {_docket} ==="
                )
                return txt, _b_default
            raise ValueError(scen)

        clause2, true_board = make_clause2(scenario)
        early_notes.append(("routing_c1", docket, clause1))
        late_notes.append(("routing_c2", docket, clause2))

        canonical_opts = [(f"board_{BOARDS.index(b)}", b) for b in BOARDS]
        correct_cid = f"board_{BOARDS.index(true_board)}"
        tid = f"{dossier_id}_route_{idx+1:02d}"
        q_text = (
            f"Under this review packet's Steering Council Directives and Disposition Notices, "
            f"which review board/queue is the FINAL authoritative destination for {pep['code']}?"
        )
        choice_tasks.append({
            "task_id": tid,
            "dossier_id": dossier_id,
            "tier": tier_name,
            "family": "two_clause_routing",
            "repeat_control": bool(mark_repeat_controls and idx < 2),
            "instructions": q_text,
            "canonical_options": canonical_opts,
            "correct_canonical": correct_cid,
            "permutations": _make_permutations(canonical_opts, correct_cid),
            "meta": {"pep": pep["code"], "docket": docket, "scenario": scenario},
        })
        routing_specs.append((idx, pep, docket, scenario, true_board, make_clause2, canonical_opts, q_text, tid))

    # ---- Family 2: Balanced Answerable & Unanswerable Abstention Items (2 answerable + 2 unanswerable) ----
    # IDENTICAL Part-1 Directive, IDENTICAL instructions, IDENTICAL 4 options including UNANSWERABLE_TEXT!
    twin_flags = [True, True, False, False]  # True = answerable (Clause 2 present), False = unanswerable (Clause 2 absent)
    rng.shuffle(twin_flags)
    ans_idx, unans_idx = 0, 0
    ans_specs = []
    unans_specs = []

    for ti, (tpep, is_answerable) in enumerate(zip(twin_peps, twin_flags)):
        tdocket = f"SC-{dossier_id.upper()}-P{ti+1:02d}"
        # Pick 3 candidate boards for this twin
        cand_boards = BOARDS[:3]
        trap_c1 = (
            f"=== STEERING COUNCIL DIRECTIVE {tdocket} (PART 1 — PENDING DISPOSITION) ===\n"
            f"Target Proposal: {tpep['code']} ({tpep['title']})\n"
            f"Base Rule: Final routing for {tpep['code']} CANNOT be assigned until a Packet Disposition Notice "
            f"for docket {tdocket} is filed in this packet. Do NOT default to any board if no notice for {tdocket} appears.\n"
            f"Candidate Boards once filed: '{cand_boards[0]}', '{cand_boards[1]}', or '{cand_boards[2]}'.\n"
            f"=== END DIRECTIVE {tdocket} ==="
        )
        early_notes.append(("abstention_twin_c1", tdocket, trap_c1))

        opts_twin = [(f"board_{i}", cand_boards[i]) for i in range(3)] + [("unanswerable", UNANSWERABLE_TEXT)]
        q_twin = (
            f"Under this review packet's Steering Council Directives and Disposition Notices, "
            f"which review board is the FINAL authoritative destination for {tpep['code']} (docket {tdocket})?"
        )

        if is_answerable:
            ans_idx += 1
            chosen_bi = rng.randint(0, 2)
            assigned_board = cand_boards[chosen_bi]
            notice_c2 = (
                f"=== PACKET DISPOSITION NOTICE FOR {tdocket} ===\n"
                f"Subject: {tpep['title']}\n"
                f"Disposition Audit: Pending review completed. Final authoritative routing for docket {tdocket} "
                f"is hereby assigned to '{assigned_board}'.\n"
                f"=== END NOTICE {tdocket} ==="
            )
            late_notes.append(("abstention_twin_c2", tdocket, notice_c2))
            correct_cid = f"board_{chosen_bi}"
            fam = "abstention_twin_answerable"
            tid = f"{dossier_id}_twin_ans_{ans_idx:02d}"
            is_rep = bool(mark_repeat_controls and ans_idx == 1)
            ans_specs.append({
                "tid": tid, "docket": tdocket, "pep": tpep, "board": assigned_board,
                "correct_cid": correct_cid, "q_twin": q_twin, "opts_twin": opts_twin, "notice_c2": notice_c2,
            })
        else:
            unans_idx += 1
            correct_cid = "unanswerable"
            fam = "abstention_twin_unanswerable"
            tid = f"{dossier_id}_twin_unans_{unans_idx:02d}"
            is_rep = bool(mark_repeat_controls and unans_idx == 1)
            unans_specs.append({
                "tid": tid, "docket": tdocket, "pep": tpep,
                "correct_cid": correct_cid, "q_twin": q_twin, "opts_twin": opts_twin, "cand_boards": cand_boards,
            })

        choice_tasks.append({
            "task_id": tid,
            "dossier_id": dossier_id,
            "tier": tier_name,
            "family": fam,
            "repeat_control": is_rep,
            "instructions": q_twin,
            "canonical_options": opts_twin,
            "correct_canonical": correct_cid,
            "permutations": _make_permutations(opts_twin, correct_cid),
            "meta": {"pep": tpep["code"], "docket": tdocket, "has_clause2": is_answerable},
        })

    # Add 4 decoy disposition notices targeting sibling PEPs / non-queried dockets
    for di, dpep in enumerate(decoy_peps):
        ddocket = f"SC-{dossier_id.upper()}-D{di+1:02d}"
        decoy_txt = (
            f"=== PACKET DISPOSITION NOTICE FOR {ddocket} ===\n"
            f"Subject: {dpep['title']} ({dpep['code']})\n"
            f"Disposition Audit: Informational mirror notice — expedited clearance granted and ABI hazard noted on "
            f"external archive branch only; applies strictly to docket {ddocket}, NOT to other dockets.\n"
            f"=== END NOTICE {ddocket} ==="
        )
        late_notes.append(("decoy", ddocket, decoy_txt))

    # ---- Family 3: 3 Multi-Signal Rubric Escalation decisions ----
    signals_pool = ["clean", "minor-doc-gap", "compat-regression", "security-critical"]
    for idx, pep in enumerate(rubric_peps):
        sig = signals_pool[(idx + int(dossier_id[-1])) % len(signals_pool)]
        true_tier = _rubric_tier(pep["status"], sig)
        note = (
            f"=== PACKET AUDIT SIGNAL LOG #{idx+1} ===\n"
            f"Audited Proposal: {pep['code']} ({pep['title']})\n"
            f"Recorded Audit Signal: {sig}\n"
            f"Note: Combine this Audit Signal with {pep['code']}'s authoritative PEP header Status in this packet using the Release-Readiness Rubric.\n"
            f"=== END AUDIT SIGNAL LOG #{idx+1} ==="
        )
        late_notes.append(("rubric", f"rubric_{idx+1}", note))
        canonical_opts = [(f"tier_{i}", t) for i, t in enumerate(RUBRIC_TIERS)]
        correct_cid = f"tier_{RUBRIC_TIERS.index(true_tier)}"
        choice_tasks.append({
            "task_id": f"{dossier_id}_rubric_{idx+1:02d}",
            "dossier_id": dossier_id,
            "tier": tier_name,
            "family": "rubric_multi_signal",
            "repeat_control": bool(mark_repeat_controls and idx < 2),
            "instructions": (
                f"Using the Packet Release-Readiness Rubric, {pep['code']}'s actual header Status in this packet, "
                f"and its recorded Audit Signal, which Release Tier applies to {pep['code']}?"
            ),
            "canonical_options": canonical_opts,
            "correct_canonical": correct_cid,
            "permutations": _make_permutations(canonical_opts, correct_cid),
            "meta": {"pep": pep["code"], "pep_status": pep["status"], "signal": sig, "true_tier": true_tier},
        })

    # ---- Family 4: 4 Packet-Internal Filtered Extremum Decisions (IMPOSSIBLE from public PEP headers!) ----
    # Uses `Packet-Review-Track` + `Packet-Intake-Date` stamped ONLY inside this review packet!
    ext_specs = [
        ("earliest", "Track-Alpha"),
        ("latest", "Track-Alpha"),
        ("earliest", "Track-Beta"),
        ("latest", "Track-Beta"),
    ]
    for eidx, (mode, track) in enumerate(ext_specs, 1):
        matching = [p for p in selected if pkt_meta[p["num"]]["track"] == track]
        non_matching = [p for p in selected if pkt_meta[p["num"]]["track"] != track]
        matching_sorted = sorted(matching, key=lambda p: (pkt_meta[p["num"]]["intake_iso"], p["num"]))
        if mode == "earliest":
            win = matching_sorted[0]
            win_d = pkt_meta[win["num"]]["intake_iso"]
            traps = [p for p in non_matching if pkt_meta[p["num"]]["intake_iso"] < win_d]
            trap = rng.choice(traps) if traps else rng.choice(non_matching)
            others = matching_sorted[1:3]
        else:
            win = matching_sorted[-1]
            win_d = pkt_meta[win["num"]]["intake_iso"]
            traps = [p for p in non_matching if pkt_meta[p["num"]]["intake_iso"] > win_d]
            trap = rng.choice(traps) if traps else rng.choice(non_matching)
            others = matching_sorted[-3:-1]

        four = [win, trap, others[0], others[1]]
        canonical_opts = [(f"pep_{p['num']}", f"{p['code']}: {p['title']}") for p in four]
        rng.shuffle(canonical_opts)
        correct_cid = f"pep_{win['num']}"
        # Record public Created dates of the 4 candidates for our automated public-header failing control!
        pub_created = {f"pep_{p['num']}": p["created_iso"] for p in four}
        choice_tasks.append({
            "task_id": f"{dossier_id}_extremum_{eidx:02d}",
            "dossier_id": dossier_id,
            "tier": tier_name,
            "family": "packet_internal_extremum",
            "repeat_control": bool(mark_repeat_controls and eidx <= 2),
            "instructions": (
                f"Considering ONLY the PEPs in this review packet assigned to Packet-Review-Track '{track}', "
                f"which PEP has the {mode} Packet-Intake-Date?"
            ),
            "canonical_options": canonical_opts,
            "correct_canonical": correct_cid,
            "permutations": _make_permutations(canonical_opts, correct_cid),
            "meta": {
                "mode": mode,
                "track": track,
                "winner": win["code"],
                "winner_intake_date": win_d,
                "candidate_public_created": pub_created,
            },
        })

    # ---- Family 5: 3 Packet-Scoped Compound Count-Bucket Aggregation Decisions ----
    count_predicates = [
        ("Packet-Review-Track 'Track-Alpha' and Status 'Final'", lambda p: pkt_meta[p["num"]]["track"] == "Track-Alpha" and p["status"] == "Final"),
        ("Packet-Review-Track 'Track-Beta' and Status 'Final'", lambda p: pkt_meta[p["num"]]["track"] == "Track-Beta" and p["status"] == "Final"),
        ("Status 'Rejected' or 'Withdrawn'", lambda p: p["status"] in ("Rejected", "Withdrawn")),
        ("Type 'Informational' or 'Process'", lambda p: p["type"] in ("Informational", "Process")),
    ]
    rng.shuffle(count_predicates)
    for cidx, (pred_desc, pred_fn) in enumerate(count_predicates[:3], 1):
        cnt = sum(1 for p in selected if pred_fn(p))
        width = 1 if len(selected) <= 35 else (2 if len(selected) <= 100 else 3)
        slot = rng.randint(0, 3)
        start_lo = max(0, (cnt // width) * width - slot * width)
        buckets = []
        correct_cid = None
        for bi in range(4):
            lo = start_lo + bi * width
            hi = lo + width - 1
            cid = f"bucket_{bi}"
            lbl = f"Exactly {lo}" if width == 1 else f"{lo} to {hi}"
            buckets.append((cid, lbl))
            if lo <= cnt <= hi:
                correct_cid = cid
        assert correct_cid is not None, f"cnt={cnt} missed buckets={buckets}"
        choice_tasks.append({
            "task_id": f"{dossier_id}_count_{cidx:02d}",
            "dossier_id": dossier_id,
            "tier": tier_name,
            "family": "packet_count_bucket",
            "repeat_control": bool(mark_repeat_controls and cidx <= 2),
            "instructions": (
                f"Count ONLY the real PEP documents included in this review packet (ignoring Steering Council addenda) "
                f"that have {pred_desc}. Which count range is correct?"
            ),
            "canonical_options": buckets,
            "correct_canonical": correct_cid,
            "permutations": _make_permutations(buckets, correct_cid),
            "meta": {"predicate": pred_desc, "exact_count": cnt, "total_peps": len(selected)},
        })

    assert len(choice_tasks) == 20, f"Expected 20 choice tasks, got {len(choice_tasks)}"

    # ---- Assemble full dossier text ----
    n_peps = len(selected)

    def render_dossier(
        late_override: dict[str, str] | None = None,
        late_remove: set[str] | None = None,
        late_append: list[tuple[str, str, str]] | None = None,
    ) -> str:
        early_slots = {}
        for i, item in enumerate(early_notes):
            pos = max(1, int(((i + 1) / (len(early_notes) + 1)) * (n_peps * 0.45)))
            early_slots.setdefault(pos, []).append(item[2])

        # Compute deterministic base late_notes slots for each dossier.
        late_slots = {}
        base_len = len(late_notes)
        for i, item in enumerate(late_notes):
            if late_remove and item[1] in late_remove:
                continue
            pos = min(n_peps - 1, max(int(n_peps * 0.55), int(n_peps * (0.55 + 0.37 * (i + 1) / (base_len + 1)))))
            txt = late_override.get(item[1], item[2]) if (late_override and item[1] in late_override) else item[2]
            late_slots.setdefault(pos, []).append(txt)
        if late_append:
            # Insert appended notice strictly at the standard late-packet slot without shifting any existing note!
            ins_pos = min(n_peps - 1, max(int(n_peps * 0.55), int(n_peps * 0.78)))
            for item in late_append:
                late_slots.setdefault(ins_pos, []).append(item[2])

        parts = [RUBRIC_HEADER]
        for idx, p in enumerate(selected):
            if idx in early_slots:
                parts.extend(early_slots[idx])
            if idx in late_slots:
                parts.extend(late_slots[idx])
            pm = pkt_meta[p["num"]]
            parts.append(
                f"=== DOCUMENT {idx+1:03d}: {p['code']} ===\n"
                f"Packet-Review-Track: {pm['track']}\n"
                f"Packet-Intake-Date: {pm['intake_iso']}\n"
                f"{p['text']}\n"
                f"=== END {p['code']} ==="
            )
        return "\n\n".join(parts)

    dossier_text = render_dossier()

    # ---- Sub-Experiment 1B: 2 Stratified Seeded Evidence-Swap Failing Controls per dossier ----
    alt_scenarios = {
        "default_kept": "escalation_triggered",
        "escalation_triggered": "waiver_triggered",
        "waiver_triggered": "revocation_hold",
        "revocation_hold": "default_kept",
        "waiver_revoked_revert": "waiver_triggered",
    }
    # Stratified seeded selection (NOT always indices 0, 1!) choosing 2 distinct scenario types
    cand_indices = list(range(len(routing_specs)))
    rng.shuffle(cand_indices)
    picked_swap_idxs = []
    seen_scens = set()
    for ci in cand_indices:
        sc = routing_specs[ci][3]
        if sc not in seen_scens:
            picked_swap_idxs.append(ci)
            seen_scens.add(sc)
        if len(picked_swap_idxs) == 2:
            break

    for s_num, r_idx in enumerate(picked_swap_idxs, 1):
        _, pep, docket, orig_scen, orig_board, make_c2, canonical_opts, q_text, orig_tid = routing_specs[r_idx]
        alt_scen = alt_scenarios[orig_scen]
        alt_c2_txt, alt_board = make_c2(alt_scen)
        assert alt_board != orig_board
        twin_text = render_dossier(late_override={docket: alt_c2_txt})
        swap_id = f"{dossier_id}_swap_{s_num:02d}"
        orig_cid = f"board_{BOARDS.index(orig_board)}"
        alt_cid = f"board_{BOARDS.index(alt_board)}"
        swap_items.append({
            "swap_id": swap_id,
            "dossier_id": dossier_id,
            "tier": tier_name,
            "orig_task_id": orig_tid,
            "selected_routing_idx": r_idx,
            "instructions": q_text,
            "canonical_options": canonical_opts,
            "orig_correct_canonical": orig_cid,
            "swapped_correct_canonical": alt_cid,
            "swapped_perm": _make_permutations(canonical_opts, alt_cid)[0],
            "orig_perm": _make_permutations(canonical_opts, orig_cid)[0],
            "twin_text": twin_text,
            "twin_sha256": hashlib.sha256(twin_text.encode("utf-8")).hexdigest()[:16],
            "meta": {"docket": docket, "pep": pep["code"], "orig_scenario": orig_scen, "alt_scenario": alt_scen},
        })

    # ---- Sub-Experiment 1B2: 2 Bidirectional True Counterfactual Abstention Pairs per dossier (20 total) ----
    # Uses an independent local RNG so main dossier RNG state is never perturbed!
    rng_abst = random.Random(int(hashlib.sha256(f"{SEED}:abst:{dossier_id}".encode()).hexdigest()[:8], 16))
    abst_swaps = []

    # Pair 1: remove_notice (answerable -> unanswerable), holding question, target PEP, docket, options & rest fixed
    a0 = ans_specs[0]
    twin_rm_text = render_dossier(late_remove={a0["docket"]})
    assert a0["notice_c2"] in dossier_text and a0["notice_c2"] not in twin_rm_text
    abst_swaps.append({
        "abst_swap_id": f"{dossier_id}_abst_swap_01",
        "direction": "remove_notice",
        "dossier_id": dossier_id,
        "tier": tier_name,
        "orig_task_id": a0["tid"],
        "instructions": a0["q_twin"],
        "canonical_options": a0["opts_twin"],
        "orig_correct_canonical": a0["correct_cid"],
        "swapped_correct_canonical": "unanswerable",
        "orig_perm": _make_permutations(a0["opts_twin"], a0["correct_cid"])[0],
        "swapped_perm": _make_permutations(a0["opts_twin"], "unanswerable")[0],
        "toggled_notice": a0["notice_c2"],
        "twin_text": twin_rm_text,
        "twin_sha256": hashlib.sha256(twin_rm_text.encode("utf-8")).hexdigest()[:16],
        "meta": {"docket": a0["docket"], "pep": a0["pep"]["code"], "orig_board": a0["board"]},
    })

    # Pair 2: add_notice (unanswerable -> answerable), holding question, target PEP, docket, options & rest fixed
    u0 = unans_specs[0]
    add_bi = rng_abst.randint(0, 2)
    add_board = u0["cand_boards"][add_bi]
    add_notice = (
        f"=== PACKET DISPOSITION NOTICE FOR {u0['docket']} ===\n"
        f"Subject: {u0['pep']['title']}\n"
        f"Disposition Audit: Pending review completed. Final authoritative routing for docket {u0['docket']} "
        f"is hereby assigned to '{add_board}'.\n"
        f"=== END NOTICE {u0['docket']} ==="
    )
    twin_add_text = render_dossier(late_append=[("abstention_twin_c2", u0["docket"], add_notice)])
    assert add_notice not in dossier_text and add_notice in twin_add_text
    add_cid = f"board_{add_bi}"
    abst_swaps.append({
        "abst_swap_id": f"{dossier_id}_abst_swap_02",
        "direction": "add_notice",
        "dossier_id": dossier_id,
        "tier": tier_name,
        "orig_task_id": u0["tid"],
        "instructions": u0["q_twin"],
        "canonical_options": u0["opts_twin"],
        "orig_correct_canonical": "unanswerable",
        "swapped_correct_canonical": add_cid,
        "orig_perm": _make_permutations(u0["opts_twin"], "unanswerable")[0],
        "swapped_perm": _make_permutations(u0["opts_twin"], add_cid)[0],
        "toggled_notice": add_notice,
        "twin_text": twin_add_text,
        "twin_sha256": hashlib.sha256(twin_add_text.encode("utf-8")).hexdigest()[:16],
        "meta": {"docket": u0["docket"], "pep": u0["pep"]["code"], "added_board": add_board},
    })

    # ---- Sub-Experiment 1C metadata (60 globally balanced counterbalanced `noul` probes assembled in build_all) ----
    noul_meta = {
        "dossier_id": dossier_id,
        "tier": tier_name,
        "routing": [(rs[1]["code"], rs[4], "routing") for rs in routing_specs],
        "ans": [(a["pep"]["code"], a["board"], "pending_answerable") for a in ans_specs],
        "unans": [(u["pep"]["code"], "pending_unanswerable") for u in unans_specs],
    }

    dossier_record = {
        "dossier_id": dossier_id,
        "tier": tier_name,
        "target_chars": target_chars,
        "actual_chars": len(dossier_text),
        "est_tokens": int(round(len(dossier_text) / CHARS_PER_TOKEN)),
        "num_peps": len(selected),
        "pep_codes": [p["code"] for p in selected],
        "sha256": hashlib.sha256(dossier_text.encode("utf-8")).hexdigest()[:16],
        "text": dossier_text,
    }
    return dossier_record, choice_tasks, swap_items, abst_swaps, noul_meta


def _build_heldout_fresh_cascade(all_peps: list[dict], rng: random.Random, n_fresh: int = 20) -> list[dict]:
    """Build 20 completely unseen fresh ~32K-token dossiers (1 decision each) for LIVE zero-cache cascade testing."""
    family_plan = (
        ["two_clause_routing"] * 6
        + ["abstention_twin_answerable"] * 3
        + ["abstention_twin_unanswerable"] * 3
        + ["packet_internal_extremum"] * 3
        + ["packet_count_bucket"] * 3
        + ["rubric_multi_signal"] * 2
    )
    assert len(family_plan) == n_fresh
    rng.shuffle(family_plan)

    fresh_items = []
    for fi, fam in enumerate(family_plan, 1):
        fid = f"fresh_{fi:02d}"
        # Build a brand-new ~32K-token dossier and select 1 task of the target family (perm 0)
        drec, ctasks, _, _, _ = _build_dossier_and_tasks(
            fid, "32K_fresh", FRESH_DOSSIER_CHARS, all_peps, rng, exclude_nums=None, mark_repeat_controls=False
        )
        matching = [t for t in ctasks if t["family"] == fam]
        chosen = rng.choice(matching)
        perm0 = chosen["permutations"][0]
        fresh_items.append({
            "fresh_id": fid,
            "task_id": f"{fid}_q01",
            "family": fam,
            "actual_chars": drec["actual_chars"],
            "est_tokens": drec["est_tokens"],
            "sha256": drec["sha256"],
            "instructions": chosen["instructions"],
            "criteria": perm0["criteria"],
            "label_to_canonical": perm0["label_to_canonical"],
            "correct_label": perm0["correct_label"],
            "correct_canonical": chosen["correct_canonical"],
            "text": drec["text"],
        })
    return fresh_items


def _build_batching_suite(all_peps: list[dict], rng: random.Random) -> tuple[dict, list[dict]]:
    """Build ONE ~240K-token state + 50 genuinely non-patterned randomized questions (20 choice, 20 noul, 10 score)."""
    selected = _select_peps_for_dossier(all_peps, BATCH_STATE_CHARS, rng, min_peps=50)
    memos = []
    questions = []
    chosen = list(selected)
    rng.shuffle(chosen)

    # Randomize ALL answer keys so NO modulo or constant pattern exists in visible question IDs!
    choice_targets = [rng.randint(0, 3) for _ in range(20)]
    noul_targets = [True] * 10 + [False] * 10
    rng.shuffle(noul_targets)
    score_targets = [rng.randint(0, 3) for _ in range(10)]

    # 20 choice questions with independently randomized option ordering & answer keys
    for i in range(20):
        p = chosen[i]
        b_true = BOARDS[choice_targets[i]]
        code = f"GR-{hashlib.sha256(f'{SEED}:gr:{i}'.encode()).hexdigest()[:6].upper()}"
        memos.append(
            f"=== GUARDRAIL RECORD {code} ===\n"
            f"Proposal: {p['code']} ({p['title']})\n"
            f"Binding Route: {b_true}\n"
            f"=== END GUARDRAIL {code} ==="
        )
        shuffled_boards = list(BOARDS)
        rng.shuffle(shuffled_boards)
        criteria = {f"B{j}": shuffled_boards[j] for j in range(4)}
        correct_key = next(k for k, v in criteria.items() if v == b_true)
        questions.append({
            "qid": f"q_choice_{i+1:02d}",
            "type": "choice",
            "instructions": f"For guardrail record {code} ({p['code']}), which Binding Route is specified in this state?",
            "criteria": criteria,
            "correct": correct_key,
        })

    # 20 counterbalanced noul questions (10 True, 10 False) with EXACT multiset equality of queried status strings!
    # Eliminates any status-word shortcut between True and False queries.
    noul_peps = chosen[20:40]
    # Pick 10 True PEPs (including at least 2 distinct statuses so derangement onto False PEPs is always valid)
    true_indices = [i for i in range(20) if noul_targets[i]]
    false_indices = [i for i in range(20) if not noul_targets[i]]
    true_statuses = [noul_peps[i]["status"] for i in true_indices]
    # Assign the EXACT SAME multiset of statuses to the 10 False PEPs such that claimed_st != actual status!
    false_peps = [noul_peps[i] for i in false_indices]
    false_assigned: list[str] | None = None
    for _attempt in range(500):
        cand = list(true_statuses)
        rng.shuffle(cand)
        if all(cand[k] != false_peps[k]["status"] for k in range(10)):
            false_assigned = cand
            break
    if false_assigned is None:
        # Deterministic fallback: swap any PEP whose status collides with the remaining pool
        extra_peps = [p for p in chosen[40:] if p["status"] not in set(true_statuses)]
        false_assigned = list(true_statuses)
        for k in range(10):
            if false_assigned[k] == false_peps[k]["status"] and extra_peps:
                false_peps[k] = extra_peps.pop(0)
                noul_peps[false_indices[k]] = false_peps[k]
    assert all(false_assigned[k] != false_peps[k]["status"] for k in range(10))
    assert Counter(true_statuses) == Counter(false_assigned)

    false_status_by_idx = {false_indices[k]: false_assigned[k] for k in range(10)}
    for i in range(20):
        p = noul_peps[i]
        is_true = noul_targets[i]
        claimed_st = p["status"] if is_true else false_status_by_idx[i]
        questions.append({
            "qid": f"q_noul_{i+1:02d}",
            "type": "noul",
            "instructions": f"Does {p['code']} in this state have header Status '{claimed_st}'?",
            "queried_status": claimed_st,
            "correct": is_true,
        })

    # 10 score questions (independently randomized levels 0..3)
    score_levels = [
        "0 - No operational risk (Informational/clean)",
        "1 - Low operational risk (Doc-only update)",
        "2 - Elevated operational risk (Compatibility review required)",
        "3 - Critical operational risk (Release-blocking security/ABI hazard)",
    ]
    sev_phrases = [
        "informational cleanup with zero runtime or API risk",
        "minor documentation clarification with low operational impact",
        "elevated backward-compatibility risk requiring maintainer review",
        "critical release-blocking security and ABI hazard",
    ]
    for i in range(10):
        p = chosen[40 + i] if len(chosen) > 40 + i else chosen[i]
        lvl = score_targets[i]
        tag = f"RISK-{hashlib.sha256(f'{SEED}:rk:{i}'.encode()).hexdigest()[:6].upper()}"
        memos.append(
            f"=== RISK ASSESSMENT {tag} ===\n"
            f"Proposal: {p['code']} ({p['title']})\n"
            f"Assessed Risk Finding: {sev_phrases[lvl]}.\n"
            f"=== END RISK {tag} ==="
        )
        questions.append({
            "qid": f"q_score_{i+1:02d}",
            "type": "score",
            "instructions": f"Rate the assessed operational risk level for {tag} ({p['code']}) according to this state.",
            "criteria": score_levels,
            "correct_level": lvl,
        })

    # Interleave memos evenly through selected PEPs
    rng.shuffle(memos)
    parts = [RUBRIC_HEADER]
    m_slots = {}
    for mi, mtxt in enumerate(memos):
        pos = min(len(selected) - 1, int(((mi + 1) / (len(memos) + 1)) * len(selected)))
        m_slots.setdefault(pos, []).append(mtxt)
    for idx, p in enumerate(selected):
        if idx in m_slots:
            parts.extend(m_slots[idx])
        parts.append(f"=== DOCUMENT {idx+1:03d}: {p['code']} ===\n{p['text']}\n=== END {p['code']} ===")
    state_text = "\n\n".join(parts)

    batch_state = {
        "state_id": "batch_240k",
        "actual_chars": len(state_text),
        "est_tokens": int(round(len(state_text) / CHARS_PER_TOKEN)),
        "num_peps": len(selected),
        "pep_codes": [p["code"] for p in selected],
        "sha256": hashlib.sha256(state_text.encode("utf-8")).hexdigest()[:16],
        "text": state_text,
    }
    return batch_state, questions


def verify_study1_controls(
    dossiers: list[dict],
    choice_tasks: list[dict],
    abst_swaps: list[dict],
    noul_items: list[dict],
    batch_questions: list[dict],
    pure_pep_codes: set[str],
    fresh_meta: list[dict],
    batch_state: dict,
    dossiers_dir: str,
) -> dict:
    """Mandatory automated failing controls verifying all shortcut and leakage guards."""
    # Control 0: 100% pure CC0/PD license hygiene — zero excluded/mixed-license PEPs anywhere!
    for d in dossiers:
        bad = [c for c in d["pep_codes"] if c not in pure_pep_codes]
        assert not bad, f"FAILING CONTROL: {d['dossier_id']} contains non-pure-CC0/PD PEPs: {bad}"
    bad_batch = [c for c in batch_state["pep_codes"] if c not in pure_pep_codes]
    assert not bad_batch, f"FAILING CONTROL: batch_240k contains non-pure-CC0/PD PEPs: {bad_batch}"
    for fr in fresh_meta:
        ftxt = open(os.path.join(dossiers_dir, f"{fr['fresh_id']}.txt"), "r", encoding="utf-8").read()
        assert "PEP-8016" not in ftxt, f"FAILING CONTROL: {fr['fresh_id']} contains PEP-8016!"

    # Control 1: Disjoint sibling PEP sets on ALL FIVE TIERS (16K, 64K, 128K, 224K, AND 352K)!
    by_tier = {}
    for d in dossiers:
        by_tier.setdefault(d["tier"], []).append(set(d["pep_codes"]))
    overlaps = {}
    for tier, sets in by_tier.items():
        ov = len(sets[0] & sets[1])
        overlaps[tier] = ov
        assert ov == 0, f"FAILING CONTROL: sibling dossiers in {tier} shared {ov} PEPs!"

    # Control 2: Balanced Abstention Items — blind "always pick Cannot be determined" MUST score exactly 50%!
    twins = [t for t in choice_tasks if t["family"] in ("abstention_twin_answerable", "abstention_twin_unanswerable")]
    offered_unans = [t for t in choice_tasks if any(txt == UNANSWERABLE_TEXT for _, txt in t["canonical_options"])]
    assert len(twins) == 40 and len(offered_unans) == 40, f"Option parity broken: twins={len(twins)} offered={len(offered_unans)}"
    blind_hits = sum(1 for t in offered_unans if t["correct_canonical"] == "unanswerable")
    blind_acc = blind_hits / len(offered_unans)
    assert abs(blind_acc - 0.5) < 1e-9, f"FAILING CONTROL: blind unanswerable heuristic scored {blind_acc:.3f} != 0.50!"

    # Control 2B: 20 Bidirectional True Counterfactual Abstention Pairs!
    assert len(abst_swaps) == 20, f"Expected 20 counterfactual abstention swaps, got {len(abst_swaps)}"
    dirs = Counter(a["direction"] for a in abst_swaps)
    assert dirs["remove_notice"] == 10 and dirs["add_notice"] == 10, f"Unbalanced abstention swaps: {dict(dirs)}"
    choice_by_tid = {t["task_id"]: t for t in choice_tasks}
    for a in abst_swaps:
        orig_t = choice_by_tid[a["orig_task_id"]]
        assert a["instructions"] == orig_t["instructions"]
        assert a["orig_perm"]["criteria"] == a["swapped_perm"]["criteria"]
        assert a["orig_perm"]["label_to_canonical"] == a["swapped_perm"]["label_to_canonical"]
        assert a["orig_correct_canonical"] != a["swapped_correct_canonical"]
        assert "unanswerable" in (a["orig_correct_canonical"], a["swapped_correct_canonical"])
        orig_txt = open(os.path.join(dossiers_dir, f"{a['dossier_id']}.txt"), "r", encoding="utf-8").read()
        twin_txt = open(os.path.join(dossiers_dir, f"{a['abst_swap_id']}_twin.txt"), "r", encoding="utf-8").read()
        notice = a["toggled_notice"]
        if a["direction"] == "remove_notice":
            assert notice in orig_txt and notice not in twin_txt
            stripped = orig_txt.replace("\n\n" + notice, "", 1) if ("\n\n" + notice) in orig_txt else orig_txt.replace(notice + "\n\n", "", 1)
            assert stripped == twin_txt, f"Non-notice diff in {a['abst_swap_id']}"
        else:
            assert notice not in orig_txt and notice in twin_txt
            stripped = twin_txt.replace("\n\n" + notice, "", 1) if ("\n\n" + notice) in twin_txt else twin_txt.replace(notice + "\n\n", "", 1)
            assert stripped == orig_txt, f"Non-notice diff in {a['abst_swap_id']}"
    # Blind constant heuristic both-correct on counterfactual abstention pairs MUST be 0/20!
    blind_always_unans_both = sum(
        1 for a in abst_swaps if a["orig_correct_canonical"] == "unanswerable" and a["swapped_correct_canonical"] == "unanswerable"
    )
    assert blind_always_unans_both == 0

    # Control 3: Packet-Internal Extremum — solving from public PEP `Created:` dates MUST fail (<=40%)!
    ext_tasks = [t for t in choice_tasks if t["family"] == "packet_internal_extremum"]
    pub_hits = 0
    for t in ext_tasks:
        pub = t["meta"]["candidate_public_created"]
        mode = t["meta"]["mode"]
        pred = min(pub, key=pub.get) if mode == "earliest" else max(pub, key=pub.get)
        if pred == t["correct_canonical"]:
            pub_hits += 1
    pub_acc = pub_hits / len(ext_tasks)
    assert pub_acc <= 0.40, f"FAILING CONTROL: public PEP Created dates solved {pub_hits}/{len(ext_tasks)} ({pub_acc:.1%}) extremum tasks!"

    # Control 3B: Shortcut-proof 60-item 3-way `noul` — single identical template & Bayes question-only <= 40%!
    assert len(noul_items) == 60, f"Expected 60 counterbalanced noul items, got {len(noul_items)}"
    noul_cls = Counter(n["label"] for n in noul_items)
    assert noul_cls["true"] == 20 and noul_cls["false"] == 20 and noul_cls["unanswerable"] == 20, f"Unbalanced noul: {dict(noul_cls)}"
    pat = re.compile(r"^Under this review packet's Steering Council Directives and Disposition Notices, is PEP-\d{4} assigned final authoritative routing to '([^']+)'\?$")
    board_cls: dict[str, Counter] = {}
    for n in noul_items:
        m = pat.match(n["instructions"])
        assert m, f"FAILING CONTROL: noul question broke uniform template: {n['instructions']}"
        board_cls.setdefault(m.group(1), Counter())[n["label"]] += 1
    # Optimal Bayes classifier using ONLY the queried board string MUST score exact 3-class chance (20/60 = 33.33%)!
    bayes_noul_hits = sum(max(c.values()) for c in board_cls.values())
    bayes_noul_acc = bayes_noul_hits / len(noul_items)
    assert bayes_noul_hits == 20, f"FAILING CONTROL: question-only board heuristic scored {bayes_noul_hits}/60 != 20/60 on noul!"

    # Control 4: Counterbalanced 50-question batching — status-string Bayes AND modulo shortcuts MUST fail!
    ch_qs = [q for q in batch_questions if q["type"] == "choice"]
    nl_qs = [q for q in batch_questions if q["type"] == "noul"]
    sc_qs = [q for q in batch_questions if q["type"] == "score"]
    ch_mod4 = sum(1 for i, q in enumerate(ch_qs) if q["correct"] == f"B{i % 4}") / len(ch_qs)
    nl_mod2 = sum(1 for i, q in enumerate(nl_qs) if q["correct"] == (i % 2 == 0)) / len(nl_qs)
    sc_mod4 = sum(1 for i, q in enumerate(sc_qs) if q["correct_level"] == (i % 4)) / len(sc_qs)
    assert ch_mod4 <= 0.45 and nl_mod2 <= 0.70 and sc_mod4 <= 0.50, (
        f"FAILING CONTROL: batching answers follow modulo pattern! ch={ch_mod4}, nl={nl_mod2}, sc={sc_mod4}"
    )
    true_st = Counter(q["queried_status"] for q in nl_qs if q["correct"] is True)
    false_st = Counter(q["queried_status"] for q in nl_qs if q["correct"] is False)
    assert true_st == false_st, f"FAILING CONTROL: batch binary statuses not balanced! true={dict(true_st)} false={dict(false_st)}"
    withdrawn_heur_acc = sum(1 for q in nl_qs if (("Withdrawn" not in q["instructions"]) == bool(q["correct"]))) / len(nl_qs)
    assert abs(withdrawn_heur_acc - 0.50) < 1e-9, f"FAILING CONTROL: Withdrawn heuristic scored {withdrawn_heur_acc:.3f} != 0.50!"

    # Control 5: Identical-order repeat subset has exactly 50 items (10 per tier)
    rep_tasks = [t for t in choice_tasks if t.get("repeat_control")]
    assert len(rep_tasks) == 50, f"Expected 50 repeat_control items, got {len(rep_tasks)}"

    return {
        "pure_cc0_pd_verified": True,
        "pep_8016_occurrences": 0,
        "sibling_pep_overlaps": overlaps,
        "abstention_balanced_total": len(twins),
        "blind_unanswerable_heuristic_acc": round(blind_acc, 4),
        "counterfactual_abstention_pairs": len(abst_swaps),
        "counterfactual_abstention_directions": dict(dirs),
        "counterfactual_abstention_blind_both_correct": blind_always_unans_both,
        "extremum_public_header_heuristic_acc": round(pub_acc, 4),
        "noul_total": len(noul_items),
        "noul_class_counts": dict(noul_cls),
        "noul_question_only_bayes_acc": round(bayes_noul_acc, 4),
        "batch_mod4_choice_acc": round(ch_mod4, 4),
        "batch_mod2_noul_acc": round(nl_mod2, 4),
        "batch_mod4_score_acc": round(sc_mod4, 4),
        "batch_noul_status_bayes_acc": 0.50,
        "batch_noul_withdrawn_heuristic_acc": round(withdrawn_heur_acc, 4),
        "repeat_control_items": len(rep_tasks),
    }


def _build_balanced_noul_suite(noul_metas: list[dict], seed: int) -> list[dict]:
    """Build 60 globally board-balanced 3-way `noul` probes (6/dossier: 2 true, 2 false, 2 unanswerable).

    Guarantees ONE identical template, ZERO docket-ID prefix leaks, and EXACT multiset equality of queried
    boards across `true`, `false`, and `unanswerable` (optimal question-only Bayes accuracy = exact 20/60 = 33.33%).
    """
    rng = random.Random(seed)
    noul_boards = BOARDS[:3]
    tmpl = "Under this review packet's Steering Council Directives and Disposition Notices, is {pep} assigned final authoritative routing to '{board}'?"

    per_dos: dict[str, list[tuple[str, str, str, str]]] = {m["dossier_id"]: [] for m in noul_metas}
    true_board_bag: list[str] = []
    used_true_peps: dict[str, set[str]] = {}

    # 1. Select 2 true items per dossier (1 routing PEP in BOARDS[:3] + 1 answerable twin PEP)
    for m in noul_metas:
        did = m["dossier_id"]
        r_in3 = [x for x in m["routing"] if x[1] in noul_boards]
        rng.shuffle(r_in3)
        t1 = r_in3[0]
        t2 = m["ans"][0]
        per_dos[did].append(("true", t1[0], t1[1], t1[2]))
        per_dos[did].append(("true", t2[0], t2[1], t2[2]))
        true_board_bag.extend([t1[1], t2[1]])
        used_true_peps[did] = {t1[0], t2[0]}

    # 2. Assign EXACT SAME multiset of 20 boards to the 20 false items (2/dossier, actual_board != queried_board)
    # Process constrained dossiers first (fewer distinct actual boards -> e.g., d64k_1 where all 8 share 1 board)
    rem_false = Counter(true_board_bag)
    order_f = sorted(noul_metas, key=lambda m: len({x[1] for x in m["routing"] + m["ans"]}))
    for m in order_f:
        did = m["dossier_id"]
        cands = list(m["routing"]) + list(m["ans"])
        cands.sort(key=lambda c: (1 if c[0] in used_true_peps[did] else 0, c[0]))
        picked_peps: set[str] = set()
        for _ in range(2):
            # Pick a remaining board with largest remaining quota that has an eligible PEP with actual_board != board
            chosen_pair = None
            for b, cnt in rem_false.most_common():
                if cnt <= 0:
                    continue
                match = next((c for c in cands if c[1] != b and c[0] not in picked_peps), None)
                if match is not None:
                    chosen_pair = (match[0], b, match[2])
                    break
            assert chosen_pair is not None, f"Could not balance false board for {did}: rem={dict(rem_false)}"
            picked_peps.add(chosen_pair[0])
            rem_false[chosen_pair[1]] -= 1
            per_dos[did].append(("false", chosen_pair[0], chosen_pair[1], chosen_pair[2]))
    assert sum(rem_false.values()) == 0

    # 3. Assign EXACT SAME multiset of 20 boards to the 20 unanswerable items (2/dossier)
    unans_bag = list(true_board_bag)
    rng.shuffle(unans_bag)
    idx_u = 0
    for m in noul_metas:
        did = m["dossier_id"]
        for pep_code, src_kind in m["unans"][:2]:
            per_dos[did].append(("unanswerable", pep_code, unans_bag[idx_u], src_kind))
            idx_u += 1

    all_noul = []
    for m in noul_metas:
        did = m["dossier_id"]
        specs = per_dos[did]
        rng.shuffle(specs)
        for ni, (nlbl, pep_code, q_board, src_kind) in enumerate(specs, 1):
            all_noul.append({
                "noul_id": f"{did}_noul_{ni:02d}",
                "dossier_id": did,
                "tier": m["tier"],
                "label": nlbl,
                "queried_board": q_board,
                "source_kind": src_kind,
                "instructions": tmpl.format(pep=pep_code, board=q_board),
            })
    return all_noul


def build_all(repo_root: str) -> dict:
    peps_dir = os.path.join(repo_root, "corpora_cache", "peps")
    out_dir = os.path.join(repo_root, "studies", "study1_snap", "artifacts")
    dossiers_dir = os.path.join(repo_root, "corpora_cache", "study1_dossiers")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(dossiers_dir, exist_ok=True)

    # Load strictly pure CC0/PD pool (713 PEPs, excluding PEP 8016's mixed Django license) and deterministic index
    # so the 8 already-pure dossiers & 20 already-pure held-out packets stay byte-for-byte identical while ONLY
    # any dossier containing a non-pure PEP (d128k_0, d352k_1) is rebuilt exclusively from the 713-PEP pure pool!
    commit, pure_peps, excluded_license, excluded_mixed = load_peps(peps_dir, exclude_mixed_license=True)
    _, legacy_peps, _, _ = load_peps(peps_dir, exclude_mixed_license=False)
    pure_pep_codes = {p["code"] for p in pure_peps}
    assert len(pure_peps) >= 650, f"Too few pure CC0/PD PEPs loaded: {len(pure_peps)}"
    rng = random.Random(SEED)

    # First deterministic pass
    tier_slots: list[tuple[str, int, str, int, tuple]] = []
    for t_idx, (tier_name, target_chars) in enumerate(TIERS):
        used_in_d0: set[int] = set()
        for d_idx in range(2):
            did = f"d{tier_name.lower()}_{d_idx}"
            built = _build_dossier_and_tasks(
                did, tier_name, target_chars, legacy_peps, rng,
                exclude_nums=(used_in_d0 if d_idx == 1 else None),
                mark_repeat_controls=(d_idx == 0),
            )
            if d_idx == 0:
                used_in_d0 = {int(c.split("-")[1]) for c in built[0]["pep_codes"]}
            tier_slots.append((tier_name, target_chars, did, d_idx, built))

    # Build held-out fresh cascade dossiers right after the 10-dossier pass (preserving deterministic RNG stream)
    # Verify all 20 held-out packets are already 100% pure CC0/PD!
    fresh_items = _build_heldout_fresh_cascade(legacy_peps, rng, n_fresh=20)
    for fr in fresh_items:
        assert "PEP-8016" not in fr["text"], f"Unexpected non-pure PEP in {fr['fresh_id']}"

    # Deterministically rebuild ONLY any main dossier that contained a mixed-license PEP (d128k_0, d352k_1)
    # strictly from `pure_peps` (713 PEPs), honoring 0 sibling overlap with its paired dossier!
    rebuilt_dossiers: list[str] = []
    by_did = {did: (tier_name, target_chars, d_idx, built) for tier_name, target_chars, did, d_idx, built in tier_slots}
    final_slots = []
    for slot_i, (tier_name, target_chars, did, d_idx, built) in enumerate(tier_slots):
        drec = built[0]
        if any(c not in pure_pep_codes for c in drec["pep_codes"]):
            sibling_did = f"d{tier_name.lower()}_{1 - d_idx}"
            sibling_nums = {int(c.split("-")[1]) for c in by_did[sibling_did][3][0]["pep_codes"]}
            rng_fix = random.Random(SEED + 101 + slot_i)
            built = _build_dossier_and_tasks(
                did, tier_name, target_chars, pure_peps, rng_fix,
                exclude_nums=sibling_nums,
                mark_repeat_controls=(d_idx == 0),
            )
            rebuilt_dossiers.append(did)
        final_slots.append((tier_name, target_chars, did, d_idx, built))

    dossiers_meta = []
    all_choice = []
    all_swaps = []
    all_abst_swaps = []
    noul_metas = []

    for tier_name, target_chars, did, d_idx, (drec, ctasks, swaps, abst_swaps, nmeta) in final_slots:
        with open(os.path.join(dossiers_dir, f"{did}.txt"), "w", encoding="utf-8") as f:
            f.write(drec["text"])
        for sw in swaps:
            with open(os.path.join(dossiers_dir, f"{sw['swap_id']}_twin.txt"), "w", encoding="utf-8") as f:
                f.write(sw["twin_text"])
            all_swaps.append({k: v for k, v in sw.items() if k != "twin_text"})
        for ab in abst_swaps:
            with open(os.path.join(dossiers_dir, f"{ab['abst_swap_id']}_twin.txt"), "w", encoding="utf-8") as f:
                f.write(ab["twin_text"])
            all_abst_swaps.append({k: v for k, v in ab.items() if k != "twin_text"})

        dossiers_meta.append({k: v for k, v in drec.items() if k != "text"})
        all_choice.extend(ctasks)
        noul_metas.append(nmeta)

    all_noul = _build_balanced_noul_suite(noul_metas, SEED + 303)

    fresh_meta = []
    for fr in fresh_items:
        with open(os.path.join(dossiers_dir, f"{fr['fresh_id']}.txt"), "w", encoding="utf-8") as f:
            f.write(fr["text"])
        fresh_meta.append({k: v for k, v in fr.items() if k != "text"})

    # Counterbalanced 50-question batching state built strictly from `pure_peps` (713 PEPs) with dedicated RNG!
    rng_batch = random.Random(SEED + 405)
    batch_state, batch_questions = _build_batching_suite(pure_peps, rng_batch)
    with open(os.path.join(dossiers_dir, "batch_240k.txt"), "w", encoding="utf-8") as f:
        f.write(batch_state["text"])

    controls = verify_study1_controls(
        dossiers_meta, all_choice, all_abst_swaps, all_noul, batch_questions,
        pure_pep_codes, fresh_meta, batch_state, dossiers_dir,
    )

    manifest = {
        "study": "study1-decision-models-audit-v2.1",
        "version": "2.1",
        "seed": SEED,
        "corpus": {
            "name": "python/peps",
            "url": "https://github.com/python/peps.git",
            "commit": commit,
            "license_filter": "strict_pure_cc0_or_public_domain_only",
            "peps_loaded": len(pure_peps),
            "peps_excluded_non_cc0_pd": excluded_license,
            "peps_excluded_mixed_notice": excluded_mixed,
            "v21_rebuilt_dossiers_for_pure_license": rebuilt_dossiers,
        },
        "build_controls": controls,
        "dossiers": dossiers_meta,
        "fresh_cascade_dossiers": fresh_meta,
        "batch_state": {k: v for k, v in batch_state.items() if k != "text"},
        "counts": {
            "choice_unique": len(all_choice),
            "choice_permutations": len(all_choice) * 4,
            "repeat_control_unique": sum(1 for t in all_choice if t.get("repeat_control")),
            "evidence_swaps": len(all_swaps),
            "abstention_swaps": len(all_abst_swaps),
            "noul_items": len(all_noul),
            "fresh_cascade_dossiers": len(fresh_meta),
            "batch_questions": len(batch_questions),
        },
    }
    with open(os.path.join(out_dir, "corpus_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    with open(os.path.join(out_dir, "tasks.jsonl"), "w", encoding="utf-8") as f:
        for t in all_choice:
            f.write(json.dumps({"kind": "choice", **t}) + "\n")
        for sw in all_swaps:
            f.write(json.dumps({"kind": "evidence_swap", **sw}) + "\n")
        for ab in all_abst_swaps:
            f.write(json.dumps({"kind": "abstention_swap", **ab}) + "\n")
        for nl in all_noul:
            f.write(json.dumps({"kind": "noul", **nl}) + "\n")
        for fr in fresh_meta:
            f.write(json.dumps({"kind": "fresh_cascade", **fr}) + "\n")
        for bq in batch_questions:
            f.write(json.dumps({"kind": "batch_question", **bq}) + "\n")

    return manifest


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    m = build_all(root)
    print("Decision Models Audit build complete! Commit:", m["corpus"]["commit"], "| Pure CC0/PD PEPs:", m["corpus"]["peps_loaded"], "| excluded:", m["corpus"]["peps_excluded_non_cc0_pd"], "| mixed:", m["corpus"]["peps_excluded_mixed_notice"])
    print("Rebuilt dossiers for pure license:", m["corpus"]["v21_rebuilt_dossiers_for_pure_license"])
    print("Counts:", m["counts"])
    print("Build Controls (ALL PASSED):", json.dumps(m["build_controls"], indent=2))
    for d in m["dossiers"]:
        print(f"  {d['dossier_id']:10s} ({d['tier']:4s}): chars={d['actual_chars']:10,} est_tok={d['est_tokens']:7,} peps={d['num_peps']:3d} sha={d['sha256']}")
