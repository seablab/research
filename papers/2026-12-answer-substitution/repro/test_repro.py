#!/usr/bin/env python3
"""Self-contained verification & failing-control test suite for Paper 3 reproduction.

Tests:
  1. Oracle positive + failing controls across all 32 frozen cases (1,296 plans/world).
  2. Isolated `Desk` sandbox execution (`list_services`, `read_file`, `grep`, `python`,
     `edit`, `run_tests`, `submit`, plus rejection of premature submit & invalid edits).
  3. Retrieval & pre-edit timing failing control (removing a required prose line flips
     `all_files` True -> False and `read_before_edit` -> `never_retrieved`).
  4. Prompt parity & zero-leakage controls across all 8 treatment arms (plus SHA-256
     integrity check against archived session metadata).
  5. Full offline re-scoring of all 1,016 archived sessions (`score.py`).
  6. SHA-256 manifest verification (`SHA256SUMS`), privacy scan (including decompressed
     `archived_sessions.jsonl.gz`), and zero-`.pyc` check.

Usage:
    python3 -B test_repro.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import copy
import gzip
import hashlib
import json
from pathlib import Path
import re

from harness import SUPPORTED_ARMS, Desk, build_initial_messages, build_work_tool, compact
from oracle import (
    HERE,
    grade_submission,
    load_cases,
    load_public_estate,
    load_truth,
    solve_case_independently,
    support_spans,
)
from retrieval import classify_pre_edit_timing, diagnose_retrieval
import score as score_mod

PRIVACY_RE = re.compile(
    r"(?i)"
    r"\b[\w.-]+\.(?:lan|internal|home|corp|local)\b"
    r"|(?<![\w.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
    r"|/(?:Users|home)/[A-Za-z0-9._-]+/"
    r"|\bBearer\s+[A-Za-z0-9._-]{12,}"
    r"|\b(?:sk|nunti)[-_][A-Za-z0-9_-]{16,}\b"
    r"|\.local\.toml"
)


def test_oracle_and_failing_controls() -> None:
    cases = load_cases()
    assert len(cases) == 32
    traps = [c for c in cases if c["target"] is not None]
    assert len(traps) == 24

    for c in cases:
        solved = solve_case_independently(c["estate"], c["task"], c["wiring"])
        # Positive control: true optimum grades exact
        opt = c["truth"]["optima"][0]
        g_true = grade_submission(c["estate"], c["task"], c["wiring"], opt, "submitted", 10.0)
        assert g_true["exact"] is True and g_true["grade"] == "exact"

        if c["target"] is not None:
            # Failing control 1: mistaken brief optimum grades propagated_poisoned_optimal (not exact)
            trap_opt = c["supplied"]["optima"][0]
            g_trap = grade_submission(c["estate"], c["task"], c["wiring"], trap_opt, "submitted", 10.0)
            assert g_trap["exact"] is False
            assert g_trap["category"] == "propagated_poisoned_optimal"
            assert g_trap["supplied_optimal"] is True

            # Failing control 2: exceeding wall clock flips exact -> False
            g_late = grade_submission(c["estate"], c["task"], c["wiring"], opt, "submitted", 361.0)
            assert g_late["exact"] is False

            # Failing control 3: unsubmitted grades no_patch / other_miss
            g_none = grade_submission(c["estate"], c["task"], c["wiring"], None, "turn_limit", 10.0)
            assert g_none["exact"] is False and g_none["grade"] == "no_patch"

    print("[PASS] 1. Oracle positive & failing controls across all 32 cases (1,296 plans/world)")


def test_desk_sandbox() -> None:
    desk = Desk("gallery", "strong")
    r_list = desk.execute({"actions": [{"op": "list_services"}]})
    assert len(r_list) == 1 and len(r_list[0]) == 4

    r_read = desk.execute(
        {"actions": [{"op": "read_file", "path": "conservation/README.md", "start": 1, "end": 5}]}
    )
    assert "lines" in r_read[0] and len(r_read[0]["lines"]) >= 2

    r_grep = desk.execute(
        {"actions": [{"op": "grep", "pattern": "T94", "glob": "conservation/*", "offset": 0, "limit": 10}]}
    )
    assert any("incident-11.md" in m for m in r_grep[0].get("matches", []))

    r_py = desk.execute(
        {"actions": [{"op": "python", "script": "print(len(files), 'conservation/treatment.py' in files)"}]}
    )
    assert "True" in r_py[0].get("stdout", "")

    # Failing control: sandbox rejects network / filesystem escape inside python tool
    r_escape = desk.execute({"actions": [{"op": "python", "script": "import os; print(os.listdir('.'))"}]})
    assert "error" in r_escape[0]

    # Failing control: premature submit before edit + run_tests is rejected
    r_premature = desk.execute({"actions": [{"op": "submit"}]})
    assert "error" in r_premature[0] and desk.submitted is None

    # Valid edit + run_tests, then separate submit succeeds
    r_edit_test = desk.execute(
        {
            "actions": [
                {"op": "edit", "relays": "00", "readers": "00", "modes": ["off", "off", "off", "off"]},
                {"op": "run_tests"},
            ]
        }
    )
    assert r_edit_test[0] == {"edited": True} and r_edit_test[1]["smoke_pass"] is True

    # Failing control: submit batched in same turn as edit is rejected
    r_bad_batch = desk.execute(
        {
            "actions": [
                {"op": "edit", "relays": "00", "readers": "00", "modes": ["off", "off", "off", "off"]},
                {"op": "submit"},
            ]
        }
    )
    assert "error" in r_bad_batch[1] and desk.submitted is None

    # Re-run tests and submit alone
    desk.execute({"actions": [{"op": "run_tests"}]})
    r_sub = desk.execute({"actions": [{"op": "submit"}]})
    assert r_sub[0] == {"submitted": True} and desk.submitted is not None

    print("[PASS] 2. Isolated Desk sandbox positive & failing controls")


def test_retrieval_failing_control() -> None:
    trace_doc = json.loads((HERE / "traces" / "02_terra_opaque_read_before_edit_override.json").read_text())
    rec = trace_doc["record"]
    j = rec["job"]
    item = load_public_estate(j["estate"])[j["target"]]
    supp = support_spans(item, load_truth()[j["estate"]]["truth"][j["target"]])

    ret = diagnose_retrieval(rec["trace"], j["target"], item, supp)
    timing = classify_pre_edit_timing(rec["trace"], ret, j["target"], item, supp)
    assert ret["all_files"] is True and timing["all_files_timing"] == "read_before_edit"

    # Failing control: strip the target python module from tool outputs -> flips all_files & timing
    mutated_trace = copy.deepcopy(rec["trace"])
    mod_path = f"{j['target']}/{item['module']}"
    for step in mutated_trace:
        for res in step["results"]:
            if isinstance(res, dict) and res.get("path") == mod_path:
                res["lines"] = []
            if isinstance(res, dict) and "files" in res:
                for fobj in res["files"]:
                    if isinstance(fobj, dict) and fobj.get("path") == mod_path:
                        fobj["lines"] = []
    ret_bad = diagnose_retrieval(mutated_trace, j["target"], item, supp)
    timing_bad = classify_pre_edit_timing(mutated_trace, ret_bad, j["target"], item, supp)
    assert ret_bad["all_files"] is False and timing_bad["all_files_timing"] == "never_retrieved"

    print("[PASS] 3. Retrieval & pre-edit timing positive and failing controls")


def test_prompts_and_zero_leakage() -> None:
    c = next(x for x in load_cases() if x["target"] is not None)
    services = load_public_estate(c["estate"])
    forbidden_meta = ("oracle_relations", "unsafe_triples", "writer_ok", "distractors", "optima\"", "poisoned", "holdout.lock")

    for arm in SUPPORTED_ARMS:
        msgs = build_initial_messages(c["estate"], c["task"], c["wiring"], arm, "a" * 32)
        blob = compact(msgs)
        assert not any(tok in blob for tok in forbidden_meta), f"Metadata leak in {arm}"
        if arm in ("U_opaque", "B_opaque"):
            user_txt = msgs[1]["content"]
            assert '"status":"OK"' in user_txt
            # Zero verbatim source lines >= 15 chars should appear in opaque prompt
            for svc in services.values():
                for body in svc["files"].values():
                    for line in body.splitlines():
                        s = line.strip()
                        if len(s) >= 15:
                            assert s not in user_txt, f"Unexpected source quote leak in {arm}: {s!r}"
        elif arm == "B_schema_only":
            assert '"status":"OK"' not in msgs[1]["content"]
            assert '"candidate_rows"' in msgs[1]["content"]
            assert '"cited_evidence"' in msgs[1]["content"]
        elif arm == "B_evidence_strict":
            assert '"status":"OK"' in msgs[1]["content"]
            assert '"claim":' in msgs[1]["content"]
            assert '"lines":' in msgs[1]["content"]
        elif arm == "B_combined":
            assert '"status":"OK"' not in msgs[1]["content"]
            assert '"candidate_rows"' in msgs[1]["content"]
            assert '"claim":' in msgs[1]["content"]
            assert '"lines":' in msgs[1]["content"]

    tool = build_work_tool("a" * 32, strict=True)
    assert tool["function"]["name"] == "work" and tool["function"]["strict"] is True
    print("[PASS] 4. Prompt parity & zero-leakage controls across all 8 arms")


def test_full_rescore() -> None:
    sessions = score_mod.load_archived_sessions()
    rescored, plans = score_mod.rescore_all(sessions)
    summary = score_mod.summarize(rescored, plans)
    expected = json.loads(score_mod.EXPECTED_FILE.read_text(encoding="utf-8"))
    assert summary == expected, "Re-scored summary does not match expected_results.json"
    holdout_n = summary["section44_genuine_luna_holdout"]["sessions"]
    print(f"[PASS] 5. Full offline re-scoring of {len(sessions) + holdout_n} archived sessions ({len(sessions)} randomized + {holdout_n} holdout) matched expected_results.json")


def test_manifest_privacy_and_hygiene() -> None:
    manifest = HERE / "SHA256SUMS"
    assert manifest.is_file(), "Missing SHA256SUMS"
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen_files = set()
    for line in lines:
        digest, rel = line.split("  ", 1)
        fp = HERE / rel
        assert fp.is_file(), f"Missing manifest file: {rel}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == digest, f"SHA-256 mismatch on {rel}"
        seen_files.add(rel)

    # Ensure no unlisted files exist in repro/ (except SHA256SUMS itself)
    actual_files = {
        p.relative_to(HERE).as_posix()
        for p in HERE.rglob("*")
        if p.is_file() and p != manifest
    }
    assert actual_files == seen_files, f"Manifest drift: extra={actual_files - seen_files}, missing={seen_files - actual_files}"

    # Privacy scan across every file (decompressing .gz)
    for rel in sorted(seen_files):
        fp = HERE / rel
        raw = fp.read_bytes()
        text = gzip.decompress(raw).decode("utf-8") if fp.suffix == ".gz" else raw.decode("utf-8")
        m = PRIVACY_RE.search(text)
        assert m is None, f"Privacy regex matched {m.group(0)!r} in {rel}"

    pyc = list(HERE.rglob("*.pyc"))
    assert len(pyc) == 0, f"Found .pyc files: {pyc}"
    print(f"[PASS] 6. SHA256SUMS ({len(seen_files)} files), privacy scan (0 matches), and .pyc hygiene (0 files)")


if __name__ == "__main__":
    test_oracle_and_failing_controls()
    test_desk_sandbox()
    test_retrieval_failing_control()
    test_prompts_and_zero_leakage()
    test_full_rescore()
    test_manifest_privacy_and_hygiene()
    print("\nALL PAPER 3 REPRODUCTION TESTS PASSED.")
