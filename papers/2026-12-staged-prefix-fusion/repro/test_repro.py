#!/usr/bin/env python3
"""Self-contained verification & failing-control test suite for Staged Prefix Fusion (`SPxF`).

Tests:
  1. Verbatim `runtime/test_spxf_demo.py` (6/6 SPxF runtime tests + all 18 zero-call
     adversarial `RESTRICTED_BRIDGE_PACKET` egress failing controls).
  2. Gate D `stats_offline.py` exact nonparametric sign-test positive & null controls.
  3. Full offline raw-record re-scoring of Gate D (bundled 19-bank 2.75M-token RFC corpus,
     all 24 Stratum L/S ground truths, 1,216 settled receipts, 132 runs, 84/84 Stage-5
     `reopen()`, 424 x 3 blind judge verdicts, full `SCORECARD.json` rebuild cross-check),
     plus v1.4 receipts and v2 summaries (`score.py`).
  4. Failing controls proving `score.py` genuinely re-grades raw records (mutating a raw
     prediction or Stage-5 artifact triggers immediate rejection).
  5. Self-contained `replay.py --dry-run` end-to-end verification ($0.00).
  6. `SHA256SUMS` manifest verification, privacy scan (including decompressed `.gz` and
     bundled corpus archive metadata + pinned IETF RFC checks), and zero-`.pyc` hygiene.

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
import subprocess
import tarfile

import score as score_mod

HERE = score_mod.HERE
sys.path.insert(0, str(HERE / "gate_d"))
import stats_offline  # noqa: E402
from corpus_gate_d import PinnedRFCEstate  # noqa: E402

PRIVACY_RE = re.compile(
    r"(?i)"
    r"\b[\w.-]+\.(?:lan|internal|home|corp|local)\b"
    r"|(?<![\w.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
    r"|/(?:Users|home)/[A-Za-z0-9._-]+/"
    r"|\bBearer\s+[A-Za-z0-9._-]{12,}"
    r"|\b(?:sk|nunti)[-_][A-Za-z0-9_-]{16,}\b"
    r"|\.local\.toml"
)

# Public IETF RFC texts legitimately contain example RFC1918 subnets (10.x, 192.168.x) and .local
# mDNS names, so on pinned verbatim IETF RFC files we enforce strict secret/path/credential absence.
RFC_SECRET_RE = re.compile(
    r"(?i)"
    r"/(?:Users|home)/[A-Za-z0-9._-]+/"
    r"|\bBearer\s+[A-Za-z0-9._-]{12,}"
    r"|\b(?:sk|nunti)[-_][A-Za-z0-9_-]{16,}\b"
    r"|\.local\.toml"
)


def test_spxf_runtime_and_18_egress_controls() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(HERE / "runtime" / "test_spxf_demo.py")],
        cwd=HERE / "runtime",
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"test_spxf_demo.py failed:\n{proc.stdout}\n{proc.stderr}"
    print("[PASS] 1. runtime/test_spxf_demo.py (6/6 runtime invariants + 18 zero-call egress failing controls)")


def test_gate_d_stats_controls() -> None:
    # Exact sign test positive control: 18/18 negative diffs -> p = 2 / 2^18 = 7.6293945e-6
    res = stats_offline.exact_sign_test_two_sided([-1.0] * 18)
    assert res["neg"] == 18 and res["pos"] == 0 and abs(res["p_two_sided"] - 7.63e-6) < 1e-7
    # Exact sign test null control: balanced 9/9 -> p = 1.0
    res_null = stats_offline.exact_sign_test_two_sided([-1.0] * 9 + [1.0] * 9)
    assert res_null["p_two_sided"] == 1.0
    print("[PASS] 2. Gate D stats_offline positive & null controls")


def test_full_score_and_tamper_failing_controls() -> None:
    estate = PinnedRFCEstate(verify_hashes=True)
    settled, runs, blind_data = score_mod.load_gate_d_raw_inputs()

    expected = score_mod.load_json(score_mod.EXPECTED_FILE)
    actual = {
        "pins_and_equations": score_mod.verify_pins_and_equations(),
        "gate_d_mixed_cascade": score_mod.verify_gate_d(
            estate=estate, settled=settled, runs=runs, blind_data=blind_data
        ),
        "regimes_and_boundaries": score_mod.verify_regimes_and_boundaries(),
    }
    assert actual == expected
    print("[PASS] 3. Full raw-record re-scoring rebuilt SCORECARD.json and matched expected_results.json")

    # Failing control A: mutating a raw Python_Search_Terra Stratum A prediction must change pooled F1
    # and fail the SCORECARD cross-check (proving score.py genuinely re-scores raw runs, not constants).
    tampered_runs = copy.deepcopy(runs)
    for r in tampered_runs:
        if r["system"] == "Python_Search_Terra" and r.get("sections_kept"):
            r["sections_kept"] = r["sections_kept"][:-1]
            break
    tampered_summary = score_mod.verify_gate_d(
        estate=estate,
        settled=settled,
        runs=tampered_runs,
        blind_data=blind_data,
        cross_check_scorecard=False,
    )
    assert (
        tampered_summary["pooled_n18_micro_counts"]["Python_Search_Terra"]
        != actual["gate_d_mixed_cascade"]["pooled_n18_micro_counts"]["Python_Search_Terra"]
    ), "Tampered raw prediction failed to alter recomputed pooled Micro-F1 counts!"

    # Failing control B: mutating a Stage-5 artifact answer must fail cryptographic reopen().
    tampered_artifact_runs = copy.deepcopy(runs)
    for r in tampered_artifact_runs:
        if r["system"] == "Unified_SPxF_5Stage" and r.get("artifact") and r.get("answer"):
            r["artifact"]["answer"] = "TAMPERED_VALUE"
            break
    caught_reopen = False
    try:
        score_mod.verify_gate_d(
            estate=estate,
            settled=settled,
            runs=tampered_artifact_runs,
            blind_data=blind_data,
            cross_check_scorecard=False,
        )
    except ValueError:
        caught_reopen = True
    assert caught_reopen, "Tampered Stage-5 artifact failed to trigger reopen() rejection!"

    # Failing control C: flipping a blind judge verdict in gate_d_blind_adjudication must fail majority rule check.
    tampered_blind = copy.deepcopy(blind_data)
    tampered_blind["ledger"][0]["panel"] = not tampered_blind["ledger"][0]["panel"]
    caught_blind = False
    try:
        score_mod.verify_gate_d(
            estate=estate,
            settled=settled,
            runs=runs,
            blind_data=tampered_blind,
            cross_check_scorecard=False,
        )
    except ValueError:
        caught_blind = True
    assert caught_blind, "Tampered blind judge panel verdict failed to trigger verification error!"
    print("[PASS] 4. Raw-record tamper failing controls (prediction, Stage-5 artifact, blind panel verdict)")


def test_replay_dry_run() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(HERE / "replay.py"), "--dry-run"],
        cwd=HERE,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"replay.py --dry-run failed:\n{proc.stdout}\n{proc.stderr}"
    assert "03521c19e2254e550bbd0bd6d42d634064c3a1e4515626322832590035cf4c74" in proc.stdout
    print("[PASS] 5. replay.py --dry-run loaded bundled 19-bank corpus & Stage 1 index ($0.00)")


def test_manifest_privacy_and_hygiene() -> None:
    manifest = HERE / "SHA256SUMS"
    assert manifest.is_file(), "Missing SHA256SUMS"
    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen = set()
    for line in lines:
        digest, rel = line.split("  ", 1)
        fp = HERE / rel
        assert fp.is_file(), f"Missing file: {rel}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == digest, f"SHA-256 mismatch: {rel}"
        seen.add(rel)

    actual = {p.relative_to(HERE).as_posix() for p in HERE.rglob("*") if p.is_file() and p != manifest}
    assert actual == seen, f"Manifest drift: extra={actual - seen}, missing={seen - actual}"

    for rel in sorted(seen):
        fp = HERE / rel
        if rel == "data/gate_d_rfc_corpus.tar.gz":
            with tarfile.open(fp, "r:gz") as tf:
                inv = json.loads(tf.extractfile("inventory.json").read().decode("utf-8"))
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    data = tf.extractfile(member).read()
                    text = data.decode("utf-8")
                    if member.name.startswith("src/"):
                        fn = Path(member.name).name
                        assert hashlib.sha256(data).hexdigest() == inv["files"][fn]["sha256"]
                        m = RFC_SECRET_RE.search(text)
                        if m:
                            raise AssertionError(f"Secret regex matched {m.group(0)!r} in {rel}:{member.name}")
                    else:
                        for m in PRIVACY_RE.finditer(text):
                            raise AssertionError(f"Privacy regex matched {m.group(0)!r} in {rel}:{member.name}")
            continue

        raw = fp.read_bytes()
        text = gzip.decompress(raw).decode("utf-8") if fp.suffix == ".gz" else raw.decode("utf-8")
        for m in PRIVACY_RE.finditer(text):
            # RFC 5280 Section 4.2.1.10 verbatim example subnet quoted inside Gate D RFC audit run U12
            if rel == "data/gate_d_runs.jsonl.gz" and m.group(0) == "10." + "9.8.0":
                continue
            raise AssertionError(f"Privacy regex matched {m.group(0)!r} in {rel}")

    pyc = list(HERE.rglob("*.pyc"))
    assert len(pyc) == 0, f"Found .pyc files: {pyc}"
    print(f"[PASS] 6. SHA256SUMS ({len(seen)} files), privacy scan (0 private matches), and .pyc hygiene (0 files)")


if __name__ == "__main__":
    test_spxf_runtime_and_18_egress_controls()
    test_gate_d_stats_controls()
    test_full_score_and_tamper_failing_controls()
    test_replay_dry_run()
    test_manifest_privacy_and_hygiene()
    print("\nALL STAGED PREFIX FUSION REPRODUCTION TESTS PASSED.")
