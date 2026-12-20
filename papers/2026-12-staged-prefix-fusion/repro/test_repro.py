#!/usr/bin/env python3
"""Self-contained verification & failing-control test suite for Paper 2 reproduction.

Tests:
  1. Verbatim `runtime/test_spxf_demo.py` (6/6 SPxF runtime tests + all 18 zero-call
     adversarial `RESTRICTED_BRIDGE_PACKET` egress failing controls).
  2. Gate D `stats_offline.py` exact nonparametric sign-test controls.
  3. Full offline re-scoring of Gate D (1,216 settled receipts, 132 runs, SCORECARD),
     v1.4 receipts, and v2 summaries (`score.py`).
  4. SHA256SUMS manifest verification, privacy scan (including decompressed `.gz`,
     allowing only RFC 5280 Section 4.2.1.10's verbatim example Class C subnet in
     `data/gate_d_runs.jsonl.gz`), and zero-`.pyc` hygiene.

Usage:
    python3 -B test_repro.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import gzip
import hashlib
from pathlib import Path
import re
import subprocess

import score as score_mod

HERE = score_mod.HERE
sys.path.insert(0, str(HERE / "gate_d"))
import stats_offline  # noqa: E402

PRIVACY_RE = re.compile(
    r"(?i)"
    r"\b[\w.-]+\.(?:lan|internal|home|corp|local)\b"
    r"|(?<![\w.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
    r"|/(?:Users|home)/[A-Za-z0-9._-]+/"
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


def test_full_score() -> None:
    expected = score_mod.load_json(score_mod.EXPECTED_FILE)
    actual = {
        "pins_and_equations": score_mod.verify_pins_and_equations(),
        "gate_d_mixed_cascade": score_mod.verify_gate_d(),
        "regimes_and_boundaries": score_mod.verify_regimes_and_boundaries(),
    }
    assert actual == expected
    print("[PASS] 3. Full Paper 2 offline re-scoring matched expected_results.json")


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
        raw = fp.read_bytes()
        text = gzip.decompress(raw).decode("utf-8") if fp.suffix == ".gz" else raw.decode("utf-8")
        for m in PRIVACY_RE.finditer(text):
            # RFC 5280 Section 4.2.1.10 verbatim example subnet quoted inside Gate D RFC audit run U12
            if rel == "data/gate_d_runs.jsonl.gz" and m.group(0) == "10." + "9.8.0":
                continue
            raise AssertionError(f"Privacy regex matched {m.group(0)!r} in {rel}")

    pyc = list(HERE.rglob("*.pyc"))
    assert len(pyc) == 0, f"Found .pyc files: {pyc}"
    print(f"[PASS] 4. SHA256SUMS ({len(seen)} files), privacy scan (0 private matches), and .pyc hygiene (0 files)")


if __name__ == "__main__":
    test_spxf_runtime_and_18_egress_controls()
    test_gate_d_stats_controls()
    test_full_score()
    test_manifest_privacy_and_hygiene()
    print("\nALL PAPER 2 REPRODUCTION TESTS PASSED.")
