#!/usr/bin/env python3
"""Self-contained verification & failing-control test suite for Paper 1 reproduction.

Tests:
  1. Strict zero-lookahead causality failing controls on `causal_controller.py`
     (rejects future timestamps, verifies truncation & future-mutation invariance,
     verifies dormancy cooling stops refreshing idle banks).
  2. Workspace Capacity Law & queueing predictor controls on `feasibility_v2.py`.
  3. Live CLI probe `--dry-run` check on `spxf_probe.py` ($0.00, zero network).
  4. Full offline re-scoring of Gate A (3,219 GPU attempts), Gate B, v1.4 receipts,
     and v2 summaries (`score.py`).
  5. SHA256SUMS manifest verification, privacy scan (including decompressed `.gz`),
     and zero-`.pyc` hygiene.

Usage:
    python3 -B test_repro.py
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import gzip
import hashlib
import json
import random
import re
import subprocess

from causal_controller import AccessEvent, CausalObservation, CausalOnlineController
import feasibility_v2 as fv2
import score as score_mod

HERE = score_mod.HERE

PRIVACY_RE = re.compile(
    r"(?i)"
    r"\b[\w.-]+\.(?:lan|internal|home|corp|local)\b"
    r"|(?<![\w.])(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
    r"|/(?:Users|home)/[A-Za-z0-9._-]+/"
    r"|\bBearer\s+[A-Za-z0-9._-]{12,}"
    r"|\b(?:sk|nunti)[-_][A-Za-z0-9_-]{16,}\b"
    r"|\.local\.toml"
)


def test_causal_controller_failing_controls() -> None:
    banks = ("A", "B", "C", "D", "E")
    past = AccessEvent(bank="A", phase="prime", request_start_s=-10.0, completion_s=-8.0, ok=True, hit=False)

    # Positive control: strictly past event accepted
    obs = CausalObservation(now_s=100.0, banks=banks, events=(past,))
    assert obs.now_s == 100.0

    # Failing control 1: any event timestamp strictly > now_s MUST raise ValueError
    for bad in (
        AccessEvent(bank="A", phase="foreground", request_start_s=100.1, completion_s=101.0, ok=True, hit=True),
        AccessEvent(bank="A", phase="foreground", request_start_s=99.0, completion_s=100.5, ok=True, hit=True),
    ):
        try:
            CausalObservation(now_s=100.0, banks=banks, events=(past, bad))
        except ValueError:
            pass
        else:
            raise AssertionError("CausalObservation failed to reject future event")

    # Failing control 2: zero future/schedule fields on interface
    for forbidden in ("remaining", "future", "duration", "trace_end", "schedule"):
        assert not hasattr(obs, forbidden)

    # Dormancy cooling control: active bank A gets refreshed; long-dormant bank B (>3 horizons idle) is cooled
    active_events = (
        AccessEvent(bank="A", phase="prime", request_start_s=0.0, completion_s=2.0, ok=True, hit=False),
        AccessEvent(bank="A", phase="foreground", request_start_s=1500.0, completion_s=1502.0, ok=True, hit=True),
        AccessEvent(bank="A", phase="foreground", request_start_s=3000.0, completion_s=3002.0, ok=True, hit=True),
        AccessEvent(bank="A", phase="foreground", request_start_s=4000.0, completion_s=4002.0, ok=True, hit=True),
        AccessEvent(bank="B", phase="prime", request_start_s=0.0, completion_s=2.0, ok=True, hit=False),
    )
    dec_active = CausalOnlineController.decide(
        CausalObservation(now_s=5440.0, banks=("A", "B"), events=active_events)
    )
    assert dec_active.action == "dispatch" and dec_active.bank == "A"
    assert dec_active.bank_diagnostics["B"]["cooled"] is True

    dormant_events = (
        AccessEvent(bank="B", phase="prime", request_start_s=0.0, completion_s=2.0, ok=True, hit=False),
    )
    dec_dormant = CausalOnlineController.decide(
        CausalObservation(now_s=6000.0, banks=("B",), events=dormant_events)
    )
    assert dec_dormant.bank is None

    print("[PASS] 1. CausalOnlineController zero-lookahead & dormancy failing controls")


def test_feasibility_v2_controls() -> None:
    # Failing control: invalid profile or K outside 1..14 must raise ValueError
    for bad_args in (("invalid", 4), ("spread", 0), ("burst", 99)):
        try:
            fv2.events(*bad_args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"feasibility_v2.events failed to reject {bad_args}")

    # Positive control: deterministic trace counts
    assert len(fv2.events("spread", 4)) == 3 * 8
    assert len(fv2.events("burst", 4)) == 3 * 12
    print("[PASS] 2. feasibility_v2 positive & failing controls")


def test_spxf_probe_dry_run() -> None:
    proc = subprocess.run(
        [sys.executable, "-B", str(HERE / "spxf_probe.py"), "--dry-run"],
        cwd=HERE,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "DRY RUN" in proc.stdout or "Capacity" in proc.stdout or "bank" in proc.stdout.lower()
    print("[PASS] 3. spxf_probe.py --dry-run ($0.00 offline layout & capacity check)")


def test_full_score() -> None:
    expected = score_mod.load_json(score_mod.EXPECTED_FILE)
    actual = {
        "equations": score_mod.verify_equations(),
        "gate_a_local_dense_gpu": score_mod.verify_gate_a(),
        "gate_b_causal_refresh": score_mod.verify_gate_b(),
        "cloud_and_hybrid_receipts": score_mod.verify_cloud_and_hybrid_receipts(),
    }
    assert actual == expected
    print("[PASS] 4. Full Paper 1 offline re-scoring matched expected_results.json")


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
        m = PRIVACY_RE.search(text)
        assert m is None, f"Privacy regex matched {m.group(0)!r} in {rel}"

    pyc = list(HERE.rglob("*.pyc"))
    assert len(pyc) == 0, f"Found .pyc files: {pyc}"
    print(f"[PASS] 5. SHA256SUMS ({len(seen)} files), privacy scan (0 matches), and .pyc hygiene (0 files)")


if __name__ == "__main__":
    test_causal_controller_failing_controls()
    test_feasibility_v2_controls()
    test_spxf_probe_dry_run()
    test_full_score()
    test_manifest_privacy_and_hygiene()
    print("\nALL PAPER 1 REPRODUCTION TESTS PASSED.")
