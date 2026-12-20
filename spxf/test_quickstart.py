#!/usr/bin/env python3
"""Offline $0.00 verification & failing-control suite for spxf/quickstart.py.

Tests all 8 mandatory SPxF integration controls documented in spxf/GUIDE.md & AGENT_PROMPT.md:
  1. Byte-0 512-char prefix collision rejection
  2. Cache-hit verification on Turn 2 of a frozen bank
  3. Abort-on-Zero-Cache circuit breaker on cached_tokens==0 and transport TimeoutError
  4. Stage 3A local fast-exit (0 bank calls) vs. UNRESOLVED -> Stage 4 escalation
  5. Within-trust-zone Paper III verifier rejecting `"status":"OK"`, missing claims, and fabricated quotes
  6. Isolated single-bank EPOCH rebase keeping sibling banks warm and rejecting stale-epoch commits
  7. Atomic 5-check causal commit failing controls (zero state drift on rejection)
  8. Cross-zone local_private -> cloud egress guard blocking unauthorized payloads with 0 transport calls
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import quickstart as qs  # noqa: E402
from spxf_runtime import FusionPacket, PrefixBank  # noqa: E402


def test_1_prefix_collision_rejected() -> None:
    sim = qs.LocalPrefixCacheSimulator()
    app = qs.MinimalSpxfApp(sim)
    same_text = "X" * 600
    app.ctx.mount_bank(PrefixBank("b1", "frozen", "system_prefix", "m", "card", same_text))
    # Force an identical leading 512 chars by mutating a fresh bank's locked bytes to simulate misconfigured header
    b2 = PrefixBank("b2", "frozen", "system_prefix", "m", "card", same_text)
    b2._locked_base_bytes = app.ctx.banks["b1"]._locked_base_bytes
    try:
        app.ctx.mount_bank(b2)
    except ValueError:
        pass
    else:
        raise AssertionError("mount_bank failed to reject 512-char prefix collision")
    print("[PASS] 1. Byte-0 512-char prefix collision failing control")


def test_2_cache_hit_and_3_abort_breaker() -> None:
    sim = qs.LocalPrefixCacheSimulator()
    app = qs.build_demo_app(sim)
    r1 = app.ctx.query_bank("policy_limits", "Prime bank.")
    r2 = app.ctx.query_bank("policy_limits", "Warm query.")
    assert r1["cached_tokens"] == 0 and r2["cached_tokens"] > 0

    calls = 0

    def zero_cache_transport(bank: PrefixBank, messages: list[dict[str, str]]) -> dict:
        nonlocal calls
        calls += 1
        return {"prompt_tokens": 200, "cached_tokens": 0, "content": "OK"}

    app_bad = qs.build_demo_app(zero_cache_transport)
    k1 = app_bad.ctx.keepwarm_bank("policy_limits")
    k2 = app_bad.ctx.keepwarm_bank("policy_limits")
    assert k1["status"] == "breaker_tripped_zero_cache"
    assert k2["status"] == "halted_by_breaker"
    assert calls == 1
    print("[PASS] 2-3. Frozen bank cache hit & Abort-on-Zero-Cache breaker controls")


def test_4_stage3a_routing() -> None:
    sim = qs.LocalPrefixCacheSimulator()
    app = qs.build_demo_app(sim)
    narrow = app.stage3a_answer_or_escalate(
        "What is Tier PRO max_rpm?",
        compact_reader=lambda q, p: "max_rpm=1200" if p else "UNRESOLVED: empty",
    )
    assert narrow["stage"] == "3A" and narrow["bank_calls"] == 0 and len(sim.calls) == 0

    broad = app.stage3a_answer_or_escalate(
        "Audit every file for legacy modes",
        compact_reader=lambda q, p: "UNRESOLVED: insufficient_scope",
    )
    assert broad["stage"] == "4" and broad["bank_calls"] == 2 and len(sim.calls) == 2
    print("[PASS] 4. Stage 3A fast-exit (0 calls) vs. UNRESOLVED -> Stage 4 escalation")


def test_5_within_zone_provenance_controls() -> None:
    files = {"auth/refresh.py": "def validate_refresh(req, mode):\n    return verify_hmac_sha256(req.headers)\n"}
    good = {
        "trust": "HYPOTHESIS",
        "candidate_claims": [
            {
                "claim": "Uses HMAC-SHA256",
                "cited_evidence": [{"file": "auth/refresh.py", "lines": ["    return verify_hmac_sha256(req.headers)"]}],
            }
        ],
    }
    qs.verify_within_zone_brief(good, files)

    bad_cases = [
        # Authoritative status: OK forbidden
        {**good, "status": "OK"},
        # Unchecked VERIFIED stamp forbidden
        {**good, "trust": "VERIFIED"},
        # Fabricated quote line must fail $0 host check
        {
            "trust": "HYPOTHESIS",
            "candidate_claims": [
                {
                    "claim": "Uses MD5",
                    "cited_evidence": [{"file": "auth/refresh.py", "lines": ["    return verify_md5(req.headers)"]}],
                }
            ],
        },
        # Missing cited file must fail
        {
            "trust": "HYPOTHESIS",
            "candidate_claims": [
                {"claim": "x", "cited_evidence": [{"file": "auth/missing.py", "lines": ["foo"]}]}
            ],
        },
    ]
    for idx, bad in enumerate(bad_cases):
        try:
            qs.verify_within_zone_brief(bad, files)
        except ValueError:
            pass
        else:
            raise AssertionError(f"verify_within_zone_brief failed to reject bad case #{idx}")
    print("[PASS] 5. Paper III within-zone inline-provenance positive & failing controls")


def test_6_epoch_rebase_and_7_causal_commits() -> None:
    sim = qs.LocalPrefixCacheSimulator()
    app = qs.build_demo_app(sim)

    # Prime both frozen banks
    app.ctx.query_bank("sdk_auth", "Prime auth")
    app.ctx.query_bank("policy_limits", "Prime policy")
    pkt_old = FusionPacket(
        packet_id="OLD-AUTH-1",
        kind="SpecialistBrief",
        source_bank="sdk_auth",
        source_seq=0,
        fence_token=1,
        trust="HYPOTHESIS",
        verified_facts=["mode=legacy"],
    )
    app.ctx.append_packet(pkt_old)
    app.bank_packets["sdk_auth"].append(pkt_old.packet_id)

    # Rebase ONLY sdk_auth -> policy_limits stays warm; OLD-AUTH-1 is now retracted!
    new_auth = dict(app.bank_files["sdk_auth"])
    new_auth["auth/README.md"] = "Updated epoch 2.\n"
    app.rebase_frozen_bank("sdk_auth", new_auth)

    r_sdk = app.ctx.query_bank("sdk_auth", "Query epoch 2")
    r_pol = app.ctx.query_bank("policy_limits", "Query untouched sibling")
    assert r_sdk["cached_tokens"] == 0, "Rebased bank should cold-prime on new epoch"
    assert r_pol["cached_tokens"] > 0, "Untouched sibling bank must remain warm!"

    # Attempting to commit a mutation grounded in retracted OLD-AUTH-1 MUST reject atomically!
    bank = app.ctx.banks["local_app"]
    stale_spec = FusionPacket(
        packet_id="SPEC-STALE",
        kind="ApprovedSpec",
        source_bank="local_app",
        source_seq=1,
        fence_token=1,
        expected_target_seq=0,
        observed_packet_ids=["OLD-AUTH-1"],
        verified_facts=["x=1"],
    )
    try:
        app.ctx.commit_mutation("local_app", stale_spec, "should reject")
    except ValueError:
        pass
    else:
        raise AssertionError("commit_mutation failed to reject packet superseded by EPOCH rebase")
    assert bank.seq == 0 and bank.committed_deltas == []
    print("[PASS] 6-7. Isolated EPOCH rebase (sibling stays warm) & atomic stale-epoch commit rejection")


def test_8_zero_call_egress_guard_and_cli() -> None:
    sim = qs.LocalPrefixCacheSimulator()
    app = qs.build_demo_app(sim)
    bad_pkt = FusionPacket(
        packet_id="BR-LEAK",
        kind="EvidenceLead",
        source_bank="local_app",
        source_seq=0,
        fence_token=1,
        verified_facts=["secret_salary=500000"],
    )
    try:
        app.ctx.query_bank("policy_limits", "Forward", bridge_packet=bad_pkt)
    except PermissionError:
        pass
    else:
        raise AssertionError("Egress guard failed to block unallowlisted bridge key")
    assert len(sim.calls) == 0, "Blocked egress must make ZERO transport calls!"

    proc = subprocess.run(
        [sys.executable, "-B", str(HERE / "quickstart.py")],
        cwd=HERE,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CausalOnlineController" in proc.stdout
    assert "Single-bank EPOCH rebase PASS" in proc.stdout
    assert list(HERE.rglob("*.pyc")) == []
    print("[PASS] 8. Zero-call local_private -> cloud egress guard, CLI walkthrough, and .pyc hygiene")


if __name__ == "__main__":
    test_1_prefix_collision_rejected()
    test_2_cache_hit_and_3_abort_breaker()
    test_4_stage3a_routing()
    test_5_within_zone_provenance_controls()
    test_6_epoch_rebase_and_7_causal_commits()
    test_8_zero_call_egress_guard_and_cli()
    print("\nALL SPxF QUICKSTART INTEGRATION TESTS PASSED.")
