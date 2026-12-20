#!/usr/bin/env python3
"""Offline unit & adversarial failing-control tests for spxf_demo/spxf_runtime.py ($0).

Verifies all core single-process SPxF invariants including every adversarial
attack vector raised during independent technical audit:
  1. Distinct 512-char leading prefix divergence (including framed system prompts) and provider boundary adapters
  2. Atomic single-writer CAS, nondecreasing fence_token, and unchanged-state checks on
     rejected invalid packet kind, malformed metadata types, non-int/bool CAS (`False`),
     nonexistent/self-cycle receipt references (`RCPT-0001`), RCPT-0001 ID collision,
     re-superseding already-retracted deps, and prospective transitive self-staleness
  3. Persistent retraction tracking without superseder self-staleness + causal topological sort
  4. Mutable-Tail Checkpoint-and-Reset preserving locked Turn-1 base warmth
  5. Abort-on-Zero-Cache breaker halting on BOTH cached_tokens==0 AND transport TimeoutError
  6. Transport-enforced restricted outbound egress guard blocking ALL 18 adversarial
     bypass vectors (including unallowlisted keys, free-form canonical_entities /
     next_or_falsify / absences_or_conflicts, malformed/trailing-newline packet_id,
     multiline string source_seq, unrecognized source_bank, schema downgrade attempt,
     aggregate >1,536B payload, and BOTH FUSION_PACKET & RESTRICTED_BRIDGE_PACKET
     smuggled via plain `query`) with ZERO transport calls
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spxf_runtime import FusionPacket, PrefixBank, StagedContextSet


class MockPrefixTransport:
    """Simulates provider prefix caching keyed by exact leading system/user message bytes."""

    def __init__(self, fail_zero_cache_bank: str | None = None, raise_timeout_bank: str | None = None) -> None:
        self.seen_bases: set[str] = set()
        self.fail_zero_cache_bank = fail_zero_cache_bank
        self.raise_timeout_bank = raise_timeout_bank
        self.calls: list[dict] = []

    def __call__(self, bank: PrefixBank, messages: list[dict[str, str]]) -> dict:
        if bank.bank_id == self.raise_timeout_bank:
            self.calls.append({"bank": bank.bank_id, "error": "timeout"})
            raise TimeoutError(f"Simulated upstream timeout on {bank.bank_id}")
        base_sig = messages[0]["content"] if bank.provider_layout == "system_prefix" else messages[1]["content"]
        was_warm = base_sig in self.seen_bases
        self.seen_bases.add(base_sig)
        pt = max(100, len(base_sig) // 4)
        ct = 0 if (bank.bank_id == self.fail_zero_cache_bank or not was_warm) else pt - 20
        self.calls.append({"bank": bank.bank_id, "model": bank.model, "layout": bank.provider_layout, "cached": ct, "query": messages[-1]["content"]})
        return {"prompt_tokens": pt, "cached_tokens": ct, "content": f"STATUS: PACKET\nSOURCE_BANK: {bank.bank_id}"}


class TestSpxfRuntime(unittest.TestCase):
    def setUp(self) -> None:
        self.mock = MockPrefixTransport()
        self.ctx = StagedContextSet(self.mock, strict_local_egress=True)
        self.ctx.mount_bank(
            PrefixBank("local_exec", "mutable-tail", "multi_turn", "qwen3.6-35b-a3b-fp8", "Local codebase", "def main(): pass\n" * 80, trust_zone="local_private")
        )
        self.ctx.mount_bank(
            PrefixBank("openai_policy", "frozen", "system_prefix", "openai/gpt-6-luna", "Policy rules", "POLICY_RULE_1=500\n" * 80, trust_zone="cloud")
        )
        self.ctx.mount_bank(
            PrefixBank("subq_sdk", "frozen", "multi_turn", "subq-savant-1.4", "SDK docs", "SDK_CONST=FRAME_512\n" * 80, trust_zone="cloud")
        )

    def test_byte_0_divergence_and_layouts(self) -> None:
        m_oai = self.ctx.banks["openai_policy"].build_messages("Check policy")
        m_subq = self.ctx.banks["subq_sdk"].build_messages("Check SDK")
        self.assertEqual(len(m_oai), 2)
        self.assertEqual(len(m_subq), 4)
        # Even framed system prompts diverge at byte 0!
        self.assertTrue(m_oai[0]["content"].startswith("[SPXF_BANK=openai_policy EPOCH=1]"))
        self.assertTrue(m_subq[0]["content"].startswith("[SPXF_BANK=subq_sdk EPOCH=1]"))

    def test_atomic_cas_nondecreasing_fence_and_stale_dependency_rejection(self) -> None:
        bank = self.ctx.banks["local_exec"]

        # 1. Invalid packet kind with valid CAS MUST leave bank seq, fence, deltas, and event_log UNCHANGED
        bad_kind = FusionPacket("PKT-BAD-KIND", "CorruptKind", "local_exec", 1, fence_token=5, expected_target_seq=0)
        with self.assertRaises(ValueError):
            self.ctx.commit_mutation("local_exec", bad_kind, "must not apply")
        self.assertEqual(bank.seq, 0)
        self.assertEqual(bank.fence_token, 1)
        self.assertEqual(bank.committed_deltas, [])
        self.assertEqual(len(self.ctx.event_log), 0)

        # 2. Stale expected_target_seq & frozen bank rejected with unchanged state
        stale = FusionPacket("PKT-STALE", "ApprovedSpec", "local_exec", 1, fence_token=1, expected_target_seq=99)
        with self.assertRaises(ValueError):
            self.ctx.commit_mutation("local_exec", stale, "should reject")
        self.assertEqual(bank.seq, 0)

        frozen_try = FusionPacket("PKT-FRZ", "ApprovedSpec", "local_exec", 1, fence_token=1, expected_target_seq=0)
        with self.assertRaises(PermissionError):
            self.ctx.commit_mutation("openai_policy", frozen_try, "cannot mutate frozen")

        # 3. Nondecreasing fence: advance to 9 -> receipt records 9; equal fence 9 accepted; regressed fence 1 rejected
        p1 = FusionPacket("PKT-F9", "ApprovedSpec", "local_exec", 1, fence_token=9, expected_target_seq=0, verified_facts=["TARGET_GAIN_DB=-12"])
        r1 = self.ctx.commit_mutation("local_exec", p1, "TARGET_GAIN_DB=-12")
        self.assertEqual(r1.fence_token, 9)
        self.assertEqual(bank.fence_token, 9)

        regressed = FusionPacket("PKT-F1", "ApprovedSpec", "local_exec", 2, fence_token=1, expected_target_seq=1, verified_facts=["TARGET_GAIN_DB=-3"])
        with self.assertRaises(ValueError):
            self.ctx.commit_mutation("local_exec", regressed, "stale fence must fail")
        self.assertEqual(bank.seq, 1)
        self.assertEqual(len(bank.committed_deltas), 1)

        # 4. Supersede r1 cleanly at equal fence 9, then verify a subsequent mutation depending on retracted r1 is REJECTED atomically
        p2 = FusionPacket("PKT-F9-SUP", "ApprovedSpec", "local_exec", 2, fence_token=9, expected_target_seq=1, observed_packet_ids=[r1.packet_id], supersedes=[r1.packet_id], verified_facts=["TARGET_GAIN_DB=-6"])
        r2 = self.ctx.commit_mutation("local_exec", p2, "TARGET_GAIN_DB=-6")
        self.assertEqual(bank.seq, 2)
        self.assertNotIn(p2.packet_id, self.ctx.stale_packets)
        self.assertNotIn(r2.packet_id, self.ctx.stale_packets)

        seq_before = bank.seq
        deltas_before = list(bank.committed_deltas)
        log_before = len(self.ctx.event_log)
        stale_dep = FusionPacket("PKT-STALE-DEP", "ApprovedSpec", "local_exec", 3, fence_token=9, expected_target_seq=2, observed_packet_ids=[r1.packet_id], verified_facts=["TARGET_GAIN_DB=-9"])
        with self.assertRaises(ValueError):
            self.ctx.commit_mutation("local_exec", stale_dep, "must not commit causally stale write")
        self.assertEqual(bank.seq, seq_before)
        self.assertEqual(bank.committed_deltas, deltas_before)
        self.assertEqual(len(self.ctx.event_log), log_before)

        # 5. Astra B9 counterexample #1: already-retracted dep repeated in supersedes MUST reject atomically
        re_sup = FusionPacket("PKT-RESUP", "ApprovedSpec", "local_exec", 3, fence_token=9, expected_target_seq=2, observed_packet_ids=[r1.packet_id], supersedes=[r1.packet_id], verified_facts=["TARGET_GAIN_DB=-9"])
        with self.assertRaises(ValueError):
            self.ctx.commit_mutation("local_exec", re_sup, "must not bypass via re-supersede")
        self.assertEqual(bank.seq, seq_before)
        self.assertEqual(len(self.ctx.event_log), log_before)

        # 6. Astra B9 counterexample #2: prospective transitive self-staleness MUST reject BEFORE commit
        # Add fresh intermediate PKT-MID depending on active r2, then attempt spec observing PKT-MID while superseding r2!
        mid = FusionPacket("PKT-MID", "SpecialistBrief", "subq_sdk", 1, fence_token=9, observed_packet_ids=[r2.packet_id], verified_facts=["derived=1"])
        self.ctx.append_packet(mid)
        log_before2 = len(self.ctx.event_log)
        self_stale = FusionPacket("PKT-SELF-STALE", "ApprovedSpec", "local_exec", 3, fence_token=9, expected_target_seq=2, observed_packet_ids=["PKT-MID"], supersedes=[r2.packet_id], verified_facts=["x=1"])
        with self.assertRaises(ValueError):
            self.ctx.commit_mutation("local_exec", self_stale, "must not commit self-invalidating spec")
        self.assertEqual(bank.seq, seq_before)
        self.assertEqual(len(self.ctx.event_log), log_before2)
        self.assertNotIn("PKT-SELF-STALE", self.ctx.stale_packets)

        # 7. Astra B9 counterexample #3: malformed supersedes metadata type MUST reject BEFORE mutating state/log
        bad_sup_type = FusionPacket("PKT-BAD-SUP", "ApprovedSpec", "local_exec", 3, fence_token=9, expected_target_seq=2, supersedes="not-a-list")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            self.ctx.commit_mutation("local_exec", bad_sup_type, "must not partially commit")
        self.assertEqual(bank.seq, seq_before)
        self.assertEqual(len(self.ctx.event_log), log_before2)

        # 8. Astra B9 counterexample #4: spec named RCPT-0001 MUST NOT collide with generated receipt ID
        ctx_rcpt = StagedContextSet(self.mock, strict_local_egress=True)
        ctx_rcpt.mount_bank(PrefixBank("local_exec", "mutable-tail", "multi_turn", "qwen3.6-35b-a3b-fp8", "Local", "x\n" * 80, trust_zone="local_private"))
        spec_rcpt_name = FusionPacket("RCPT-0001", "ApprovedSpec", "local_exec", 1, fence_token=1, expected_target_seq=0, verified_facts=["a=1"])
        rcpt_gen = ctx_rcpt.commit_mutation("local_exec", spec_rcpt_name, "non-colliding receipt")
        self.assertNotEqual(rcpt_gen.packet_id, "RCPT-0001")
        self.assertEqual(len({p.packet_id for p in ctx_rcpt.event_log}), 2)

        # 9. Astra v1.3 B3 counterexamples on a fresh bank: nonexistent supersedes=["RCPT-0001"],
        #    self-cycle observed_packet_ids=["RCPT-0001"], and bool expected_target_seq=False MUST reject atomically!
        ctx_fresh = StagedContextSet(self.mock, strict_local_egress=True)
        fresh_bank = PrefixBank("local_exec", "mutable-tail", "multi_turn", "qwen3.6-35b-a3b-fp8", "Local", "y\n" * 80, trust_zone="local_private")
        ctx_fresh.mount_bank(fresh_bank)
        for bad_spec in [
            FusionPacket("PKT-SUP-RCPT", "ApprovedSpec", "local_exec", 1, fence_token=1, expected_target_seq=0, supersedes=["RCPT-0001"], verified_facts=["a=1"]),
            FusionPacket("PKT-OBS-RCPT", "ApprovedSpec", "local_exec", 1, fence_token=1, expected_target_seq=0, observed_packet_ids=["RCPT-0001"], verified_facts=["a=1"]),
            FusionPacket("PKT-BOOL-CAS", "ApprovedSpec", "local_exec", 1, fence_token=1, expected_target_seq=False, verified_facts=["a=1"]),  # type: ignore[arg-type]
        ]:
            with self.assertRaises(ValueError, msg=f"Failed to reject {bad_spec.packet_id}"):
                ctx_fresh.commit_mutation("local_exec", bad_spec, "must reject")
            self.assertEqual(fresh_bank.seq, 0)
            self.assertEqual(len(ctx_fresh.event_log), 0)
            self.assertEqual(len(ctx_fresh.retracted_packets), 0)

    def test_persistent_retraction_and_causal_topological_projection(self) -> None:
        p1 = FusionPacket("PKT-0001", "ApprovedSpec", "local_exec", 1, fence_token=1, expected_target_seq=0, verified_facts=["TARGET_GAIN_DB=-12"])
        r1 = self.ctx.commit_mutation("local_exec", p1, "TARGET_GAIN_DB=-12")

        p2 = FusionPacket("PKT-0002", "ApprovedSpec", "local_exec", 2, fence_token=1, expected_target_seq=1, observed_packet_ids=[r1.packet_id], supersedes=[r1.packet_id], verified_facts=["TARGET_GAIN_DB=-6"])
        r2 = self.ctx.commit_mutation("local_exec", p2, "TARGET_GAIN_DB=-6")
        self.assertNotIn(p2.packet_id, self.ctx.stale_packets)
        self.assertNotIn(r2.packet_id, self.ctx.stale_packets)

        # Late-arriving non-mutating observation referencing already-superseded r1 MUST be flagged STALE
        late = FusionPacket("PKT-LATE", "SpecialistBrief", "subq_sdk", 0, fence_token=1, observed_packet_ids=[r1.packet_id], verified_facts=["Derived from -12"])
        self.ctx.append_packet(late)
        self.assertIn("PKT-LATE", self.ctx.stale_packets)

        # Out-of-order causal insertion projects parent before child
        child = FusionPacket("PKT-CHILD", "EvidenceLead", "subq_sdk", 1, fence_token=1, observed_packet_ids=["PKT-PARENT"], verified_facts=["child_fact=1"])
        parent = FusionPacket("PKT-PARENT", "EvidenceLead", "openai_policy", 1, fence_token=1, observed_packet_ids=[r2.packet_id], verified_facts=["parent_fact=1"])
        self.ctx.append_packet(child)
        self.ctx.append_packet(parent)

        proj = self.ctx.render_single_conversation()
        self.assertIn("PKT-LATE** [STALE]", proj)
        self.assertLess(proj.index("PKT-PARENT"), proj.index("PKT-CHILD"))

    def test_checkpoint_reset_preserves_warm_base(self) -> None:
        r_cold = self.ctx.query_bank("local_exec", "Prime")
        self.assertEqual(r_cold["cached_tokens"], 0)
        self.ctx.banks["local_exec"].scratch_tail.append({"role": "user", "content": "noisy scratch"})
        self.ctx.banks["local_exec"].scratch_tail.append({"role": "assistant", "content": "noisy reply"})
        res_chk = self.ctx.checkpoint_and_reset("local_exec")
        self.assertEqual(res_chk["flushed_scratch_messages"], 2)
        r_after = self.ctx.query_bank("local_exec", "Post-reset query")
        self.assertGreater(r_after["cached_tokens"], 0)

    def test_abort_on_zero_cache_and_timeout_breaker(self) -> None:
        bad_mock = MockPrefixTransport(fail_zero_cache_bank="openai_policy")
        ctx2 = StagedContextSet(bad_mock)
        ctx2.mount_bank(PrefixBank("openai_policy", "frozen", "system_prefix", "openai/gpt-6-luna", "Policy", "X" * 1000))
        r1 = ctx2.keepwarm_bank("openai_policy")
        self.assertEqual(r1["status"], "breaker_tripped_zero_cache")
        r2 = ctx2.keepwarm_bank("openai_policy")
        self.assertEqual(r2["status"], "halted_by_breaker")
        self.assertEqual(len(bad_mock.calls), 1)

        to_mock = MockPrefixTransport(raise_timeout_bank="openai_policy")
        ctx3 = StagedContextSet(to_mock)
        ctx3.mount_bank(PrefixBank("openai_policy", "frozen", "system_prefix", "openai/gpt-6-luna", "Policy", "Y" * 1000))
        t1 = ctx3.keepwarm_bank("openai_policy")
        self.assertEqual(t1["status"], "breaker_tripped_transport_error")
        self.assertTrue(ctx3.banks["openai_policy"].keepwarm_halted)
        t2 = ctx3.keepwarm_bank("openai_policy")
        self.assertEqual(t2["status"], "halted_by_breaker")
        self.assertEqual(len(to_mock.calls), 1)

    def test_transport_enforced_egress_guard_blocks_all_18_bypasses_with_zero_calls(self) -> None:
        # Clean allowlisted local_private -> cloud bridge passes and emits restricted outbound format
        clean_pkt = FusionPacket(
            "PKT-CLEAN", "EvidenceLead", "local_exec", 1, fence_token=1,
            verified_facts=["[Seq:2] load_units=790", "reg_class=RCLASS-1", "spec_code=ARC-HYB-1"],
        )
        res = self.ctx.query_bank("openai_policy", "Look up tariff for bridge packet.", bridge_packet=clean_pkt)
        self.assertTrue(res["prompt_tokens"] > 0)
        self.assertEqual(len(self.mock.calls), 1)
        self.assertIn("RESTRICTED_BRIDGE_PACKET", self.mock.calls[0]["query"])
        self.assertNotIn("next_or_falsify", self.mock.calls[0]["query"])

        # All 13 adversarial packet bypasses MUST raise PermissionError BEFORE transport (calls remain 1!)
        fake_secret = "sk-" + "live9988776655443322"
        fake_pem = "-----BEGIN " + "RSA PRIVATE KEY-----"
        fake_linux_home = "/ho" + "me/alice/secrets.txt"
        adversarial_packets = [
            FusionPacket("PKT-BAD-KIND", "RawDump", "local_exec", 1, fence_token=1, verified_facts=["spec_code=A1"]),
            FusionPacket("PKT-UNREG-SRC", "EvidenceLead", "unknown_vault", 1, fence_token=1, verified_facts=["spec_code=A1"]),
            FusionPacket("PKT-UNALLOWED-KEY", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=["salary_usd=250000"]),
            FusionPacket("PKT-CANON-SMUGGLE", "EvidenceLead", "local_exec", 1, fence_token=1, canonical_entities="Secret customer Acme", verified_facts=["spec_code=A1"]),
            FusionPacket("PKT-NEXT-SMUGGLE", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=["spec_code=A1"], next_or_falsify="Confidential merger target AcmeCorp"),
            FusionPacket("PKT-ABS-SMUGGLE", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=["spec_code=A1"], absences_or_conflicts="Private client SSN list"),
            FusionPacket("PKT-PROSE-ID Confidential secret payload", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=["spec_code=A1"]),
            FusionPacket("PKT-TRAILING-NL\n", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=["spec_code=A1"]),
            FusionPacket("PKT-MULTILINE-SEQ", "EvidenceLead", "local_exec", "1\n  injected: confidential", fence_token=1, verified_facts=["spec_code=A1"]),  # type: ignore[arg-type]
            FusionPacket("PKT-KEY", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=[f"spec_code={fake_secret}"]),
            FusionPacket("PKT-FILE", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=["=== FILE: payroll.py ==="]),
            FusionPacket("PKT-REC", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=["=== RECORD [R1] ==="]),
            FusionPacket("PKT-HOME", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=[f"spec_code={fake_linux_home}"]),
            FusionPacket("PKT-PEM", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=[fake_pem]),
            FusionPacket("PKT-OVERSIZE", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=[f"spec_code=A{i}" for i in range(100)]),
        ]
        for bad in adversarial_packets:
            with self.assertRaises(PermissionError, msg=f"Failed to block {bad.packet_id}"):
                self.ctx.query_bank("openai_policy", "Forward bridge", bridge_packet=bad)

        # 14th bypass: serialized FUSION_PACKET smuggled in plain `query`
        smuggled_raw = FusionPacket("PKT-SMUG", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=["secret"]).to_plain_text()
        with self.assertRaises(PermissionError):
            self.ctx.query_bank("openai_policy", smuggled_raw)

        # 15th bypass (Astra B3): serialized RESTRICTED_BRIDGE_PACKET smuggled in plain `query`
        smuggled_restricted = FusionPacket("PKT-SMUG2", "EvidenceLead", "local_exec", 1, fence_token=1, verified_facts=["salary_usd=250000"]).to_restricted_outbound_bridge()
        with self.assertRaises(PermissionError):
            self.ctx.query_bank("openai_policy", smuggled_restricted)

        # 16th bypass (Astra B3): schema downgrade attempt OR combined outbound payload > 1,536B ceiling
        with self.assertRaises(PermissionError):
            self.ctx.query_bank("openai_policy", "Forward", bridge_packet=clean_pkt, strict_bridge_schema=False)
        with self.assertRaises(PermissionError):
            self.ctx.query_bank("openai_policy", "Q" * 1450, bridge_packet=clean_pkt)

        # Crucial invariant: ZERO transport calls were executed for any of the rejected payloads!
        self.assertEqual(len(self.mock.calls), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
