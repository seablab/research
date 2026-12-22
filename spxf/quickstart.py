#!/usr/bin/env python3
"""Minimal end-to-end Staged Prefix Fusion (SPxF) starter application.

Demonstrates how to wire the three-paper SPxF stack into a real application using
Python 3.11+ standard library only (zero third-party packages):
  1. Disjoint `frozen` reference banks + single-writer `mutable-tail` working bank
     with byte-0 `[SPXF_BANK=<id> EPOCH=<e>]` headers and SHA-256 digests (`spxf_runtime.py`).
  2. Stage 1 ($0 local BM25 index) -> Stage 3A (compact passage co-read with
     `UNRESOLVED: insufficient_scope` escalation) -> Stage 4 (warm bank consultation).
  3. Two handoff contracts:
     - Within trust zone (Answer Substitution): candidate framing (`trust="HYPOTHESIS"`, no `"status":"OK"`)
       + explicit `claim` beside verbatim quoted `lines`, checked at $0 by host code.
     - Across `local_private -> cloud` boundary (Staged Prefix Fusion): `RESTRICTED_BRIDGE_PACKET`
       (allowlisted `key=value` facts only, <= 1,536B, zero raw source quotes).
  4. Single-bank `EPOCH` bump + `RebaseReceipt` invalidation keeping sibling banks 100% warm.
  5. Atomic 5-check causal `commit_mutation()`, `checkpoint_and_reset()`, zero-LLM
     topological thread projection, Abort-on-Zero-Cache breaker, and strictly causal
     online refresh (`CausalOnlineController` from The Inference Workspace).

Usage:
    python3 -B quickstart.py                      # $0.00 offline walkthrough (local cache simulator)
    python3 -B quickstart.py --live --base-url http://localhost:8000/v1 --model qwen3-32b-fp8
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNTIME_DIR = REPO_ROOT / "papers" / "2026-12-staged-prefix-fusion" / "repro" / "runtime"
PAPER1_DIR = REPO_ROOT / "papers" / "2026-12-inference-workspace" / "repro"
for _p in (RUNTIME_DIR, PAPER1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from causal_controller import AccessEvent, CausalObservation, CausalOnlineController  # noqa: E402
from spxf_runtime import (  # noqa: E402
    FusionPacket,
    PrefixBank,
    StagedContextSet,
    make_openai_compat_transport,
)

WORD_RE = re.compile(r"[a-z0-9_]+")
COMPACT_BUDGET_BYTES = 28_000


# ==============================================================================
# Stage 1: $0 Local Lexical Index over Workspace Files
# ==============================================================================
class LocalBM25Index:
    """Minimal in-memory BM25 index for Stage 1 ($0, <5 ms on starter corpora)."""

    def __init__(self, docs: dict[str, dict[str, str]]) -> None:
        # docs: {bank_id: {file_path: file_text}}
        self.entries: list[tuple[str, str, str]] = []
        self.doc_lens: list[int] = []
        self.inv: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()

        for bank_id in sorted(docs):
            for path in sorted(docs[bank_id]):
                text = docs[bank_id][path]
                idx = len(self.entries)
                self.entries.append((bank_id, path, text))
                terms = Counter(WORD_RE.findall(f"{bank_id} {path} {text}".lower()))
                self.doc_lens.append(max(1, sum(terms.values())))
                for t, c in terms.items():
                    self.inv[t].append((idx, c))
                    df[t] += 1

        n = max(1, len(self.entries))
        self.avgdl = sum(self.doc_lens) / n
        self.idf = {t: math.log((n - c + 0.5) / (c + 0.5) + 1.0) for t, c in df.items()}

    def pack_stage3a_passages(self, question: str, *, max_bytes: int = COMPACT_BUDGET_BYTES) -> list[dict[str, str]]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(WORD_RE.findall(question.lower())):
            idf = self.idf.get(t, 0.0)
            if idf <= 0.0:
                continue
            for idx, freq in self.inv.get(t, ()):
                dl = self.doc_lens[idx]
                scores[idx] += idf * (freq * 2.5) / (freq + 1.5 * (0.25 + 0.75 * dl / self.avgdl))

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        out: list[dict[str, str]] = []
        used = 0
        for idx, score in ranked:
            bank_id, path, text = self.entries[idx]
            size = len(text.encode("utf-8"))
            if used + size > max_bytes:
                continue
            out.append({"bank_id": bank_id, "file": path, "score": round(score, 3), "text": text})
            used += size
        return out


# ==============================================================================
# Answer Substitution: Within-Trust-Zone Inline-Provenance Brief Verifier ($0 Host Check)
# ==============================================================================
def verify_within_zone_brief(brief: dict[str, Any], bank_files: dict[str, str]) -> None:
    """Enforce the within-domain anti-substitution contract at $0.

    Rejects:
      - Authoritative stamps (`status == "OK"` or `trust == "VERIFIED"` on unverified briefs)
      - Missing candidate framing (`candidate_claims` with `claim` + `cited_evidence`)
      - Any quoted line that does not appear verbatim in the cited source file
    """
    if str(brief.get("status", "")).upper() == "OK":
        raise ValueError("HANDOFF_REJECTED: omit authoritative 'status: OK' on candidate specialist briefs")
    if brief.get("trust") != "HYPOTHESIS":
        raise ValueError("HANDOFF_REJECTED: unverified specialist briefs must declare trust='HYPOTHESIS'")
    claims = brief.get("candidate_claims")
    if not isinstance(claims, list) or not claims:
        raise ValueError("HANDOFF_REJECTED: specialist brief must include non-empty candidate_claims")

    for entry in claims:
        if not isinstance(entry.get("claim"), str) or not entry["claim"].strip():
            raise ValueError("HANDOFF_REJECTED: each candidate_claim requires an explicit non-empty 'claim'")
        evidence = entry.get("cited_evidence")
        if not isinstance(evidence, list) or not evidence:
            raise ValueError("HANDOFF_REJECTED: each claim requires non-empty cited_evidence")
        for ev in evidence:
            fpath = ev.get("file")
            lines = ev.get("lines")
            if fpath not in bank_files:
                raise ValueError(f"HANDOFF_REJECTED: cited file {fpath!r} not in source bank")
            if not isinstance(lines, list) or not lines:
                raise ValueError(f"HANDOFF_REJECTED: cited evidence for {fpath!r} must include verbatim lines")
            src_lines = bank_files[fpath].splitlines()
            for qline in lines:
                if qline not in src_lines:
                    raise ValueError(f"HANDOFF_REJECTED: quoted line not found verbatim in {fpath!r}: {qline!r}")


# ==============================================================================
# Local Prefix-Cache Simulator ($0.00 Offline Transport)
# ==============================================================================
class LocalPrefixCacheSimulator:
    """Simulates provider exact-prefix caching keyed by leading system/Turn-1 bytes."""

    def __init__(self) -> None:
        self.warm_prefixes: set[str] = set()
        self.calls: list[dict[str, Any]] = []

    def __call__(self, bank: PrefixBank, messages: list[dict[str, str]]) -> dict[str, Any]:
        key = messages[0]["content"] if bank.provider_layout == "system_prefix" else messages[1]["content"]
        was_warm = key in self.warm_prefixes
        self.warm_prefixes.add(key)
        prompt_tokens = max(128, sum(len(m["content"]) for m in messages) // 4)
        base_tokens = max(100, len(key) // 4)
        cached_tokens = base_tokens if was_warm else 0
        query = messages[-1]["content"]

        # Return a realistic structured response depending on the bank queried
        if "Keep-warm ping" in query:
            content = "OK"
        elif bank.bank_id == "sdk_auth":
            content = json.dumps(
                {
                    "packet_id": "BRIEF-AUTH-01",
                    "kind": "SpecialistBrief",
                    "source_bank": f"{bank.bank_id}@{bank.base_sha256[:12]}",
                    "trust": "HYPOTHESIS",
                    "candidate_claims": [
                        {
                            "claim": "Legacy refresh tokens require HMAC-SHA256 verification.",
                            "cited_evidence": [
                                {
                                    "file": "auth/refresh.py",
                                    "lines": [
                                        "def validate_refresh(req, mode):",
                                        "    if mode == 'legacy':",
                                        "        return verify_hmac_sha256(req.headers)",
                                    ],
                                }
                            ],
                        }
                    ],
                }
            )
        else:
            content = f"[{bank.bank_id} epoch={bank.epoch}] Processed query ({len(query)} chars)."

        rec = {
            "bank_id": bank.bank_id,
            "epoch": bank.epoch,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "cache_pct": round(100.0 * cached_tokens / prompt_tokens, 2),
            "content": content,
        }
        self.calls.append(rec)
        return rec


# ==============================================================================
# Minimal SPxF Application Wiring All Five Stages
# ==============================================================================
def pack_files(files: dict[str, str]) -> str:
    return "\n\n".join(
        f"=== FILE: {path} ===\n{body.rstrip()}\n=== END ==="
        for path, body in sorted(files.items())
    )


class MinimalSpxfApp:
    """Reference app skeleton combining Stages 1, 3A, 4, 5, EPOCH rebase & causal refresh."""

    def __init__(
        self,
        transport: Callable[[PrefixBank, list[dict[str, str]]], dict[str, Any]],
        *,
        provider_layout: str = "system_prefix",
        model: str = "openai/gpt-6-luna",
    ) -> None:
        self.provider_layout = provider_layout
        self.model = model
        self.ctx = StagedContextSet(
            transport,
            tpm_budget=2_000_000,
            strict_local_egress=True,
            allowed_bridge_keys=frozenset({"spec_code", "reg_class", "tier", "status", "load_units"}),
        )
        self.bank_files: dict[str, dict[str, str]] = {}
        self.bank_digests: dict[str, dict[str, str]] = {}
        self.bank_packets: dict[str, list[str]] = defaultdict(list)
        self.index: LocalBM25Index | None = None

    def mount_corpus_bank(
        self,
        bank_id: str,
        *,
        bank_type: str,
        trust_zone: str,
        capability_card: str,
        files: dict[str, str],
        epoch: int = 1,
    ) -> PrefixBank:
        bank = PrefixBank(
            bank_id=bank_id,
            bank_type=bank_type,
            provider_layout=self.provider_layout,
            model=self.model,
            capability_card=capability_card,
            base_corpus=pack_files(files),
            trust_zone=trust_zone,
            epoch=epoch,
        )
        self.ctx.mount_bank(bank)
        self.bank_files[bank_id] = dict(files)
        self.bank_digests[bank_id] = {
            p: hashlib.sha256(b.encode("utf-8")).hexdigest() for p, b in files.items()
        }
        self.index = LocalBM25Index(self.bank_files)
        return bank

    def stage3a_answer_or_escalate(
        self,
        question: str,
        *,
        compact_reader: Callable[[str, list[dict[str, str]]], str],
    ) -> dict[str, Any]:
        """Stage 1 ($0 BM25) -> Stage 3A (28 KB co-read) -> Stage 4 escalation on UNRESOLVED."""
        assert self.index is not None
        passages = self.index.pack_stage3a_passages(question)
        reply = compact_reader(question, passages)
        if not reply.strip().startswith("UNRESOLVED"):
            return {"stage": "3A", "bank_calls": 0, "passages": len(passages), "answer": reply}

        # Escalate to Stage 4 warm frozen banks
        results: dict[str, Any] = {}
        for bid, bank in self.ctx.banks.items():
            if bank.bank_type != "frozen":
                continue
            res = self.ctx.query_bank(bid, question)
            results[bid] = res
        return {"stage": "4", "bank_calls": len(results), "results": results}

    def rebase_frozen_bank(self, bank_id: str, updated_files: dict[str, str]) -> FusionPacket:
        """Isolated single-bank EPOCH bump + RebaseReceipt leaving all other K-1 banks warm."""
        old = self.ctx.banks[bank_id]
        if old.bank_type != "frozen":
            raise PermissionError(f"rebase_frozen_bank applies to frozen banks only, got {old.bank_type!r}")
        new_epoch = old.epoch + 1
        del self.ctx.banks[bank_id]
        new_bank = self.mount_corpus_bank(
            bank_id,
            bank_type="frozen",
            trust_zone=old.trust_zone,
            capability_card=old.capability_card,
            files=updated_files,
            epoch=new_epoch,
        )
        prior_pkts = [pid for pid in self.bank_packets[bank_id] if pid not in self.ctx.retracted_packets]
        rebase = FusionPacket(
            packet_id=f"REBASE-{bank_id}-E{new_epoch}",
            kind="RebaseReceipt",
            source_bank=f"{bank_id}@{new_bank.base_sha256[:12]}",
            source_seq=new_epoch,
            fence_token=1,
            trust="VERIFIED",
            supersedes=prior_pkts,
            verified_facts=[f"epoch={new_epoch}", f"sha256={new_bank.base_sha256[:12]}"],
        )
        self.ctx.append_packet(rebase)
        return rebase


def build_demo_app(
    transport: Callable[[PrefixBank, list[dict[str, str]]], dict[str, Any]],
    *,
    provider_layout: str = "system_prefix",
    model: str = "openai/gpt-6-luna",
) -> MinimalSpxfApp:
    app = MinimalSpxfApp(transport, provider_layout=provider_layout, model=model)
    app.mount_corpus_bank(
        "sdk_auth",
        bank_type="frozen",
        trust_zone="cloud",
        capability_card="Public authentication SDK: refresh tokens, HMAC headers, session expiry.",
        files={
            "auth/refresh.py": (
                "def validate_refresh(req, mode):\n"
                "    if mode == 'legacy':\n"
                "        return verify_hmac_sha256(req.headers)\n"
                "    return verify_ed25519(req.headers)\n"
            ),
            "auth/README.md": "Standard sessions use Ed25519; legacy mode requires HMAC-SHA256.\n",
        },
    )
    app.mount_corpus_bank(
        "policy_limits",
        bank_type="frozen",
        trust_zone="cloud",
        capability_card="Public rate-limit policy: tier quotas, retry backoff windows, tariff codes.",
        files={
            "policy/tiers.md": "Tier PRO: spec_code=PRO-200, max_rpm=1200, backoff_s=15.\n",
        },
    )
    app.mount_corpus_bank(
        "local_app",
        bank_type="mutable-tail",
        trust_zone="local_private",
        capability_card="Private local service workspace (single-writer mutable-tail).",
        files={
            "app/config.py": "AUTH_MODE = 'legacy'\nTIER = 'PRO'\n",
        },
    )
    return app


def run_walkthrough(*, live: bool = False, base_url: str = "", model: str = "openai/gpt-6-luna") -> int:
    if live:
        api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or "EMPTY"
        if not base_url:
            raise SystemExit("--live requires --base-url (e.g. http://localhost:8000/v1)")
        transport = make_openai_compat_transport(base_url, api_key)
        sim = None
    else:
        sim = LocalPrefixCacheSimulator()
        transport = sim

    app = build_demo_app(transport, model=model)
    print(f"1. Mounted {len(app.ctx.banks)} disjoint banks (512-char byte-0 divergence verified):")
    for bid, b in app.ctx.banks.items():
        print(f"   - {bid:14s} type={b.bank_type:12s} zone={b.trust_zone:13s} epoch={b.epoch} sha={b.base_sha256[:12]}")

    # 2. Stage 1 + 3A local exit (0 warm bank calls!) vs. Stage 4 escalation
    def demo_compact_reader(q: str, passages: list[dict[str, str]]) -> str:
        if "max_rpm" in q.lower():
            return "Tier PRO sets max_rpm=1200 (policy/tiers.md)."
        return "UNRESOLVED: insufficient_scope"

    narrow = app.stage3a_answer_or_escalate("What is Tier PRO max_rpm?", compact_reader=demo_compact_reader)
    print(f"\n2. Narrow query -> Stage {narrow['stage']} exit (bank_calls={narrow['bank_calls']}): {narrow['answer']}")

    broad = app.stage3a_answer_or_escalate(
        "Audit all legacy authentication and rate-limit rules across every document.",
        compact_reader=demo_compact_reader,
    )
    print(f"   Broad audit  -> Escalated to Stage {broad['stage']} (bank_calls={broad['bank_calls']}; cold prime)")

    # 3. Warm re-query + within-zone inline provenance verification ($0 host check)
    warm_auth = app.ctx.query_bank("sdk_auth", "Explain legacy refresh verification with verbatim lines.")
    print(f"\n3. Warm query on sdk_auth: cached_tokens={warm_auth['cached_tokens']}/{warm_auth['prompt_tokens']}")
    if not live:
        brief = json.loads(warm_auth["content"])
        verify_within_zone_brief(brief, app.bank_files["sdk_auth"])
        pkt_auth = FusionPacket(
            packet_id=brief["packet_id"],
            kind="SpecialistBrief",
            source_bank="sdk_auth",
            source_seq=0,
            fence_token=1,
            trust="HYPOTHESIS",
            verified_facts=[brief["candidate_claims"][0]["claim"]],
        )
        app.ctx.append_packet(pkt_auth)
        app.bank_packets["sdk_auth"].append(pkt_auth.packet_id)
        print("   Within-zone inline-provenance verifier PASS (candidate framing + verbatim lines matched source).")

    # 4. Cross-zone local_private -> cloud RESTRICTED_BRIDGE_PACKET handoff
    bridge_pkt = FusionPacket(
        packet_id="BR-001",
        kind="EvidenceLead",
        source_bank="local_app",
        source_seq=0,
        fence_token=1,
        trust="VERIFIED",
        verified_facts=["spec_code=PRO-200", "tier=PRO"],
    )
    bridged = app.ctx.query_bank("policy_limits", "Check quota tier for bridge packet.", bridge_packet=bridge_pkt)
    print(f"\n4. local_private -> cloud bridge PASS (cached_tokens={bridged['cached_tokens']}/{bridged['prompt_tokens']}; restricted schema only).")

    # 5. Atomic 5-check CAS commit + checkpoint_and_reset + zero-LLM projection
    spec = FusionPacket(
        packet_id="SPEC-001",
        kind="ApprovedSpec",
        source_bank="local_app",
        source_seq=1,
        fence_token=1,
        expected_target_seq=0,
        observed_packet_ids=["BRIEF-AUTH-01"] if not live else [],
        verified_facts=["AUTH_MODE=ed25519"],
    )
    rcpt = app.ctx.commit_mutation("local_app", spec, "Switched AUTH_MODE from legacy to ed25519")
    app.ctx.banks["local_app"].scratch_tail.append({"role": "user", "content": "temporary debug trace"})
    reset_info = app.ctx.checkpoint_and_reset("local_app")
    print(f"\n5. Atomic CAS commit PASS ({rcpt.packet_id}, Seq={rcpt.source_seq}); checkpoint_and_reset flushed {reset_info['flushed_scratch_messages']} scratch msg(s).")

    # 6. Isolated single-bank EPOCH rebase (only sdk_auth re-primes; policy_limits stays warm!)
    updated_auth = dict(app.bank_files["sdk_auth"])
    updated_auth["auth/README.md"] = "Legacy mode deprecated; all sessions require Ed25519.\n"
    rebase = app.rebase_frozen_bank("sdk_auth", updated_auth)
    r_sdk_after = app.ctx.query_bank("sdk_auth", "Confirm updated README.")
    r_pol_after = app.ctx.query_bank("policy_limits", "Confirm policy_limits stayed warm.")
    print(
        f"\n6. Single-bank EPOCH rebase PASS ({rebase.packet_id}): "
        f"sdk_auth re-primed (cached={r_sdk_after['cached_tokens']}), "
        f"sibling policy_limits stayed warm (cached={r_pol_after['cached_tokens']}/{r_pol_after['prompt_tokens']})."
    )

    # 7. Strictly causal online refresh decision (The Inference Workspace CausalOnlineController)
    obs = CausalObservation(
        now_s=5440.0,
        banks=("sdk_auth", "policy_limits"),
        events=(
            AccessEvent("sdk_auth", "prime", 0.0, 2.0, True, False),
            AccessEvent("sdk_auth", "foreground", 1500.0, 1502.0, True, True),
            AccessEvent("sdk_auth", "foreground", 3000.0, 3002.0, True, True),
            AccessEvent("sdk_auth", "foreground", 4000.0, 4002.0, True, True),
            AccessEvent("policy_limits", "prime", 0.0, 2.0, True, False),
        ),
    )
    dec = CausalOnlineController.decide(obs)
    print(
        f"\n7. CausalOnlineController (zero future lookahead): action={dec.action}, bank={dec.bank}, "
        f"dormant policy_limits cooled={dec.bank_diagnostics['policy_limits']['cooled']}."
    )

    print("\n8. Zero-LLM deterministic thread projection:")
    for line in app.ctx.render_single_conversation().splitlines():
        if line.startswith("- "):
            print("  ", line)

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Minimal SPxF starter app ($0 offline simulator or --live endpoint)")
    parser.add_argument("--live", action="store_true", help="Send real requests to --base-url instead of $0 simulator")
    parser.add_argument("--base-url", default="", help="OpenAI-compatible base URL (e.g. http://localhost:8000/v1)")
    parser.add_argument("--model", default="openai/gpt-6-luna", help="Model slug for --live mode")
    args = parser.parse_args()
    return run_walkthrough(live=args.live, base_url=args.base_url, model=args.model)


if __name__ == "__main__":
    raise SystemExit(main())
