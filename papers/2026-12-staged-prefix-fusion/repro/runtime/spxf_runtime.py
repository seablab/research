#!/usr/bin/env python3
"""spxf_runtime.py - Compact Single-Process Reference Runtime for Staged Prefix Fusion (SPxF).

Single-process reference implementation illustrating core SPxF invariants in
zero-dependency Python 3 (not a distributed lock service):
  - Disjoint Prefix Residency across heterogeneous frozen + mutable-tail banks
  - Distinct 512-char leading [SPXF_BANK=<id> EPOCH=<e>] prefix divergence + Capability Cards
  - Provider-specific message boundary adapters (system_prefix vs. multi_turn)
  - Atomic single-writer-per-partition mutations: validates kind, trust, ID
    uniqueness, causal freshness (rejects dependencies on retracted/stale packets),
    CAS expected_target_seq, and nondecreasing fence_token BEFORE any state update
  - Persistent retraction tracking (without marking superseding packets stale)
  - Rolling-60s TPM sliding-window accounting
  - Abort-on-Zero-Cache keep-warm circuit breaker (trips on cached_tokens==0 OR transport error)
  - Transport-enforced restricted outbound bridge serializer + egress guard for
    local_private -> cloud hops (rejects unknown source banks, free-form text in
    outbound packets, and prohibited patterns inside the final serialized request)
  - Mutable-Tail Checkpoint-and-Reset onto the still-warm byte-locked Turn-1 base
  - Zero-LLM Deterministic Single-Conversation Projection ordered topologically by causal edges
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ALLOWED_PACKET_KINDS = frozenset({
    "SpecialistBrief",
    "ApprovedSpec",
    "StateReceipt",
    "EvidenceLead",
    "RebaseReceipt",
})
ALLOWED_TRUST_LEVELS = frozenset({"VERIFIED", "PARTIAL", "HYPOTHESIS"})

# Strict allowlist for typed bridge facts crossing local_private -> cloud boundaries.
# Keys must come from an explicit non-sensitive bridge identifier allowlist unless overridden.
DEFAULT_ALLOWED_BRIDGE_KEYS = frozenset({
    "spec_code",
    "reg_class",
    "blueprint_id",
    "corridor_id",
    "tariff_zone",
    "asset_id",
    "hull_class",
    "region",
    "tier",
    "division",
    "status",
    "load_units",
})
STRICT_BRIDGE_FACT_RE = re.compile(
    r"\A(?:\[Seq:(\d+)\]\s*)?([A-Za-z][A-Za-z0-9_.-]{1,40})\s*=\s*([A-Za-z0-9_.:+-]{1,64})\Z"
)
SAFE_PACKET_ID_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._:-]{0,63}\Z")
SAFE_SOURCE_BANK_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}(?:@[A-Za-z0-9._-]{1,64})?\Z")

PROHIBITED_OUTBOUND_PATTERNS = [
    r"===\s*FILE\s*:",
    r"===\s*RECORD\b",
    r"===\s*PRIVATE_",
    r"-----BEGIN\s+[A-Z0-9 ]*PRIVATE KEY-----",
    r"\bsk-[A-Za-z0-9_-]{12,}\b",
    r"\bBearer\s+[A-Za-z0-9._-]{12,}\b",
    r"\b\d{3}-\d{2}-\d{4}\b",
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    r"(?:" + chr(47) + r"Users|/home)/[A-Za-z0-9._-]+/",
]


@dataclass
class FusionPacket:
    packet_id: str
    kind: str  # SpecialistBrief | ApprovedSpec | StateReceipt | EvidenceLead | RebaseReceipt
    source_bank: str
    source_seq: int
    fence_token: int
    trust: str = "VERIFIED"  # VERIFIED | PARTIAL | HYPOTHESIS
    expected_target_seq: int | None = None
    observed_packet_ids: list[str] = field(default_factory=list)
    supersedes: list[str] = field(default_factory=list)
    canonical_entities: str = ""
    verified_facts: list[str] = field(default_factory=list)
    absences_or_conflicts: str = "NONE"
    next_or_falsify: str = "NONE"

    def to_plain_text(self) -> str:
        facts = "\n".join(f"- {f}" for f in self.verified_facts) or "- NONE"
        return (
            f"FUSION_PACKET {{\n"
            f"  packet_id:             {self.packet_id}\n"
            f"  kind:                  {self.kind}\n"
            f"  source_bank:           {self.source_bank}\n"
            f"  source_seq / fence:    {self.source_seq} / {self.fence_token}\n"
            f"  expected_target_seq:   {self.expected_target_seq}\n"
            f"  observed_packet_ids:   {self.observed_packet_ids}\n"
            f"  supersedes:            {self.supersedes}\n"
            f"  trust:                 {self.trust}\n"
            f"  canonical_entities:    {self.canonical_entities}\n"
            f"  verified_facts:\n{facts}\n"
            f"  absences_or_conflicts: {self.absences_or_conflicts}\n"
            f"  next_or_falsify:       {self.next_or_falsify}\n"
            f"}}"
        )

    def to_restricted_outbound_bridge(self) -> str:
        """Restricted serialization for local_private -> cloud crossings.
        Deliberately omits free-form fields (`canonical_entities`,
        `absences_or_conflicts`, `next_or_falsify`) so untrusted free text cannot
        ride across trust boundaries."""
        facts = "\n".join(f"- {f.strip()}" for f in self.verified_facts) or "- NONE"
        return (
            f"RESTRICTED_BRIDGE_PACKET {{\n"
            f"  packet_id:   {self.packet_id}\n"
            f"  kind:        {self.kind}\n"
            f"  source_bank: {self.source_bank}\n"
            f"  source_seq:  {self.source_seq}\n"
            f"  trust:       {self.trust}\n"
            f"  facts:\n{facts}\n"
            f"}}"
        )


@dataclass
class PrefixBank:
    bank_id: str
    bank_type: str  # "frozen" | "mutable-tail"
    provider_layout: str  # "system_prefix" | "multi_turn"
    model: str
    capability_card: str
    base_corpus: str
    trust_zone: str = "cloud"  # "local_private" | "cloud"
    epoch: int = 1
    seq: int = 0
    fence_token: int = 1
    committed_deltas: list[str] = field(default_factory=list)
    scratch_tail: list[dict[str, str]] = field(default_factory=list)
    last_request_start_ts: float = 0.0
    keepwarm_halted: bool = False
    _locked_base_bytes: bytes = field(init=False)
    base_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        if self.bank_type not in ("frozen", "mutable-tail"):
            raise ValueError(f"Invalid bank_type: {self.bank_type!r}")
        if self.provider_layout not in ("system_prefix", "multi_turn"):
            raise ValueError(f"Invalid provider_layout: {self.provider_layout!r}")
        if self.trust_zone not in ("local_private", "cloud"):
            raise ValueError(f"Invalid trust_zone: {self.trust_zone!r}")
        header = (
            f"[SPXF_BANK={self.bank_id} EPOCH={self.epoch}]\n"
            f"=== STRUCTURAL CAPABILITY CARD ===\n{self.capability_card}\n=== END CAPABILITY CARD ===\n\n"
        )
        full = header + self.base_corpus
        self._locked_base_bytes = full.encode("utf-8")
        self.base_sha256 = hashlib.sha256(self._locked_base_bytes).hexdigest()

    @property
    def locked_base_text(self) -> str:
        return self._locked_base_bytes.decode("utf-8")

    def build_messages(self, query: str) -> list[dict[str, str]]:
        sys_rule = (
            f"[SPXF_BANK={self.bank_id} EPOCH={self.epoch}] "
            f"You are isolated warm prefix bank `{self.bank_id}` ({self.bank_type}) on model `{self.model}`. "
            f"Partial-Bridge Rule: emit STATUS: PACKET (TRUST: PARTIAL) if you hold ANY alias, bridge ID, "
            f"or partial spec; reserve STATUS: ABSTAIN strictly for zero-match queries."
        )
        if self.provider_layout == "system_prefix":
            msgs = [{"role": "system", "content": f"{sys_rule}\n\n{self.locked_base_text}"}]
        else:
            msgs = [
                {"role": "system", "content": sys_rule},
                {"role": "user", "content": self.locked_base_text},
                {"role": "assistant", "content": f"Bank {self.bank_id} indexed (epoch={self.epoch})."},
            ]
        if self.bank_type == "mutable-tail":
            if self.committed_deltas:
                msgs.append({"role": "user", "content": "COMMITTED DELTAS:\n" + "\n".join(self.committed_deltas)})
                msgs.append({"role": "assistant", "content": f"Deltas acknowledged through Seq: {self.seq}."})
            msgs.extend(self.scratch_tail)
        msgs.append({"role": "user", "content": query})
        return msgs


class StagedContextSet:
    """Single-process SPxF orchestrator over K heterogeneous warm prefix banks."""

    def __init__(
        self,
        transport: Callable[[PrefixBank, list[dict[str, str]]], dict[str, Any]],
        *,
        tpm_budget: int | None = None,
        strict_local_egress: bool = True,
        allowed_bridge_keys: frozenset[str] = DEFAULT_ALLOWED_BRIDGE_KEYS,
    ) -> None:
        self.transport = transport
        self.tpm_budget = tpm_budget
        self.strict_local_egress = strict_local_egress
        self.allowed_bridge_keys = allowed_bridge_keys
        self.banks: dict[str, PrefixBank] = {}
        self.event_log: list[FusionPacket] = []
        self._event_ids: set[str] = set()
        self.retracted_packets: set[str] = set()
        self.stale_packets: set[str] = set()
        self._tpm_window: deque[tuple[float, int]] = deque()
        self._pkt_counter = 0

    def mount_bank(self, bank: PrefixBank) -> None:
        if bank.bank_id in self.banks:
            raise ValueError(f"Duplicate bank_id: {bank.bank_id}")
        self.banks[bank.bank_id] = bank
        # Enforce distinct 512-char leading prefixes across all mounted banks (avoids 500-char prefix hash collisions)
        heads = {b.locked_base_text[:512] for b in self.banks.values()}
        if len(heads) != len(self.banks):
            del self.banks[bank.bank_id]
            raise ValueError("512-char leading prefix collision detected across mounted banks")

    def _peek_next_receipt_id(self, reserved_ids: set[str]) -> tuple[str, int]:
        """Compute next non-colliding RCPT-XXXX ID without mutating _pkt_counter yet."""
        cand_counter = self._pkt_counter
        while True:
            cand_counter += 1
            cid = f"RCPT-{cand_counter:04d}"
            if cid not in self._event_ids and cid not in reserved_ids:
                return cid, cand_counter

    def _next_id(self, prefix: str = "PKT") -> str:
        self._pkt_counter += 1
        return f"{prefix}-{self._pkt_counter:04d}"

    def _prune_tpm_window(self, now: float) -> int:
        while self._tpm_window and (now - self._tpm_window[0][0]) > 60.0:
            self._tpm_window.popleft()
        return sum(tok for _, tok in self._tpm_window)

    def tpm_used_last_60s(self) -> int:
        return self._prune_tpm_window(time.monotonic())

    def _record_tpm(self, tokens: int) -> None:
        now = time.monotonic()
        self._prune_tpm_window(now)
        if tokens > 0:
            self._tpm_window.append((now, int(tokens)))

    def _resolve_registered_zone(self, source_bank: str) -> str:
        """Fail closed: provenance must match strict identifier format and resolve to a registered bank."""
        if not isinstance(source_bank, str) or not SAFE_SOURCE_BANK_RE.fullmatch(source_bank):
            raise PermissionError(
                f"EGRESS_BLOCKED: malformed source_bank identifier {source_bank!r}"
            )
        base_id = source_bank.split("@", 1)[0]
        if base_id not in self.banks:
            raise PermissionError(
                f"EGRESS_BLOCKED: unrecognized source_bank {source_bank!r} is not registered in this context set"
            )
        return self.banks[base_id].trust_zone

    def _scan_outbound_text(self, text: str, *, label: str, max_bytes: int, extra_blocked_patterns: list[str] | None = None) -> int:
        n_bytes = len(text.encode("utf-8"))
        if n_bytes > max_bytes:
            raise PermissionError(f"EGRESS_BLOCKED: {label} size {n_bytes}B > max {max_bytes}B")
        for pat in PROHIBITED_OUTBOUND_PATTERNS + (extra_blocked_patterns or []):
            if re.search(pat, text, re.IGNORECASE):
                raise PermissionError(f"EGRESS_BLOCKED: {label} matched prohibited pattern {pat!r}")
        return n_bytes

    def query_bank(
        self,
        bank_id: str,
        query: str,
        *,
        bridge_packet: FusionPacket | None = None,
        strict_bridge_schema: bool | None = None,
        max_outbound_bytes: int = 1536,
    ) -> dict[str, Any]:
        """Dispatch a query to `bank_id`.

        For cloud destinations:
          - Rejects prohibited payloads smuggled directly inside `query` (including raw
            serialized FUSION_PACKET and RESTRICTED_BRIDGE_PACKET dumps when
            `strict_local_egress=True` and any `local_private` bank is mounted).
          - Prevents downgrading `strict_bridge_schema=False` on `local_private -> cloud`
            crossings when `strict_local_egress=True`.
          - Validates packet metadata (`packet_id`, `source_bank`, `kind`, `trust`),
            serializes ONLY the restricted outbound bridge schema across private->cloud
            crossings, and enforces the `max_outbound_bytes` (default 1,536B) ceiling on
            the complete combined outbound payload BEFORE calling `self.transport`.
        """
        bank = self.banks[bank_id]
        has_local_private = any(b.trust_zone == "local_private" for b in self.banks.values())

        if bank.trust_zone == "cloud" and has_local_private and self.strict_local_egress:
            # Block smuggling EITHER raw packet envelope via plain `query`
            self._scan_outbound_text(
                query,
                label="cloud_query",
                max_bytes=max_outbound_bytes,
                extra_blocked_patterns=[r"\bFUSION_PACKET\s*\{", r"\bRESTRICTED_BRIDGE_PACKET\s*\{"],
            )

        effective_query = query
        if bridge_packet is not None:
            src_zone = self._resolve_registered_zone(bridge_packet.source_bank)
            crossing_to_cloud = (src_zone == "local_private" and bank.trust_zone == "cloud")
            if crossing_to_cloud and self.strict_local_egress and strict_bridge_schema is False:
                raise PermissionError(
                    "EGRESS_BLOCKED: cannot downgrade strict_bridge_schema on local_private -> cloud crossing"
                )
            enforce_strict = (
                True if (crossing_to_cloud and self.strict_local_egress)
                else (self.strict_local_egress if strict_bridge_schema is None else strict_bridge_schema)
            )
            if crossing_to_cloud or strict_bridge_schema:
                verdict = self.enforce_egress_guard(
                    bridge_packet,
                    max_bytes=max_outbound_bytes,
                    strict_bridge_schema=enforce_strict,
                )
                effective_query = f"{verdict['serialized_outbound']}\n\n{query}"
            else:
                effective_query = f"{bridge_packet.to_plain_text()}\n\n{query}"

            if bank.trust_zone == "cloud" and crossing_to_cloud:
                # Enforce the exact documented aggregate ceiling on the combined outbound payload
                self._scan_outbound_text(effective_query, label="final_outbound_query", max_bytes=max_outbound_bytes)

        msgs = bank.build_messages(effective_query)
        est_tokens = sum(len(m["content"]) for m in msgs) // 4
        if self.tpm_budget is not None and (self.tpm_used_last_60s() + est_tokens) > self.tpm_budget:
            raise RuntimeError(
                f"TPM_BUDGET_EXCEEDED: rolling 60s usage {self.tpm_used_last_60s()} + {est_tokens} > {self.tpm_budget}"
            )

        t_start = time.monotonic()
        res = self.transport(bank, msgs)
        bank.last_request_start_ts = t_start
        self._record_tpm(int(res.get("prompt_tokens") or est_tokens))
        return res

    def keepwarm_bank(self, bank_id: str) -> dict[str, Any]:
        """Ephemeral keep-warm ping with Abort-on-Zero-Cache and error circuit breaker."""
        bank = self.banks[bank_id]
        if bank.keepwarm_halted:
            return {"status": "halted_by_breaker", "bank_id": bank_id}
        try:
            res = self.query_bank(bank_id, "Keep-warm ping: reply strictly OK.")
        except Exception as exc:
            bank.keepwarm_halted = True
            return {"status": "breaker_tripped_transport_error", "bank_id": bank_id, "error": str(exc)}
        if int(res.get("cached_tokens", 0)) == 0:
            bank.keepwarm_halted = True
            return {"status": "breaker_tripped_zero_cache", "bank_id": bank_id, **res}
        return {"status": "warm_ok", "bank_id": bank_id, **res}

    def _validate_packet_metadata(self, pkt: FusionPacket, *, check_duplicate: bool = True) -> None:
        if not isinstance(pkt.packet_id, str) or not SAFE_PACKET_ID_RE.fullmatch(pkt.packet_id):
            raise ValueError(f"Invalid packet_id format: {pkt.packet_id!r}")
        if not isinstance(pkt.source_bank, str) or not SAFE_SOURCE_BANK_RE.fullmatch(pkt.source_bank):
            raise ValueError(f"Invalid source_bank format: {pkt.source_bank!r}")
        if pkt.kind not in ALLOWED_PACKET_KINDS:
            raise ValueError(f"Invalid packet kind: {pkt.kind!r}")
        if pkt.trust not in ALLOWED_TRUST_LEVELS:
            raise ValueError(f"Invalid trust level: {pkt.trust!r}")
        if isinstance(pkt.source_seq, bool) or not isinstance(pkt.source_seq, int):
            raise ValueError(f"Invalid source_seq type: {pkt.source_seq!r}")
        if isinstance(pkt.fence_token, bool) or not isinstance(pkt.fence_token, int):
            raise ValueError(f"Invalid fence_token type: {pkt.fence_token!r}")
        if not isinstance(pkt.observed_packet_ids, list) or not all(
            isinstance(x, str) and bool(SAFE_PACKET_ID_RE.fullmatch(x)) for x in pkt.observed_packet_ids
        ):
            raise ValueError("observed_packet_ids must be a list of valid packet_id strings")
        if not isinstance(pkt.supersedes, list) or not all(
            isinstance(x, str) and bool(SAFE_PACKET_ID_RE.fullmatch(x)) for x in pkt.supersedes
        ):
            raise ValueError("supersedes must be a list of valid packet_id strings")
        if not isinstance(pkt.verified_facts, list) or not all(isinstance(x, str) for x in pkt.verified_facts):
            raise ValueError("verified_facts must be a list of strings")
        if check_duplicate and pkt.packet_id in self._event_ids:
            raise ValueError(f"Duplicate packet_id: {pkt.packet_id!r}")

    @staticmethod
    def _compute_stale_closure(
        events: list[FusionPacket],
        retracted: set[str],
        seed_stale: set[str],
    ) -> set[str]:
        stale = set(seed_stale)
        if not retracted and not stale:
            return stale
        changed = True
        while changed:
            changed = False
            for pkt in events:
                if pkt.packet_id in stale:
                    continue
                if any(
                    (p in retracted and p not in pkt.supersedes) or p in stale
                    for p in pkt.observed_packet_ids
                ):
                    stale.add(pkt.packet_id)
                    changed = True
        return stale

    def append_packet(self, pkt: FusionPacket) -> None:
        """Append a validated packet to the authoritative event log and update staleness."""
        self._validate_packet_metadata(pkt)
        self.event_log.append(pkt)
        self._event_ids.add(pkt.packet_id)
        if pkt.supersedes:
            self.retracted_packets.update(pkt.supersedes)
        self._propagate_staleness()

    def commit_mutation(
        self,
        target_bank_id: str,
        spec: FusionPacket,
        delta_summary: str,
    ) -> FusionPacket:
        """Atomic single-writer CAS mutation: validates bank mutability, packet metadata
        and types, non-colliding IDs, expected_target_seq, nondecreasing fence_token,
        retraction freshness, and prospective causal closure BEFORE mutating any bank
        state, counter, or event log."""
        bank = self.banks[target_bank_id]

        # Phase 1: Pure pre-mutation validation (zero side effects on failure!)
        if bank.bank_type != "mutable-tail":
            raise PermissionError(f"Cannot mutate frozen bank `{target_bank_id}`")
        if not isinstance(delta_summary, str):
            raise ValueError("delta_summary must be a string")
        self._validate_packet_metadata(spec)
        if isinstance(spec.expected_target_seq, bool) or not isinstance(spec.expected_target_seq, int):
            raise ValueError(f"CAS_REJECTED: invalid expected_target_seq type {spec.expected_target_seq!r}")
        if spec.expected_target_seq != bank.seq:
            raise ValueError(f"CAS_REJECTED: expected_target_seq={spec.expected_target_seq} != current seq={bank.seq}")
        if spec.fence_token < bank.fence_token:
            raise ValueError(f"FENCE_REJECTED: stale fence_token={spec.fence_token} < {bank.fence_token}")

        # Reject self-references, unknown/nonexistent references, and retracted/stale targets
        if spec.packet_id in spec.supersedes or spec.packet_id in spec.observed_packet_ids:
            raise ValueError(f"STALE_DEPENDENCY_REJECTED: spec {spec.packet_id!r} cannot reference or supersede itself")
        unknown_sup = [pid for pid in spec.supersedes if pid not in self._event_ids]
        if unknown_sup:
            raise ValueError(f"STALE_DEPENDENCY_REJECTED: cannot supersede nonexistent packets {unknown_sup}")
        unknown_obs = [pid for pid in spec.observed_packet_ids if pid not in self._event_ids]
        if unknown_obs:
            raise ValueError(f"STALE_DEPENDENCY_REJECTED: cannot depend on nonexistent packets {unknown_obs}")
        already_retracted_sup = [pid for pid in spec.supersedes if pid in self.retracted_packets]
        if already_retracted_sup:
            raise ValueError(
                f"STALE_DEPENDENCY_REJECTED: cannot re-supersede already-retracted packets {already_retracted_sup}"
            )
        stale_deps = [
            pid for pid in spec.observed_packet_ids
            if pid in self.retracted_packets or pid in self.stale_packets
        ]
        if stale_deps:
            raise ValueError(f"STALE_DEPENDENCY_REJECTED: spec depends on retracted/stale packets {stale_deps}")

        # Reserve non-colliding receipt ID prospectively (excluding all prospective references/retractions)
        next_seq = bank.seq + 1
        next_fence = spec.fence_token
        prospective_retracted = self.retracted_packets | set(spec.supersedes)
        reserved_ids = {spec.packet_id} | set(spec.observed_packet_ids) | prospective_retracted
        receipt_id, next_counter = self._peek_next_receipt_id(reserved_ids)
        receipt = FusionPacket(
            packet_id=receipt_id,
            kind="StateReceipt",
            source_bank=f"{bank.bank_id}@{bank.base_sha256[:12]}",
            source_seq=next_seq,
            fence_token=next_fence,
            observed_packet_ids=[spec.packet_id],
            supersedes=list(spec.supersedes),
            verified_facts=[f"[Seq:{next_seq}] {delta_summary}"],
        )
        if receipt.packet_id in prospective_retracted or receipt.packet_id in spec.observed_packet_ids:
            raise ValueError(f"STALE_DEPENDENCY_REJECTED: receipt {receipt.packet_id!r} conflicts with mutation metadata")
        prospective_stale = self._compute_stale_closure(
            self.event_log + [spec, receipt],
            prospective_retracted,
            self.stale_packets,
        )
        if spec.packet_id in prospective_stale or receipt.packet_id in prospective_stale:
            raise ValueError(
                f"STALE_DEPENDENCY_REJECTED: committing {spec.packet_id!r} would transitively invalidate itself or its receipt"
            )

        # Phase 2: All checks passed -> commit counter, bank state, and event log atomically
        self._pkt_counter = next_counter
        bank.fence_token = next_fence
        bank.seq = next_seq
        bank.committed_deltas.append(f"Seq: {next_seq} | {delta_summary}")
        self.event_log.append(spec)
        self._event_ids.add(spec.packet_id)
        self.event_log.append(receipt)
        self._event_ids.add(receipt.packet_id)
        self.retracted_packets = prospective_retracted
        self.stale_packets = prospective_stale
        return receipt

    def _propagate_staleness(self) -> None:
        """Transitive invalidation against persistent retracted_packets + stale_packets."""
        self.stale_packets = self._compute_stale_closure(
            self.event_log, self.retracted_packets, self.stale_packets
        )

    def checkpoint_and_reset(self, bank_id: str) -> dict[str, Any]:
        """Mutable-Tail Checkpoint-and-Reset: flush intermediate scratch turns while keeping
        the byte-locked Turn-1 base prefix and committed Seq: 1..N deltas intact."""
        bank = self.banks[bank_id]
        flushed = len(bank.scratch_tail)
        bank.scratch_tail.clear()
        return {
            "bank_id": bank_id,
            "flushed_scratch_messages": flushed,
            "retained_seq": bank.seq,
            "fence_token": bank.fence_token,
            "base_sha256": bank.base_sha256[:12],
        }

    def _topological_events(self) -> list[FusionPacket]:
        """Deterministic Kahn topological sort by causal observed_packet_ids edges."""
        by_id = {p.packet_id: p for p in self.event_log}
        order_idx = {p.packet_id: i for i, p in enumerate(self.event_log)}
        in_deg: dict[str, int] = {p.packet_id: 0 for p in self.event_log}
        children: dict[str, list[str]] = {p.packet_id: [] for p in self.event_log}

        for p in self.event_log:
            for parent_id in p.observed_packet_ids:
                if parent_id in by_id and parent_id != p.packet_id:
                    children[parent_id].append(p.packet_id)
                    in_deg[p.packet_id] += 1

        ready = sorted([pid for pid, d in in_deg.items() if d == 0], key=lambda pid: order_idx[pid])
        ordered: list[FusionPacket] = []
        while ready:
            pid = ready.pop(0)
            ordered.append(by_id[pid])
            for cid in children[pid]:
                in_deg[cid] -= 1
                if in_deg[cid] == 0:
                    ready.append(cid)
                    ready.sort(key=lambda x: order_idx[x])

        if len(ordered) < len(self.event_log):
            seen = {p.packet_id for p in ordered}
            ordered.extend(p for p in self.event_log if p.packet_id not in seen)
        return ordered

    def render_single_conversation(self) -> str:
        """Zero-LLM Deterministic Single-Conversation Projection ordered topologically by causal edges."""
        lines = ["# Unified SPxF Conversation View (Zero-LLM Deterministic Projection)", ""]
        for pkt in self._topological_events():
            stale_tag = " [STALE]" if pkt.packet_id in self.stale_packets else ""
            parents = ", ".join(pkt.observed_packet_ids) or "ROOT"
            lines.append(
                f"- **{pkt.packet_id}**{stale_tag} (`{pkt.kind}` from `{pkt.source_bank}`, "
                f"Seq `{pkt.source_seq}`, fence `{pkt.fence_token}`, parents `{parents}`): "
                f"{'; '.join(pkt.verified_facts)}"
            )
        return "\n".join(lines) + "\n"

    def enforce_egress_guard(
        self,
        pkt: FusionPacket,
        *,
        max_bytes: int = 1536,
        strict_bridge_schema: bool = False,
        extra_blocked_patterns: list[str] | None = None,
    ) -> dict[str, Any]:
        """Deterministic outbound egress filter for hybrid local_private -> cloud handoffs.

        Validates registered provenance, allowlisted metadata, explicit allowlisted bridge
        keys (under `strict_bridge_schema=True`), rejects free-form text in `next_or_falsify`
        / `absences_or_conflicts` / `canonical_entities` by serializing ONLY the restricted
        outbound bridge envelope, and blocks prohibited patterns + byte ceilings.
        """
        try:
            self._validate_packet_metadata(pkt, check_duplicate=False)
        except ValueError as exc:
            raise PermissionError(f"EGRESS_BLOCKED: {exc}") from exc
        # Require registered origin when called on an active context set
        if self.banks:
            self._resolve_registered_zone(pkt.source_bank)

        if strict_bridge_schema:
            # Disallow smuggling confidential text via free-form fields
            if not isinstance(pkt.canonical_entities, str) or pkt.canonical_entities.strip().upper() not in ("", "NONE"):
                raise PermissionError(
                    "EGRESS_BLOCKED: free-form canonical_entities is disallowed across local_private -> cloud bridge"
                )
            if not isinstance(pkt.next_or_falsify, str) or pkt.next_or_falsify.strip().upper() not in ("", "NONE"):
                raise PermissionError(
                    "EGRESS_BLOCKED: free-form next_or_falsify is disallowed across local_private -> cloud bridge"
                )
            if not isinstance(pkt.absences_or_conflicts, str) or pkt.absences_or_conflicts.strip().upper() not in ("", "NONE"):
                raise PermissionError(
                    "EGRESS_BLOCKED: free-form absences_or_conflicts is disallowed across local_private -> cloud bridge"
                )
            if not pkt.verified_facts:
                raise PermissionError("EGRESS_BLOCKED: strict bridge packet requires at least one allowlisted fact")
            for fact in pkt.verified_facts:
                if "\n" in fact or "\r" in fact:
                    raise PermissionError("EGRESS_BLOCKED: newline characters are disallowed inside bridge facts")
                m = STRICT_BRIDGE_FACT_RE.fullmatch(fact.strip())
                if not m:
                    raise PermissionError(
                        f"EGRESS_BLOCKED: fact {fact!r} fails strict allowlisted key=value bridge schema"
                    )
                key_name = m.group(2)
                if key_name not in self.allowed_bridge_keys:
                    raise PermissionError(
                        f"EGRESS_BLOCKED: key {key_name!r} is not in allowed_bridge_keys"
                    )
            serialized = pkt.to_restricted_outbound_bridge()
        else:
            serialized = pkt.to_plain_text()

        # Scan BOTH full packet representation and restricted outbound serialization
        self._scan_outbound_text(
            pkt.to_plain_text(),
            label=f"packet {pkt.packet_id}",
            max_bytes=max_bytes,
            extra_blocked_patterns=extra_blocked_patterns,
        )
        n_bytes = self._scan_outbound_text(
            serialized,
            label=f"outbound bridge {pkt.packet_id}",
            max_bytes=max_bytes,
            extra_blocked_patterns=extra_blocked_patterns,
        )
        return {
            "allowed": True,
            "packet_id": pkt.packet_id,
            "bytes": n_bytes,
            "serialized_outbound": serialized,
        }


def mount_directory_bank(
    bank_id: str,
    directory: Path,
    bank_type: str,
    model: str,
    provider_layout: str,
    capability_card: str,
    trust_zone: str = "cloud",
    max_bytes: int = 200_000,
) -> PrefixBank:
    parts: list[str] = []
    acc = 0
    for p in sorted(directory.rglob("*")):
        if not p.is_file() or p.suffix not in (".py", ".md", ".txt", ".ts", ".js", ".json"):
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        blk = f"=== FILE: {p.relative_to(directory).as_posix()} ===\n{txt.rstrip()}\n=== END ==="
        b = len(blk.encode("utf-8"))
        if acc + b > max_bytes:
            break
        parts.append(blk)
        acc += b
    return PrefixBank(
        bank_id=bank_id,
        bank_type=bank_type,
        provider_layout=provider_layout,
        model=model,
        capability_card=capability_card,
        base_corpus="\n\n".join(parts),
        trust_zone=trust_zone,
    )


def make_openai_compat_transport(base_url: str, api_key: str) -> Callable[[PrefixBank, list[dict[str, str]]], dict[str, Any]]:
    def _send(bank: PrefixBank, messages: list[dict[str, str]]) -> dict[str, Any]:
        payload: dict[str, Any] = {"model": bank.model, "messages": messages, "max_tokens": 1024}
        if bank.model.startswith("subq-savant"):
            payload["reasoning_effort"] = "low"
        elif "gpt-6" in bank.model:
            payload["reasoning"] = {"effort": "low"}
        req = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as r:
            d = json.loads(r.read().decode("utf-8"))
        u = d.get("usage") or {}
        return {
            "prompt_tokens": int(u.get("prompt_tokens") or 0),
            "cached_tokens": int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
            "content": ((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "",
        }
    return _send
