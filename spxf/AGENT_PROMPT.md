# SPxF Coding-Agent Implementation Specification (`AGENT_PROMPT.md`)

This file is an executable engineering specification for coding agents (Claude Code, Codex, Cursor, Windsurf, Antigravity, etc.) tasked with integrating **Staged Prefix Fusion (`SPxF`)** into a user's application. Read [`GUIDE.md`](GUIDE.md) and [`quickstart.py`](quickstart.py) alongside this file before proposing architecture changes.

---

## Phase 1: Mandatory Go / No-Go Codebase Audit (Before Writing Code)

Inspect the target repository and answer these six questions from evidence in the codebase:

1. **Corpus & Context Profile:** What reference material (docs, specs, SDKs, codebases, logs) is repeatedly consulted? Measure approximate token size (`bytes / 4`).
2. **Mutation Profile:** Which data is read-only/slow-changing (`frozen` candidates) vs. mutated per turn (`mutable-tail` candidates)? Are there concurrent writers?
3. **Query Profile:** Are user queries predominantly narrow symbol/keyword lookups, exact tabular aggregations, or broad cross-document synthesis/audits?
4. **Provider & Hardware Constraints:** What inference backend is used (`OpenAI`, `Anthropic`, `Google`, `Subquadratic`, `OpenRouter`, or local `vLLM`/`SGLang`/`llama-server`)? Identify:
   - Native window $W$ and any pricing cliffs (e.g., `272K` `2x` multiplier)
   - Prefix caching message layout (`system_prefix` vs. `multi_turn`)
   - Cached-read quota weight ($\alpha_{\text{read}} \in \{0.0, 0.1, 1.0\}$) and idle TTL
   - Local GPU KV pool $M_{\text{pool}}$ and interactive concurrency cap (`<= 4–8` slots)
5. **Trust Zones:** Does every bank stay inside one trust domain (`cloud` only or `local_private` only), or must `local_private` data coordinate with external `cloud` banks?
6. **Go / No-Go Verdict:**
   - **STOP and recommend `0` warm banks** if the app only runs one-off queries, narrow symbol/grep lookups, exact SQL/CSV lookups, or templated boilerplate parsing. Build Stages 1–3A (local BM25 + typed queries + compact passage co-read) instead of paying cold priming overhead.
   - **PROCEED with SPxF** only if the app hits a real trigger: recurring broad prose/code consultation, `>272K` pricing cliff, stable reference corpus paired with mutable session state, local-GPU multi-bank workspace expansion (`>1x W`), or hybrid local-private + public-cloud banks.

Present the audit summary, proposed bank partition map, chosen Stage-4 topology (`A`, `B`, `C`, or `D`), and cost/latency boundary to the user before editing application files.

---

## Phase 2: Required Architectural Components

When implementing SPxF, include every layer relevant to the target app (you may import or adapt [`papers/2026-12-staged-prefix-fusion/repro/runtime/spxf_runtime.py`](../papers/2026-12-staged-prefix-fusion/repro/runtime/spxf_runtime.py) and [`papers/2026-12-inference-workspace/repro/causal_controller.py`](../papers/2026-12-inference-workspace/repro/causal_controller.py)):

### 1. Bank Builder & Manifest (`frozen` + `mutable-tail`)
- Scrub secrets/credentials/local user paths before packing bank text.
- Prefix every bank at byte 0 with a unique 512-char leading header:
  ```text
  [SPXF_BANK=<bank_id> EPOCH=<epoch>]
  === STRUCTURAL CAPABILITY CARD ===
  <concise scope summary>
  === END CAPABILITY CARD ===
  ```
- Assert zero 512-char prefix collisions across mounted banks.
- Pin SHA-256 digests for all source files and for each bank's locked base bytes.
- Size `frozen` banks below provider pricing cliffs (`~120K–145K` content tokens for `272K`-cliff APIs) and keep total resident tokens `<= 85%–90%` of local GPU $M_{\text{pool}}$.
- Use the verified provider message-boundary adapter (`system_prefix` vs. `multi_turn`). Never hardcode `system_prefix` without verifying `cached_tokens > 0` on the target endpoint.
- On source file change inside a `frozen` bank: increment ONLY that bank's `EPOCH`, emit a `RebaseReceipt` superseding packets from the prior epoch, and re-prime lazily on next query (leaving all other $K - 1$ banks warm).

### 2. Local Pre-Filter Front Door (Stages 1, 2, 3A)
- **Stage 1 (`$0`):** Local BM25 / symbol / metadata index over the workspace.
- **Stage 2 (if tabular metadata exists):** Restricted typed relational plan (`filter`, `group_by`, `count`, `sum`, `list`, `argmax`) executed in deterministic host code and checked by a semantic auditor that explicitly knows the executor's output format.
- **Stage 3A (`24–28 KB` compact co-read):** Feed top local passages first; instruct the model to emit `UNRESOLVED: insufficient_scope` whenever local snippets cannot guarantee completeness or omit referenced definitions. Escalate to Stage 4 only on `UNRESOLVED` or mechanical stall (`Strict T5`).

### 3. Stage-4 Consultation Topology & Handoff Contract
- Choose the simplest matching topology (`A`: hub-and-spoke / `Strict T5` stall gate; `B`: co-creation dialogue/executor split; `C`: `.tsv` map-reduce joined in Python; `D`: parallel Phase A recall → `$0` verbatim quote check → parallel Phase B `±12`-line verifier).
- Cap parallel fanout to respect local GPU slot deadlines (`<= 4–8` workers on single GPU) and provider rolling-60s `T_TPM` reservations.
- **Within a shared trust domain (*Answer Substitution* anti-substitution contract):**
  - NEVER pass `"status": "OK"` opaque conclusion tables without inline source text to a downstream editing/decision agent.
  - Use candidate field names (`candidate_claims` / `candidate_rows`, `cited_evidence`, `trust: "HYPOTHESIS"`).
  - Require every specialist claim to travel alongside verbatim source `lines` (`±12`-line excerpts on large banks), checked deterministically at `$0` by host code against the pinned bank text before delivery to the coordinator.
  - Recommend testing the chosen coordinator model with [`papers/2026-12-answer-substitution/repro/replay.py`](../papers/2026-12-answer-substitution/repro/replay.py) (`--limit 4 --max-usd 0.30`) to check for zero-read conformity.
- **Across `local_private -> cloud` boundaries (*Staged Prefix Fusion* egress contract):**
  - NEVER include raw source quotes or free-form prose in outbound cloud packets.
  - Enforce `RESTRICTED_BRIDGE_PACKET` (`allowlisted key=value` facts only, `<= 1,536` bytes total outbound payload, regex scrub for secrets/PII/paths, registered `source_bank` validation, zero outbound HTTP calls on rejection).

### 4. Mutable-Tail State Safety & Residency Controls
- Tag every committed mutation sequentially (`Seq: 1..N`).
- Enforce all 5 pre-commit guards atomically before mutating bank state:
  1. Valid metadata + unique `packet_id`
  2. Source SHA-256 / epoch freshness
  3. Strict integer CAS (`expected_target_seq == bank.seq`)
  4. Nondecreasing `fence_token >= bank.fence_token`
  5. No retracted or transitively stale dependencies in `observed_packet_ids` / `supersedes`, and no self-invalidating closure
- Provide `checkpoint_and_reset()` to flush `scratch_tail` back onto the locked Turn-1 base without busting Turn-1 cache warmth.
- Render conversation/event history using deterministic causal topological sort (no LLM transcript summarizer on the critical path).
- Enforce the **Abort-on-Zero-Cache breaker** (`cached_tokens == 0` or transport error halts keep-warm loops immediately) and anchor refresh timers strictly to `request_start_ts` (using `CausalOnlineController` for intermittent cloud workloads, or `passive` for local/short workloads).
- For multi-process production services, document and implement: distributed commit locks, pre-dispatch TPM reservation/refund, authenticated caller `source_bank` identity, full outbound chat-history scanning, and `[RETRACTED]` UI badging on directly retracted packets.

---

## Phase 3: Mandatory Automated Failing-Control Tests (Zero Paid Spend)

Do NOT consider the integration complete until an offline `$0.00` test suite verifies every applicable control below and passes:

1. **Prefix collision control:** Duplicate leading 512 chars across two banks raises `ValueError`.
2. **Cache-hit layout check:** Mock or probed Turn-2 request on a `frozen` bank hits the exact locked Turn-1 prefix (`cached_tokens > 0`).
3. **Abort-on-Zero-Cache control:** Injecting `cached_tokens == 0` and injecting `TimeoutError` both trip `keepwarm_halted` and prevent further calls (`calls == 1`).
4. **Stage 3A routing control:** Localized prompt exits at Stage 3A (`0` bank calls); broad prompt returning `UNRESOLVED: insufficient_scope` escalates to Stage 4.
5. **Quote-grounding control (within trust zone):** Fabricated or altered quote line in a `SpecialistBrief` is rejected by the `$0` host verifier before reaching the coordinator.
6. **Single-bank `EPOCH` rebase control:** Updating one file bumps only that bank's `EPOCH`, keeps sibling banks warm, and causes commits depending on prior-epoch packets to fail atomically.
7. **5-check causal commit controls:** Invalid kind, stale CAS, `bool` CAS (`False`), regressed `fence_token`, and retracted/stale dependency all fail with zero state mutation (`seq`, `fence_token`, `committed_deltas`, `event_log` unchanged).
8. **Zero-call egress control (if hybrid `local_private -> cloud`):** Unallowlisted key, free-form field smuggling, secret/path regex hit, payload `>1,536 B`, schema downgrade, and smuggled packet text in `query` all raise `PermissionError` with `0` outbound transport calls.
