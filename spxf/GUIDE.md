# Staged Prefix Fusion (`SPxF`): Engineering & Integration Guide

**Author:** Andrew Seabrook (Seabrook Lab)  
**Covers:** [The Inference Workspace](https://lab.seabrook.co/research/inference-workspace/) · [Staged Prefix Fusion](https://lab.seabrook.co/research/staged-prefix-fusion/) · [Answer Substitution in Multi-Agent Systems](https://lab.seabrook.co/research/answer-substitution/)  
**Reference Code:** [`spxf/quickstart.py`](https://github.com/seablab/research/blob/main/spxf/quickstart.py) · [`spxf_runtime.py`](https://github.com/seablab/research/blob/main/papers/2026-12-staged-prefix-fusion/repro/runtime/spxf_runtime.py) · [`causal_controller.py`](https://github.com/seablab/research/blob/main/papers/2026-12-inference-workspace/repro/causal_controller.py) · [`spxf_probe.py`](https://github.com/seablab/research/blob/main/papers/2026-12-inference-workspace/repro/spxf_probe.py)

This document is the practical engineering manual for integrating **Staged Prefix Fusion (`SPxF`)** into an application over unmodified hosted APIs (`OpenAI`, `Anthropic`, `Google`, `Subquadratic`, `OpenRouter`) or local inference engines (`vLLM`, `SGLang`, `llama-server`). It distills the three companion papers into concrete sizing formulas, message layouts, execution stages, handoff schemas, concurrency guards, and failing-control tests.

> **Using a coding agent to integrate SPxF?** Point your agent at this file plus [`spxf/AGENT_PROMPT.md`](https://github.com/seablab/research/blob/main/spxf/AGENT_PROMPT.md) and [`spxf/quickstart.py`](https://github.com/seablab/research/blob/main/spxf/quickstart.py).

---

## 1. Go / No-Go Decision Matrix: Start at Zero Warm Banks

SPxF is a staged cascade, not an instruction to keep everything warm in KV cache. Start with `0` warm banks (local lexical/symbol index + deterministic code + compact passage co-read) and add warm prefix banks only when your workload triggers one of the regimes below:

| Workload Pattern | Start Here (`0` Warm Banks) | Signal to Add `SPxF` | Recommended SPxF Configuration | Measured Trade-Off |
| :--- | :--- | :--- | :--- | :--- |
| **Narrow symbol lookup, exact catalog math, or boilerplate monorepo** | Local BM25 / `ripgrep` + deterministic Python scripts (Stages 1–3A). | **None for these queries.** Do not wake warm banks. | Keep Stages 1–3A in front so narrow turns exit locally in `<50 ms` to `~3 s`. | Grep+BM25 beat SPxF by `46.45x` cost on sparse needles (`Exp 6`); Python + search beat warm banks by `6.5x` cost on a `7.2M` templated monorepo (`99.63%` boilerplate). |
| **Single-window session crossing pricing cliffs (`300K–950K` tok)** | Monolithic single prompt (`<= 1M`). | Prompt crosses a retroactive cliff (e.g., OpenAI `>272K` `2x` multiplier), or growing chat tail degrades cache/cost. | Split into `<272K` `frozen` banks (`~120K–145K` tok each) + `mutable-tail` **Checkpoint-and-Reset**. | `-47.06%` usage cost (`Exp 5D`, trading `3.44x` median latency); `99.982%` Turn-1 reuse after reset (`4–18` turn payback). |
| **Recurring or latency-sensitive audits over unindexed prose (`1M–4M+` tok)** | Agentic file search for one-off `1–2` query exploration. | Search latency (`64–128 s`), low corpus visibility (`<2%` lines read), or missed paraphrase rules become unacceptable. | **Unified 5-Stage Cascade + Topology D** (`~120K–145K` `frozen` banks, `$0` quote check, `±12`-line Phase B verifier). | `18/18` paired latency wins (`4.13x–4.79x` faster, `p = 7.63e-06`), `2.61x` lower p90 tail, `78.42%` vs. `74.78%` Micro-F1, `-40%` warm bank calls vs. always-warm SPxF. |
| **Interactive coding / malleable apps with stable reference corpora** | Plain file search for isolated tickets. | Session mutates active files while repeatedly consulting large SDKs, docs, or design specs (or mid-tier coder stalls on cross-file bugs). | **Topology A (`Strict T5` stall gate)** or **Topology B (Co-Creation Split, as in Tornus)**: `frozen` reference banks + single-writer `mutable-tail` working bank. | Cheap reader (`Luna`) + frontier editor (`Terra`) cuts cost/fix `2.74x–4.34x` vs. frontier full context; keeps `71.7%` of easy runs zero-bank. |
| **Local GPU / Apple Silicon workspace beyond native window $W$** | Single-window local inference. | Need `3x–11x` native context window $W$ resident at `$0` external API cost without re-prefilling on every turn. | Local `vLLM` / `SGLang` (`--enable-prefix-caching --kv-cache-dtype fp8`), disjoint `frozen` + `mutable-tail` banks, **concurrency cap `<= 4–8` slots**. | `11.05x W` (`452K` on `40K` dense `qwen3-32b-fp8`) and `9.92x W` (`2.60M` on hybrid `qwen3.6-35b`) on one `96 GiB` GPU. |
| **Private codebase + public cloud SDKs** | Local-only model. | Local repo cannot leave premises, while huge public docs/SDKs benefit from cloud models. | `local_private` bank + `cloud` banks bridged strictly via **`RESTRICTED_BRIDGE_PACKET`** (`<= 1,536 B`, allowlisted `key=value` only). | `99.982%` smaller outbound payload (`88 B` vs. `484 KB` local vault), zero raw source egress (`18/18` bypasses blocked with `0` calls). |

**Cold-start amortization rule:** Priming $K$ warm banks costs money and wall time upfront. Only pay cold priming when you expect recurring consultations over the same prepared corpus (`N* = 2` queries to beat repriced cold map-reduce; `N* = 274` warm queries to amortize `19`-bank cold prime against cheap single-shot search). For a one-off query on a corpus you will never query again, use search.

---

## 2. Capacity Sizing & Pre-Deployment Probing

Following [*The Inference Workspace*](https://lab.seabrook.co/research/inference-workspace/), before writing application orchestration code, measure four hardware and provider constants that govern your workspace ceiling $C(K)$:

1. **Physical KV Pool ($M_{\text{pool}}$):** Total KV-cache token capacity on your GPU/cluster (on local `vLLM`, visible in server startup logs). Exceeding $M_{\text{pool}}$ by even `3.1%` causes a **`43x–61x` eviction cliff** as oldest banks silently fall back to cold prefill. Always budget `<= 85%–90%` of $M_{\text{pool}}$.
2. **Cached-Read Quota Weight ($\alpha_{\text{read}}$):** What fraction of a cached prefix hit counts against your rolling 60-second input-token rate limit (`ITPM`):
   - **Local GPU (`vLLM`, `SGLang`, `llama-server`) and Anthropic:** $\alpha_{\text{read}} = 0.0$ (cached reads do not burn TPM quotas; physical KV memory and batch slots bind instead).
   - **Google Gemini Standard PayGo:** $\alpha_{\text{read}} \approx 0.1$ (cached reads count at reduced weight).
   - **OpenAI and Subquadratic:** $\alpha_{\text{read}} = 1.0$ (cached reads still consume full ITPM quota even when billed at `90%–95%` off; keep rolling 60s usage below `T_TPM`).
3. **Effective Keepalive Horizon ($\tau_{\text{keep}}$):** Provider cache idle TTL (commonly `~5 min` on standard cloud tiers, `~25–60 min` on extended-retention tiers, `infinite` until LRU eviction on local GPUs). **Always anchor timers to `request_start_ts`, never completion time**, because long generations eat into the provider's sliding clock.
4. **Interactive Burst Width ($w$):** Number of banks queried simultaneously. Even when `14` banks fit cleanly in local GPU KV memory, firing `2K` simultaneous bursts saturates batch decode/prefill slots and spikes interactive latency past **`4–8` concurrent banks**. Cap concurrent local fanout (`max_workers = 4` by default on a single GPU).

### Concrete Bank Sizing Defaults

- **OpenAI / OpenRouter models with a `272K` cliff:** Pack `120K–145K` content tokens per `frozen` bank. This leaves ample headroom for system instructions, query text, and output tokens strictly below the `272K` `2x` multiplier.
- **Long-context sparse models (`subq-savant-1.4`, `4.19M` window):** Pack `250K–3.2M` tokens per bank depending on corpus granularity and `T_TPM` headroom (`4` streams held `12.94M` tokens at `99.996%` warm).
- **Local single GPU (`vLLM`):** Pass `--enable-prefix-caching --kv-cache-dtype fp8`. On dense GQA models (`qwen3-32b-fp8`), `FP8` KV nearly doubles usable pool (`231K -> 452K` tokens on `96 GiB`). Hybrid linear/full-attention MoE models (`qwen3.6-35b-a3b-fp8`, `20 KiB/tok`) pack `12.8x` denser than dense `BF16` (`256 KiB/tok`), holding `2.60M` warm tokens (`13` banks) on one `96 GiB` GPU.

### Measure Your Endpoint Before Writing App Code

Run the repo's zero-dependency probe against your target endpoint to verify which message layout actually yields `cached_tokens > 0`:

```sh
cd papers/2026-12-inference-workspace/repro
python3 -B spxf_probe.py --dry-run
# Live local vLLM ($0.00):
python3 -B spxf_probe.py --base-url http://localhost:8000/v1 --model <your-model> --banks 3 --tokens-per-bank 16000
```

---

## 3. Bank Architecture, Prefix Layouts & Updates

Every SPxF workspace partitions state into **$K$ addressable prefix banks** of two strict types:

### 3.1 `frozen` Banks vs. `mutable-tail` Banks

- **`frozen` banks (read-only reference partitions):** Hold stable corpora (standards, SDKs, API docs, non-edited repository modules, knowledge bases). Each consultation sends `[frozen_prefix, ephemeral_query]` as a fresh call without appending the assistant's reply back onto the bank. Because the prefix never mutates, cache reuse stays `99.3%–99.996%` across hundreds of turns.
- **`mutable-tail` banks (single-writer append-only working state):** Hold active session state, live code edits, or evolving plans. Pair a **byte-locked Turn-1 base snapshot** with an append-only list of committed deltas tagged sequentially (`Seq: 1`, `Seq: 2`, ..., `Seq: N`) plus a disposable `scratch_tail`.
  - **Why `Seq: 1..N` tags are mandatory:** Explicit sequence tags prevent overwrite-order confusion over long prompts (raising overwrite-tracking accuracy from `43.3%` to `88.3%`, `p = 3.5e-06`, while cutting hidden reasoning tokens `3x–10x`).
  - **Single-writer rule:** Never let two concurrent writers mutate the same `mutable-tail` bank. Assign separate partitions or Git worktrees to parallel writers.
  - **Checkpoint-and-Reset:** When `scratch_tail` bloats or `mutable-tail` approaches a pricing cliff (`272K`), flush `scratch_tail` (and optionally fold superseded deltas) back onto the still-warm byte-locked Turn-1 base (`checkpoint_and_reset()` in `spxf_runtime.py`). A `500K -> 250K` reset pays back its one-time rewrite in `4` turns at a `0.10x` cached-read rate (`9` turns at `0.05x`).

### 3.2 Mandatory Prefix Layout Invariants

Every bank MUST enforce three build-time and wire-time rules:

1. **Secret scrubbing & SHA-256 pinning:** Scrub credentials, private keys, tokens, and host paths before packing any bank. Record the SHA-256 digest of every packed file and of the serialized locked prefix (`base_sha256`).
2. **Unique 512-character leading header (Byte-0 Divergence):** Many prefix-cache routers hash the first `256–512` characters (or first block of tokens) to pick a cache slot or replica. Stamp every bank at byte 0 with:
   ```text
   [SPXF_BANK=<bank_id> EPOCH=<epoch>]
   === STRUCTURAL CAPABILITY CARD ===
   <concise manifest of what files/topics live inside this bank>
   === END CAPABILITY CARD ===
   ```
   Assert at mount time that `len({b.locked_base_text[:512] for b in banks}) == len(banks)`. If two banks share identical leading instructions before their corpus diverges, routers can alias or evict them against each other.
3. **Provider Message-Boundary Adapter (`system_prefix` vs. `multi_turn`):**
   - **`system_prefix` layout** (OpenAI, Anthropic, Gemini): Place the system rule and locked base corpus in message 0 (`role: "system"`), followed by deltas and the ephemeral user query.
   - **`multi_turn` layout** (Subquadratic, many local `vLLM` chat templates): Keep a short `role: "system"` prompt, lock the heavy base corpus in Turn-1 `role: "user"` + a deterministic synthetic `role: "assistant"` acknowledgment (`"Bank <id> indexed (epoch=<e>)."`), then append deltas and the ephemeral query.
   - *Tip:* Putting a `200K`-token corpus in `role: "system"` on a `multi_turn`-cached engine silently yields `cached_tokens == 0`. Always verify with `spxf_probe.py` and keep the **Abort-on-Zero-Cache breaker** enabled.

### 3.3 Updating Changed Files Without Busting the Whole Workspace

Because KV caching is strictly left-to-right, modifying bytes inside a `frozen` bank invalidates only that bank:

- **Infrequent or batch updates (isolated single-bank `EPOCH` bump):** Compare current file SHA-256 digests against each bank's manifest. If files inside `B04` changed, increment *only* `B04`'s header (`[SPXF_BANK=B04 EPOCH=2]`), emit a `RebaseReceipt` superseding packets derived from `B04@EPOCH=1` (so downstream writers cannot commit stale work), and mark `B04` unprimed. The other $K - 1$ banks remain `100%` warm; `B04` re-primes lazily on its next actual query (`1/K` of workspace cost).
- **Hot turn-by-turn edits (`mutable-tail` overlay):** Do not re-prime a `145K` `frozen` bank on every keystroke. Append active edits as `Seq: N` deltas in the `mutable-tail` working bank (which overrides the frozen snapshot during synthesis) until the edits stabilize, then fold them into a batch `EPOCH` bump.

---

## 4. Implementing the 5-Stage Execution Cascade

In [*Staged Prefix Fusion*](https://lab.seabrook.co/research/staged-prefix-fusion/), cheap local stages sit in front of warm banks so simple requests never consume bank latency or quota:

```text
Incoming request
  -> Stage 1: Local lexical / symbol / schema index + SHA-256 digest check ($0, ~15-50 ms)
       |--> Structured catalog matched? -> Stage 2: Typed plan compiler -> Python host exec -> Semantic auditor
       |      |--> Auditor approves? -> Stage 5 (seal & return)
       |      |--> Compiler rejects / Auditor vetoes? -> Stage 3A
       |--> Prose / symbol hits -> Stage 3A: Compact passage co-read (24-28 KB)
              |--> Complete cited answer? -> Stage 5 (seal & return)
              |--> UNRESOLVED: insufficient_scope? -> Stage 4: Warm Prefix Banks (Topology A / B / C / D)
                                                         -> Stage 5: Seal digests, 5-check causal commit, project thread
```

### Stage-by-Stage Engineering Contract

1. **Stage 1 (Local Index, `$0`):** Build an in-memory BM25 + inverted term index plus any symbol tables or structured metadata catalogs extracted from the corpus. Check pinned file SHA-256 digests (triggering single-bank `EPOCH` bumps if needed).
2. **Stage 2 (Audited Typed Relational Compiler, optional if your app has tabular metadata):**
   - Never ask an LLM to count, sum, or group rows in prose. Have a small model compile the question into a restricted JSON relational plan (`filter`, `group_by`, `count`, `sum`, `list`, `argmax`), or return `compiler_rejected` (`UNSUPPORTED`) if free-text nuance is required.
   - Execute the plan in deterministic Python over read-only tables.
   - Run a small semantic auditor check (seeing the original question, table schema, compiled plan, **and exact executor output-formatting rules**) before returning; vetoed plans fall through to Stage 3A.
3. **Stage 3A (Compact Passage Co-Read, `24–28 KB` budget):**
   - Pack the top `24–28 KB` of Stage 1 passages into a single prompt.
   - Instruct the model strictly: answer with verbatim citations if the passages completely establish the answer, OR emit `UNRESOLVED: insufficient_scope` if cross-document completeness or missing definitions are required.
   - In `Gate D`, Stage 3A resolved `11/12` narrow lookups in `3.22 s` median (`$0.0106`) with `0` false early exits on broad corpus audits, cutting warm bank calls `40%–71%`.
4. **Stage 4 (Warm Prefix Bank Consultation: Pick One Topology):**
   - **Topology A (Hub-and-Spoke / `Strict T5` Stall Gate):** Best for coding and interactive problem-solving agents. A `mutable-tail` coordinator works locally first and queries `frozen` repo/SDK banks either on Turn 1 (`Eager`) or only after a test failure, edit failure, or multi-turn search stall (`Strict T5`).
   - **Topology B (Co-Creation Split):** Best for interactive design/building tools (used in **Tornus**). Keep user brainstorming in a tiny fast dialogue bank and send only approved specs to a heavy multi-million-token executor bank.
   - **Topology C (`.tsv` Map-Reduce):** Best for cross-corpus structured extraction. Broadcast one column schema across $K$ `frozen` banks in parallel and join the returned `.tsv` rows in deterministic Python code (avoiding prose list-merging collapse).
   - **Topology D (Two-Phase Recall-then-Precision Discovery):** Best for whole-corpus prose/policy/compliance audits.
     - *Phase A:* Query all $K$ `frozen` banks in parallel (capped by local slot governor if self-hosted) asking each bank to nominate candidate sections with exact verbatim quotes.
     - *`$0` Host Quote Filter:* Deterministically check that every quoted substring actually exists in its cited source file/section; drop hallucinated quotes and `BORDERLINE` noise at `$0`.
     - *Phase B:* Verify surviving candidates in parallel using **`±12`-line compact windows** around each matched quote (`Direct Compact`, cutting verifier input tokens `50.04%` at matched/higher F1).
   - *Routing warning (`Exp E`):* If your banks carry explicit domain tags (e.g., `billing`, `auth`, `ui`), use **Stage 3B** targeted subset routing (`1–3` banks). If banks are untagged contiguous shards, skip zero-context LLM routers (which recalled only `37.63%` of required banks) and fan out directly across all $K$ banks in Stage 4.
5. **Stage 5 (Artifact Sealing, Causal Commits & Deterministic Projection):**
   - For read-only answers: seal a JSON receipt pinning corpus/prompt SHA-256 digests, cited section IDs, and verbatim quote span hashes so offline `reopen()` can audit integrity later.
   - For state mutations: run all 5 deterministic pre-commit guards (§6) before appending `Seq: N` to the `mutable-tail` bank, then render the updated thread via deterministic topological sort (`render_single_conversation()`).

---

## 5. Cross-Bank Handoff & Trust-Boundary Contracts

The single most dangerous failure mode in multi-agent / multi-bank apps happens when a specialist bank hands a summary to a downstream coordinator. [*Staged Prefix Fusion*](https://lab.seabrook.co/research/staged-prefix-fusion/) and [*Answer Substitution*](https://lab.seabrook.co/research/answer-substitution/) establish **two opposite rules depending on whether the handoff crosses a trust boundary**:

### 5.1 Rule A: Within a Shared Trust Domain (Preventing Answer Substitution)

**Do NOT assume that giving a downstream coordinator `read_file` or code-execution tools protects it from an erroneous specialist summary.** In *Answer Substitution* (`1,128` sessions across `5` model families), handing `GPT-6.1 Terra` an erroneous JSON brief stamped `"status": "OK"` dropped exact accuracy from `24/24` (`100%`) solo to `4/24` (`16.7%`, `p = 1.91e-06`), overriding the contradicting source files it had already read into its own transcript in `15/20` misses.

Two separate failure modes require two concrete schema changes on every within-domain `SpecialistBrief`:

1. **Use candidate framing (fixes skipped retrieval):** Omit authoritative stamps (`"status": "OK"`, `"VERIFIED"`). Name fields `candidate_rows` / `candidate_claims` and `cited_evidence`, and stamp `trust: "HYPOTHESIS"` until machine-checked.
2. **Inline explicit `claim` premises beside verbatim quoted `lines` (fixes post-retrieval override):** Do not return bare `path:line` pointers alone. Place the specialist's inferred rule (`claim`) directly alongside verbatim source lines (`lines`, bounded to `±12`-line windows on large banks) and run a `$0` host substring check verifying the quoted lines appear verbatim in the source file. In *Answer Substitution*, this drove strictly pre-edit override from `25/173` (`B_opaque`) and `29/211` (`B_schema_only`) to **`0/117` (`0.0%`)** across all 8 contributing cohorts.

#### Recommended Within-Domain JSON Handoff Schema

```json
{
  "packet_id": "BRIEF-0042",
  "kind": "SpecialistBrief",
  "source_bank": "sdk_auth@a1b2c3d4e5f6",
  "source_seq": 0,
  "trust": "HYPOTHESIS",
  "candidate_claims": [
    {
      "claim": "Fallback token refresh requires HMAC-SHA256 header when mode == 'legacy'.",
      "cited_evidence": [
        {
          "file": "auth/refresh.py",
          "first": 41,
          "last": 52,
          "lines": [
            "def validate_refresh(req, mode):",
            "    if mode == 'legacy':",
            "        return verify_hmac_sha256(req.headers)"
          ]
        }
      ]
    }
  ],
  "absences_or_conflicts": "No retry backoff rule found in auth/refresh.py; check gateway/limits.py."
}
```

**Two explicit limits to keep in mind:**
- **Errors of omission:** Verbatim inline quotes let the coordinator catch *errors of commission* (a specialist misreading a cited line), not *errors of omission* (a specialist failing to mention a conflicting file elsewhere in a large partition).
- **Model-dependent zero-read conformity:** Formatting alone is not a guarantee on every model (`Claude Sonnet 5.5` still skipped target reads `0/24` and propagated `14/24` traps under `B_combined`). Test your chosen coordinator model with the *Answer Substitution* 4-task live smoke harness (`papers/2026-12-answer-substitution/repro/replay.py --limit 4 --max-usd 0.30`) before deploying it with cheaper specialist readers.

### 5.2 Rule B: Across `local_private -> cloud` Trust Boundaries

**Never place raw source quotes or free-form prose in packets crossing from a private local bank to an external cloud API.** Instead, enforce a transport-layer egress guard (`enforce_egress_guard()` in `spxf_runtime.py`) BEFORE the HTTP call:

- Fail closed if `source_bank` is unrecognized or malformed.
- Serialize strictly to `RESTRICTED_BRIDGE_PACKET`, omitting free-form fields (`canonical_entities`, `absences_or_conflicts`, `next_or_falsify`).
- Allow ONLY strict `key=value` facts whose keys appear in an explicit application allowlist (`allowed_bridge_keys`), with zero newlines.
- Scan both the raw packet AND the combined outbound query against secret/PII/path regexes and a hard aggregate byte ceiling (default `1,536` bytes), blocking any attempt to smuggle raw `FUSION_PACKET` or `RESTRICTED_BRIDGE_PACKET` text inside the plain `query` string.

Inline verbatim quoting is strictly for **within a trust domain** or **inbound** (public cloud SDK bank → private local coordinator).

---

## 6. Concurrency Guards, Refresh & Production Hardening

### 6.1 Five Mandatory Pre-Commit State Guards (`Exp D`)

Never let end-of-session tests lull you into skipping per-turn commit guards. In `Exp D`, unguarded policies finished `4/4` episodes passing final Turn-14 tests while silently admitting `12` corrupted intermediate states ("Green Final Test Illusion"). Before mutating any `mutable-tail` bank, execute all five deterministic checks atomically (zero partial side effects on rejection):

1. **Metadata & Duplicate ID check:** Valid `packet_id`, `kind`, `trust`, integer `source_seq`/`fence_token`, and `packet_id` not already in `event_log`.
2. **Source SHA-256 freshness check:** Reject packets referencing a superseded bank epoch or modified file digest.
3. **Compare-and-Swap (`CAS`):** Require `spec.expected_target_seq == target_bank.seq` (strict integer check; reject booleans).
4. **Monotonic fencing token:** Require `spec.fence_token >= target_bank.fence_token` (blocks zombie workers after lease loss/timeout).
5. **Transitive retraction / staleness check:** Reject if any ID in `observed_packet_ids` is already retracted or transitively stale, if any ID in `supersedes` does not exist or is already retracted, or if committing the spec would transitively invalidate itself or its receipt.

After committing, append a `StateReceipt` (`Seq: N`) and render the unified view via **zero-LLM deterministic Kahn topological sort** (`render_single_conversation()` in `spxf_runtime.py`). Compared against an LLM transcript summarizer with the exact same guards, deterministic projection achieved identical `0`-corruption safety at **`2.46x` faster median turn latency** (`7.35 s` vs. `18.10 s`) and zero summarizer truncation.

### 6.2 Refreshing & Resilience Controls

- **Abort-on-Zero-Cache Circuit Breaker:** On every expected warm query or keep-warm ping, inspect `usage.prompt_tokens_details.cached_tokens`. If `cached_tokens == 0` (or a transport error occurs), immediately trip `bank.keepwarm_halted = True` so a misconfigured header or evicted replica never loops silently burning cold-prefill bills.
- **Strictly Causal Online Refresh (`causal_controller.py`):** When sessions have intermittent bursts and idle periods on cloud TTL endpoints, replace blind periodic pings with `CausalOnlineController` (from *The Inference Workspace*). It uses strictly past access timestamps (`t_obs <= now_s`, zero future lookahead), anchors deadlines to `request_start_s + H`, computes a Bayesian hit probability against the `c_warm / (c_miss - c_warm)` break-even ratio, and cools dormant banks automatically (cutting warmers `72%` at `76/76` foreground hits in Gate B).
- **When to stay `passive`:** On short sessions, local GPUs (`alpha_read = 0`, zero TTL), or cloud endpoints exhibiting unpinned multi-replica eviction near capacity, skip background keepalives and rely on organic hits.
- **Leader-Gated Cold Priming:** When multiple concurrent requests hit an unprimed bank (`w > 1`), hold followers behind a single-flight lock while one leader primes the bank so you pay `1x` cold prefill instead of `w x`.

### 6.3 Production Hardening: Reference Runtime vs. Caller Responsibilities

The repo's 701-line [`spxf_runtime.py`](https://github.com/seablab/research/blob/main/papers/2026-12-staged-prefix-fusion/repro/runtime/spxf_runtime.py) is a clean single-process reference runtime. If you deploy SPxF in a multi-process or multi-tenant production service, add the five caller-layer protections in the right column:

| Concern | Handled in `spxf_runtime.py` | Caller Must Add for Multi-Process Production |
| :--- | :--- | :--- |
| **Prefix layout & byte-0 headers** | Enforced on `mount_bank()` + `build_messages()`. | Persist bank manifests & SHA-256 digests in durable storage; single-flight leader lock on cold prime. |
| **Atomic CAS & fencing** | In-process atomic pre-validation + commit. | Wrap cross-bank commits in a DB transaction or distributed lease lock (e.g., Postgres / etcd / Redis Redlock). |
| **Quota (`ITPM` / `RPM`) pacing** | Rolling-60s post-call window check. | Pre-dispatch token reservation + settlement refund (see `gate_d/spxf_cascade.py` Decimal ledger pattern) so concurrent workers cannot overshoot `T_TPM`. |
| **Local-to-cloud egress guard** | Strict `RESTRICTED_BRIDGE_PACKET` + regex/byte ceiling on `query` and `bridge_packet`. | Authenticate caller `source_bank` identity from trusted session state (not caller-supplied strings) and inspect full outbound chat history / tool outputs before dispatch. |
| **Retraction display in thread projection** | Marks transitive dependents `[STALE]`. | Also badge directly retracted root packets `[RETRACTED]` in user-facing UIs and archive immutable packet copies. |

---

## 7. Mandatory Acceptance Tests Before Shipping

Every SPxF integration (whether written by a human engineer or a coding agent) must pass these **8 automated failing controls** at `$0.00` offline before pointing at paid production traffic:

1. **Byte-0 divergence test:** Mounting two banks with identical leading 512 characters MUST fail closed.
2. **Cache-hit layout check:** Verify via `spxf_probe.py` (or mock transport matching your provider's exact caching rules) that Turn 2 on a `frozen` bank reports `cached_tokens > 0` and `>= 90%` prefix reuse.
3. **Abort-on-Zero-Cache breaker test:** Inject `cached_tokens == 0` AND a `TimeoutError`; confirm `keepwarm_halted` flips to `True` and subsequent pings execute `0` transport calls.
4. **Stage 3A escalation control:** Feed (a) a localized question answerable from `24 KB` top passages (`0` bank calls) and (b) a whole-corpus question returning `UNRESOLVED: insufficient_scope` (escalates to Stage 4).
5. **Within-zone quote verification control:** Inject a fabricated quote into a `SpecialistBrief` and verify your `$0` host filter rejects it before synthesis.
6. **Single-bank `EPOCH` rebase control:** Modify one file in `bank_A`; confirm `bank_A.epoch` increments, `bank_B` remains warm (`cached_tokens > 0`), and packets grounded in `bank_A@EPOCH=1` are rejected as stale on `commit_mutation()`.
7. **5-check causal commit failing controls:** Verify unchanged bank state (`seq`, `fence_token`, `committed_deltas`, `event_log`) on bad packet kind, CAS mismatch, bool CAS (`False`), regressed `fence_token`, and retracted/transitive-stale `observed_packet_ids`.
8. **Zero-call egress guard (if hybrid `local_private -> cloud`):** Verify unallowlisted keys, free-form fields, secrets/paths, oversize payloads (`>1,536 B`), schema downgrade attempts, and smuggled packet strings in `query` ALL raise `PermissionError` with **`0` outbound transport calls**.

Run the working reference implementation and all tests right now:

```sh
cd spxf
python3 -B quickstart.py
python3 -B test_quickstart.py
```
