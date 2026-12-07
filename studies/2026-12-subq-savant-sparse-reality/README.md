# Study 2 — `subq-savant-1.4` Sparse-Attention Reality Check (62K to 3.64M Tokens)

## Executive Summary

Across **48 planted audit tasks** in two stratified [`django/django`](https://github.com/django/django.git) arenas (**`arena_1m`** at `794,852` exact Savant tokens, 30 tasks; **`arena_3m`** at `2,882,373` exact Savant tokens, 18 tasks), **Subquadratic `subq-savant-1.4`** returned **`37/48` (`77.1%`) strict evidence-verified correct answers** — including **`31/32` (`96.9%`)** on counterbalanced opaque-ID two-hop contradiction audits (`12/12 = 100.0%` at `2.88M` exact tokens, `F1 = 0.9697`, `1/16 = 6.2%` FPR, 95% Clopper-Pearson CI `[0.2%, 30.2%]`) and **`6/16` (`37.5%`)** exact on non-tag-greppable diffuse arithmetic (`4/6 = 66.7%` at `2.88M` tokens, with `0` decoy false positives across all 16 tasks). Every correct answer also cited the exact expected opaque evidence IDs (`strict_verified_n == raw_correct_n = 37/48`).

All data in this study were collected on **December 6, 2026 UTC** (`05:33Z–06:45Z`) under strict automated build and scoring controls:

- **Zero identifier leaks & zero BGE embedding truncation:** Subsystem names, specification IDs (`DOC-<hex8>`), internal handler symbols (`_fn_<hex8>`), and commit IDs (`CHG-<hex8>`) are completely independent opaque hashes (`0/32` 4-character overlaps). Build-time failing controls verify **`0/32` one-pass substring patch hits**, **`0/32` one-hop BM25 patch hits**, **`0/32` one-hop Hybrid BGE patch hits**, and **`32/32` two-hop oracle hits**. Dense retrieval uses exact `BAAI/bge-small-en-v1.5` WordPiece token-aware chunking (`384` WordPiece window, `64` overlap, `0` chunks exceeding the `510`-WordPiece limit across `2,994` chunks on `arena_1m` and `10,909` chunks on `arena_3m`, `100.0%` corpus coverage) at a generous `top_k = 40` reading budget.
- **1-Hop RAG collapses to `0/48` (`0.0%`) strict evidence-verified accuracy:** With opaque zero-leak identifiers and zero-truncation BGE chunking, 1-hop retrieval failed completely across every tested reader. Across all four single-hop RAG arms (`claude-sonnet-5.5-hybrid-rag`, `gpt-6-luna-hybrid-rag`, `gpt-6-luna-bm25-rag`, and local `qwen3.6-35b-local-hybrid-rag`), every arm scored **`0/48` (`0.0%`) strict evidence-verified**, **`0.000` Contradiction F1 (`0/16` contradictions caught)**, and `0/16` diffuse exact. Their raw `16/48` (`33.3%`) accuracy came exclusively from answering `no_contradiction` on negative controls despite retrieving both required records on **`0/16`** of them. (Because the three 1-hop Hybrid arms share the same deterministic retriever, their shared collapse reflects a common retrieval boundary rather than three independent reader failures.)
- **2-Hop Agentic RAG rescues binary audits partially, but still trails Savant by `31.3` points overall (`p = 0.000275`):** Giving `claude-sonnet-5.5` and `gpt-6-luna` an iterative 2-hop Hybrid BGE+BM25 loop (`20 + 20 <= 40` unique chunks) lifted strict evidence-verified accuracy from **`0/48 → 22/48` (`45.8%`)** on both frontier models (`Contradiction F1 = 0.8276` for Sonnet, `0.8148` for Luna; local `qwen3.6-35b` reached `16/48 = 33.3%`, `F1 = 0.5217`). However, **every 2-hop RAG arm scored `0/16` (`0.0%`) on untagged diffuse aggregation**, and Savant beat both frontier 2-hop arms `16–1` on strict evidence-verified discordant pairs (exact two-sided McNemar `p = 0.000275`).
- **Against dense 1M full-context models on `arena_1m` (`795K` tokens):** Flagship **`gpt-6.1-terra-full-1m`** scored **`23/30` (`76.7%`)** strict (`20/20` binary, `3/10` diffuse, `0/10` FPR) vs. Savant's **`21/30` (`70.0%`)** (`19/20` binary, `2/10` diffuse, `1/10` FPR; paired McNemar `1–3`, `p = 0.625`) — at **`16.0×` higher amortized 10-query cost (`$0.2562` vs. `$0.0160`)** and **`8.7×` higher warm cost (`$0.0764` vs. `$0.0088`)**, while physically overflowing `arena_3m` (`2.88M` tokens). **`gpt-6-luna-full-1m`** scored **`14/30` (`46.7%`)** strict (`5/10 = 50.0%` false-alarm rate on counterbalanced negative controls; Savant won `8–1`, `p = 0.039`) at **`2.0×` higher amortized cost (`$0.0325`)**.
- **Endpoint Scaling & Message-Boundary Prefix Caching (`61.6K → 3.64M` exact tokens):** Cold TTFT followed a clean descriptive straight-line trend across all seven stratified tiers (**`1.332s + 21.094s/M tokens`, `R² = 0.9973`**; `n = 2` cold, `n = 3` warm per tier, except `3M` warm `n = 2` with `1` logged terminal HTTP 429). Separating the repository corpus and query across message turns (`[system, user(corpus), assistant(ack), user(question)]`) achieved **`99.8%–100.0%` automatic prefix cache hits** on every tier (whereas single-`user` suffix variation and `system`-message corpus prefixing both returned `0` cached tokens on Dec 6). Client-observed visible streaming rates reached **`154–273 tok/s`** across `61.6K–3.64M` tokens (`211.5 tok/s` warm median at `3.64M`).
- **Mandatory Reasoning Headroom (`max_tokens = 2048` vs. `8192`):** On the 10 `arena_1m` diffuse tasks run in the same session at `reasoning_effort = "low"`, **`max_tokens = 2048` starved `8/10` (`80.0%`) requests completely** (`parsed = 2/10`, median `reasoning_tokens = 2,048`, `1/10` exact), whereas **`max_tokens = 8192` parsed `10/10` (`100.0%`) cleanly** (median `reasoning_tokens = 4,933`, max `7,649`).
- **Operational Reliability Caveat:** While every Savant quality task eventually completed (`48/48`) and parsed cleanly (`48/48`), back-to-back warm queries at `2.88M` tokens triggered frequent transient `HTTP 429` TPM limits (`28/30` first-attempt OK on `arena_1m` with `8` 429 retries; `2/18` first-attempt OK on `arena_3m` with `68` 429 retries; `1` terminal 429 on scaling `3M warm #3`).

---

## Corpus Provenance, Stratification & Build Controls

- **Background corpus:** Pinned public [`django/django`](https://github.com/django/django.git) commit `5b0c26e7f6165433e212b27939e6e7940e0eb471` (`24.78M` characters across `56` git-history blocks, `678` doc files, `737` `django/` source files, and `1,367` test files). Pinning guarantees exact offline reproducibility; prior pretraining exposure of evaluated models to public Django code is unknown, so every graded fact and verdict is generated synthetically and planted inside the background text.
- **Stratified composition across scales:** Every scaling tier from `256K` through `3.85M` and both quality arenas (`arena_1m` at `3.34M` chars / `794,852` Savant tokens; `arena_3m` at `11.95M` chars / `2,882,373` Savant tokens) hold the same repository mix (~`7%` git history, `28%` docs, `28%` `django/` code, `37%` tests) so repository composition remains constant across context scales.
- **Counterbalanced binary audit design:** `arena_1m` contains `10` distinct policy templates instantiated **twice** (`10` contradictions + `10` compliant negative controls = `20` binary tasks); `arena_3m` contains `6` templates instantiated **twice** (`6` contradictions + `6` negative controls = `12` binary tasks). Each instance receives fresh natural subsystem names (e.g., `BastionLog` vs. `AegisAudit`), opaque IDs (`DOC-<hex8>`, `CHG-<hex8>`), and an opaque internal handler (`_fn_<hex8>`). Neutral `=== RECORD <id> ===` headers prevent keyword/header leakage.
- **Non-tag-greppable diffuse aggregation:** `10` distinct physical-unit operational domains on `arena_1m` and `6` on `arena_3m` scatter `8–9` merged notes (`REV-<hex8>`, `Status: merged`) using varied domain synonyms alongside `3` plausible reverted decoys (`Status: reverted`) that must be excluded. No shared initiative tag exists across notes.

| Build Control (Verified on Exact Reconstructed Text) | `arena_1m` (`795K` tok) | `arena_3m` (`2.88M` tok) |
|---|---:|---:|
| BGE WordPiece chunks (`384` max / `64` overlap / `510` hard limit) | `2,994` (`0` over limit, `100.0%` cov.) | `10,909` (`0` over limit, `100.0%` cov.) |
| Counterbalanced binary templates (`contradiction` & `no_contradiction` pairs) | `10 / 10` (`20` tasks) | `6 / 6` (`12` tasks) |
| Shared 4-char overlaps among subsystem / `DOC` / `_fn_` / `CHG` IDs | **`0 / 20`** | **`0 / 12`** |
| One-pass substring search recovering patch body from query | **`0 / 20`** | **`0 / 12`** |
| One-hop BM25 (`top_k=40`) recovering spec / patch body | `20 / 20` spec · **`0 / 20` patch** | `12 / 12` spec · **`0 / 12` patch** |
| Two-hop oracle (Hop 1 query → Hop 2 `_fn_<hex8>`) recovering both | **`20 / 20`** | **`12 / 12`** |
| One-hop BM25 (`top_k=40`) full-set recall on diffuse aggregation | `2 / 10` (`67.9%` mean note recall) | `1 / 6` (`77.8%` mean note recall) |

---

## Part A — Live Endpoint Scaling & Prefix Caching (`61.6K → 3.64M` Exact Tokens)

All scaling probes used `subq-savant-1.4` (`reasoning_effort = "low"`, `max_tokens = 1024`) with message-boundary prefix separation (`[system, user(corpus), assistant(ack), user(question)]`). Cold calls carried unique random salts (`cached_tokens = 0`); warm calls queried the same primed corpus with distinct user questions.

> **Measurement Scope Note:** Endpoint TTFT includes network transport, queueing, prefix-cache lookup, prefill, and hidden pre-content reasoning tokens (`first_token_s == first_content_s` on every streaming record because Savant does not stream reasoning text). The descriptive OLS slope (**`1.332s + 21.094s/M tokens`, `R² = 0.9973`**) characterizes observed client endpoint behavior and cannot by itself identify the underlying attention algorithm's asymptotic complexity. Visible streaming rate (`visible_stream_tok_s`) excludes hidden reasoning tokens from the numerator (`(completion_tokens - reasoning_tokens) / visible_stream_duration_s`) and reflects client-observed delivery rate rather than server-internal decode throughput.

| Tier | Exact Prompt Tokens | Cold `n` / Warm `n` | Cold TTFT p50 (Obs) | Warm TTFT p50 (Obs) | TTFT Speedup | Warm Visible Stream (p50) | Warm Cache Hit | Cold Cost\* | Warm Cost\* | Cost Drop | Terminal Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **64K** | 61,585 | 2 / 3 | 4.55s (`1.82, 7.28`) | 2.20s (`1.85, 2.20, 2.45`) | 2.06× | 210.5 tok/s | 99.8% | $0.00634 | $0.00083 | 7.6× | 0 |
| **256K** | 251,214 | 2 / 3 | 6.81s (`6.33, 7.28`) | 2.33s (`1.98, 2.33, 3.41`) | 2.92× | 272.7 tok/s | 100.0% | $0.02533 | $0.00273 | 9.3× | 0 |
| **512K** | 487,962 | 2 / 3 | 9.10s (`7.97, 10.24`) | 4.98s (`4.12, 4.98, 5.80`) | 1.83× | 208.4 tok/s | 100.0% | $0.04896 | $0.00519 | 9.4× | 0 |
| **1M** | 991,402 | 2 / 3 | 22.37s (`21.58, 23.17`) | 6.63s (`5.13, 6.63, 8.40`) | 3.38× | 173.7 tok/s | 100.0% | $0.09932 | $0.01024 | 9.7× | 0 |
| **2M** | 1,936,364 | 2 / 3 | 41.52s (`38.51, 44.52`) | 7.56s (`7.41, 7.56, 8.30`) | 5.49× | 196.4 tok/s | 100.0% | $0.19393 | $0.01965 | 9.9× | 0 |
| **3M** | 2,883,852 | 2 / 2† | 63.85s (`56.45, 71.25`) | 11.86s (`9.81, 13.92`) | 5.38× | 154.0 tok/s | 100.0% | $0.28867 | $0.02921 | 9.9× | **1**† |
| **3.85M** | 3,642,872 | 2 / 3 | 77.45s (`77.14, 77.77`) | 22.99s (`22.65, 22.99, 26.10`) | 3.37× | 211.5 tok/s | 100.0% | $0.36460 | $0.03671 | **9.9×** | 0 |

*\*Savant costs are rate-derived from API token usage (`$0.10/1M` uncached input, `$0.01/1M` cached input, `$0.50/1M` output), not provider invoices.*
*†Scaling `3M warm #3` exhausted retry backoff on an upstream `HTTP 429` TPM limit and is retained in `savant-1.4-scaling.jsonl` (`status="error"`) rather than dropped.*

### Prefix-Cache Boundary Finding

Controlled diagnostic probes run on December 6 (`64K` tier) established a critical operational requirement for `subq-savant-1.4` prefix caching:
- **Single-`user` suffix variation** (`[system, user(corpus + question_i)]`, 6/6 calls) and **`system`-message corpus prefixing** (`[system(corpus), user(question_i)]`, 2/2 calls) both returned **`cached_tokens = 0` (`0.0%`)** in our December 6 probes.
- **Multi-turn message-boundary separation** (`[system, user(corpus), assistant("Repository corpus loaded..."), user(question_i)]`) immediately achieved **`99.8%–100.0%` `cached_tokens`** across every scaling tier (`64K → 3.64M`) and both quality arenas (`arena_1m` `99.97%`, `arena_3m` `99.99%`). Operators deploying `subq-savant-1.4` should place static corpora in a dedicated prior `user` turn followed by a fixed `assistant` acknowledgment and send varying queries in the final `user` turn.

---

## Part B — Quality & Cost–Accuracy Pareto Frontier

Every task is scored under **two explicit rules**:
1. **Raw Accuracy (`overall_accuracy`):** Answer verdict / integer delta & count match ground truth (and for positive contradictions, both gold IDs are cited).
2. **Strict Evidence-Verified Accuracy (`strict_verified_accuracy`):** Requires **both** the right answer **and** the exact expected evidence ID set on **every** task — including `no_contradiction` negative controls (requiring both `DOC-<hex8>` and `CHG-<hex8>` to prove the system actually inspected the pair rather than guessing `no` from missing chunks!) and diffuse aggregations.

### 1. Combined 48-Task Comparison (`arena_1m` [795K] + `arena_3m` [2.88M])

| System / Arm (All 48 Tasks) | Mode / Budget | Raw Acc | **Strict Verified** | Binary Strict (`n=32`) | Diffuse Exact (`n=16`) | Contradiction F1 | Neg-Ctrl FPR `[95% CI]` | 1st-Try OK | Warm Med Lat | Amort. 10-Q Cost\* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`subq-savant-1.4`** | Sparse Full-Ctx | **77.1%** (37/48) | **77.1% (37/48)** | **96.9% (31/32)** | **37.5% (6/16)** | **0.9697** | 6.2% `[0.2%, 30.2%]` | 30/48† | 11.77s | $0.0284‡ |
| **`claude-sonnet-5.5-agentic-rag`** | 2-Hop BGE+BM25 (≤40) | 52.1% (25/48) | **45.8% (22/48)** | 68.8% (22/32) | 0.0% (0/16) | 0.8276 | 6.2% `[0.2%, 30.2%]` | 48/48 | 4.69s | $0.0539 |
| **`gpt-6-luna-agentic-rag`** | 2-Hop BGE+BM25 (≤40) | 56.2% (27/48) | **45.8% (22/48)** | 68.8% (22/32) | 0.0% (0/16) | 0.8148 | 0.0% `[0.0%, 20.6%]` | 48/48 | 3.87s | **$0.0026** |
| `qwen3.6-35b-local-agentic-rag` | Local 2-Hop RAG (≤40) | 43.8% (21/48) | **33.3% (16/48)** | 50.0% (16/32) | 0.0% (0/16) | 0.5217 | 6.2% `[0.2%, 30.2%]` | 48/48 | 16.18s | $0.0000§ |
| `claude-sonnet-5.5-hybrid-rag` | 1-Hop BGE+BM25 (40) | 33.3% (16/48) | **0.0% (0/48)** | 0.0% (0/32) | 0.0% (0/16) | 0.0000 | 0.0% `[0.0%, 20.6%]` | 48/48 | 2.13s | $0.0454 |
| `gpt-6-luna-hybrid-rag` | 1-Hop BGE+BM25 (40) | 33.3% (16/48) | **0.0% (0/48)** | 0.0% (0/32) | 0.0% (0/16) | 0.0000 | 0.0% `[0.0%, 20.6%]` | 48/48 | **2.02s** | $0.0017 |
| `gpt-6-luna-bm25-rag` | 1-Hop Pure BM25 (40) | 33.3% (16/48) | **0.0% (0/48)** | 0.0% (0/32) | 0.0% (0/16) | 0.0000 | 0.0% `[0.0%, 20.6%]` | 48/48 | 2.10s | $0.0017 |
| `qwen3.6-35b-local-hybrid-rag` | Local 1-Hop RAG (40) | 33.3% (16/48) | **0.0% (0/48)** | 0.0% (0/32) | 0.0% (0/16) | 0.0000 | 0.0% `[0.0%, 20.6%]` | 48/48 | 9.99s | $0.0000§ |

*\*Amortized 10-query cost = `(cold_mean_cost + 9 × warm_mean_cost) / 10` using separate `n = 3` uncached cold probes per arena for Savant (`$0.08163` on `1M`, `$0.29087` on `3M`) and first-call cold writes for dense 1M arms.*
*†Savant logged `8` transient HTTP 429 retries across `2` tasks on `arena_1m` (`28/30` first-attempt OK) and `68` transient HTTP 429 retries across `16` tasks on `arena_3m` (`2/18` first-attempt OK); all `48/48` tasks succeeded cleanly upon retry.*
*‡Combined Savant amortized cost averages the `1M` (`$0.01605`) and `3M` (`$0.05572`) arenas; see per-arena tables below for exact operational comparisons.*
*§Local GPU `$0.0000` reflects external API fees only and excludes local GPU compute and BGE indexing overhead (`1.4s` on 1M, `5.1s` on 3M).*

### 2. `arena_1m` (~795K Savant / ~810K OpenAI Tokens, 30 Tasks)

| System / Arm (`arena_1m`, `n=30`) | Mode | Raw Acc | **Strict Verified** | Binary Strict (`n=20`) | Diffuse Exact (`n=10`) | Contradiction F1 | Neg-Ctrl FPR `[95% CI]` | Warm Med Lat | Warm Cost / Q | Amort. 10-Q Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`gpt-6.1-terra-full-1m`** | Dense 1M Full-Ctx | **76.7%** (23/30) | **76.7% (23/30)** | **100.0% (20/20)** | **30.0% (3/10)** | **1.0000** | 0.0% `[0.0%, 30.9%]` | 3.83s | $0.0764 | $0.2562 |
| **`subq-savant-1.4`** | Sparse Full-Ctx | **70.0%** (21/30) | **70.0% (21/30)** | **95.0% (19/20)** | 20.0% (2/10) | **0.9524** | 10.0% `[0.3%, 44.5%]` | 5.96s | **$0.0088** | **$0.0160** |
| `claude-sonnet-5.5-agentic-rag` | 2-Hop BGE+BM25 (≤40) | 53.3% (16/30) | 50.0% (15/30) | 75.0% (15/20) | 0.0% (0/10) | 0.8421 | 10.0% `[0.3%, 44.5%]` | 4.78s | $0.0541 | $0.0541 |
| `gpt-6-luna-full-1m` | Dense 1M Full-Ctx | 46.7% (14/30) | 46.7% (14/30) | 65.0% (13/20) | 10.0% (1/10) | 0.6957 | **50.0%** `[18.7%, 81.3%]` | 3.61s | $0.0153 | $0.0325 |
| `gpt-6-luna-agentic-rag` | 2-Hop BGE+BM25 (≤40) | 56.7% (17/30) | 43.3% (13/30) | 65.0% (13/20) | 0.0% (0/10) | 0.8235 | 0.0% `[0.0%, 30.9%]` | 3.90s | **$0.0026** | **$0.0026** |
| `qwen3.6-35b-local-agentic-rag` | Local 2-Hop RAG (≤40) | 40.0% (12/30) | 33.3% (10/30) | 50.0% (10/20) | 0.0% (0/10) | 0.4286 | 10.0% `[0.3%, 44.5%]` | 17.13s | $0.0000 | $0.0000 |
| `claude-sonnet-5.5-hybrid-rag` | 1-Hop BGE+BM25 (40) | 33.3% (10/30) | **0.0% (0/30)** | 0.0% (0/20) | 0.0% (0/10) | 0.0000 | 0.0% `[0.0%, 30.9%]` | 2.27s | $0.0454 | $0.0454 |
| `gpt-6-luna-hybrid-rag` | 1-Hop BGE+BM25 (40) | 33.3% (10/30) | **0.0% (0/30)** | 0.0% (0/20) | 0.0% (0/10) | 0.0000 | 0.0% `[0.0%, 30.9%]` | 2.15s | $0.0017 | $0.0017 |
| `gpt-6-luna-bm25-rag` | 1-Hop Pure BM25 (40) | 33.3% (10/30) | **0.0% (0/30)** | 0.0% (0/20) | 0.0% (0/10) | 0.0000 | 0.0% `[0.0%, 30.9%]` | **2.01s** | $0.0017 | $0.0017 |
| `qwen3.6-35b-local-hybrid-rag` | Local 1-Hop RAG (40) | 33.3% (10/30) | **0.0% (0/30)** | 0.0% (0/20) | 0.0% (0/10) | 0.0000 | 0.0% `[0.0%, 30.9%]` | 10.41s | $0.0000 | $0.0000 |

### 3. `arena_3m` (2.88M Exact Savant Tokens, 10,909 BGE Chunks, 18 Tasks — Beyond Every 1M Dense Window)

| System / Arm (`arena_3m`, `n=18`) | Mode | Raw Acc | **Strict Verified** | Binary Strict (`n=12`) | Diffuse Exact (`n=6`) | Contradiction F1 | Neg-Ctrl FPR `[95% CI]` | Warm Med Lat | Warm Cost / Q | Amort. 10-Q Cost |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`subq-savant-1.4`** | Sparse 3M Full-Ctx | **88.9%** (16/18) | **88.9% (16/18)** | **100.0% (12/12)** | **66.7% (4/6)** | **1.0000** | 0.0% `[0.0%, 45.9%]` | 12.32s | $0.0296 | $0.0557 |
| `gpt-6-luna-agentic-rag` | 2-Hop BGE+BM25 (≤40) | 55.6% (10/18) | 50.0% (9/18) | 75.0% (9/12) | 0.0% (0/6) | 0.8000 | 0.0% `[0.0%, 45.9%]` | 3.73s | **$0.0026** | **$0.0026** |
| `claude-sonnet-5.5-agentic-rag` | 2-Hop BGE+BM25 (≤40) | 50.0% (9/18) | 38.9% (7/18) | 58.3% (7/12) | 0.0% (0/6) | 0.8000 | 0.0% `[0.0%, 45.9%]` | 4.52s | $0.0535 | $0.0535 |
| `qwen3.6-35b-local-agentic-rag` | Local 2-Hop RAG (≤40) | 50.0% (9/18) | 33.3% (6/18) | 50.0% (6/12) | 0.0% (0/6) | 0.6667 | 0.0% `[0.0%, 45.9%]` | 14.60s | $0.0000 | $0.0000 |
| `claude-sonnet-5.5-hybrid-rag` | 1-Hop BGE+BM25 (40) | 33.3% (6/18) | **0.0% (0/18)** | 0.0% (0/12) | 0.0% (0/6) | 0.0000 | 0.0% `[0.0%, 45.9%]` | 1.99s | $0.0454 | $0.0454 |
| `gpt-6-luna-hybrid-rag` | 1-Hop BGE+BM25 (40) | 33.3% (6/18) | **0.0% (0/18)** | 0.0% (0/12) | 0.0% (0/6) | 0.0000 | 0.0% `[0.0%, 45.9%]` | **1.92s** | $0.0017 | $0.0017 |
| `gpt-6-luna-bm25-rag` | 1-Hop Pure BM25 (40) | 33.3% (6/18) | **0.0% (0/18)** | 0.0% (0/12) | 0.0% (0/6) | 0.0000 | 0.0% `[0.0%, 45.9%]` | 2.24s | $0.0018 | $0.0018 |
| `qwen3.6-35b-local-hybrid-rag` | Local 1-Hop RAG (40) | 33.3% (6/18) | **0.0% (0/18)** | 0.0% (0/12) | 0.0% (0/6) | 0.0000 | 0.0% `[0.0%, 45.9%]` | 9.15s | $0.0000 | $0.0000 |

### 4. Exploratory Paired Comparisons (Exact Two-Sided McNemar, Unadjusted)

All comparisons below pair `subq-savant-1.4` against each baseline on identical shared tasks inside the two fixed corpora. These are exploratory, unadjusted item-level tests rather than population generalizations.

| Comparison (`subq-savant-1.4` vs. Baseline) | Shared `n` | Raw Discordant (Savant–Other) | Raw Exact `p` | **Strict Discordant (Savant–Other)** | **Strict Exact `p`** |
|---|---:|---:|---:|---:|---:|
| vs. All four 1-hop RAG arms (Hybrid & BM25) | 48 | `22–1` | `0.000006` | **`37–0`** | **`< 10⁻¹¹`** |
| vs. `claude-sonnet-5.5-agentic-rag` (2-Hop) | 48 | `13–1` | `0.001831` | **`16–1`** | **`0.000275`** |
| vs. `gpt-6-luna-agentic-rag` (2-Hop) | 48 | `11–1` | `0.006348` | **`16–1`** | **`0.000275`** |
| vs. `qwen3.6-35b-local-agentic-rag` (2-Hop) | 48 | `17–1` | `0.000145` | **`22–1`** | **`0.000006`** |
| vs. `gpt-6-luna-full-1m` (Dense 1M) | 30 | `8–1` | `0.039062` | **`8–1`** | **`0.039062`** |
| vs. `gpt-6.1-terra-full-1m` (Dense 1M) | 30 | `1–3` | `0.625000` | `1–3` | `0.625000` |

---

## Part C — Error Analysis, Diffuse Recall & Headroom Ablation

### 1. Why Every Architecture Struggled on Untagged Diffuse Aggregation (and Why Savant Still Led)

Removing exact machine tags (`#TAG`) turned diffuse aggregation into a genuine long-context exhaustion test for **both** sparse and dense attention:
- **Zero decoy false positives on `subq-savant-1.4` (`0` across all 16 tasks):** Savant never mistook a `Status: reverted` decoy or a wrong domain note for a merged event. Every miss was an omission of 1–6 scattered notes out of 8–9. Across all 16 diffuse tasks, Savant achieved the highest mean diffuse evidence recall (**`68.9%`**, `6/16` exact — including `4/6 = 66.7%` exact at `2.88M` tokens).
- **Dense 1M comparison (`arena_1m`):** Frontier dense **`gpt-6.1-terra-full-1m`** achieved `60.6%` mean diffuse evidence recall (`3/10` exact, `0` false positives); **`gpt-6-luna-full-1m`** achieved `50.7%` (`1/10` exact).
- **2-Hop RAG ceiling (`0/16` exact):** Even with `top_k <= 40` token-aware BGE+BM25 chunks across two hops, **`claude-sonnet-5.5-agentic-rag`** reached `55.6%` mean diffuse evidence recall (`0/16` exact) and **`gpt-6-luna-agentic-rag`** reached `31.7%` (`0/16` exact). Top-K retrieval cannot guarantee complete recall of 8–9 synonym-varied records scattered across `2,994–10,909` chunks.

### 2. Savant's Single Binary Miss (`arena_1m_nocontra_13`)

On counterbalanced opaque-ID binary audits, `subq-savant-1.4` scored **`31/32` (`96.9%`)** (`19/20` on `arena_1m`, `12/12 = 100.0%` on `arena_3m`). Its sole binary error occurred on `arena_1m_nocontra_13` (`BastionLog`, compliant `append_only_ledger` instance: `DOC-f5ed10b2` → `_fn_6af1a790` → `CHG-89ddd110`): Savant retrieved `BastionLog`'s correct spec `DOC-f5ed10b2` but cross-wired it to the counterbalanced contradictory twin `AegisAudit`'s patch `CHG-646ba7c0` inside the same arena. This demonstrates why counterbalancing identical policy templates within the same arena is essential — `gpt-6-luna-full-1m` suffered `5/10` (`50.0%`) false alarms under the exact same counterbalancing, whereas Savant suffered `1/16` (`6.2%`).

### 3. Matched Headroom Ablation (`max_tokens = 2048` vs. `8192` on `arena_1m` Diffuse, `n = 10`)

Both regimes ran in the **same UTC session** (`05:50Z–06:37Z`, Dec 6, 2026) at `reasoning_effort = "low"` on all `10/10` `arena_1m` diffuse tasks:

| Regime (`arena_1m` Diffuse, `n=10`) | Completed | Parsed Rate | Diffuse Exact | Median / Max Reasoning Tok | Median Latency | Mean Cost\* | Failure Mode |
|---|---:|---:|---:|---:|---:|---:|---|
| **Baseline (`low`, `max_tokens=8192`)** | `10/10` | **100.0% (`10/10`)** | 20.0% (`2/10`) | `4,933` / `7,649` | 27.30s | $0.01750 | `0` truncations; omissions only |
| **Ablation (`low`, `max_tokens=2048`)** | `10/10` | **20.0% (`2/10`)** | 10.0% (`1/10`) | `2,048` / `2,048` | 14.83s | $0.01608 | **`8/10` (`80%`) empty-content starvation** |

*Note on `reasoning_effort` settings:* All tasks in this benchmark ran at `reasoning_effort = "low"`. Current Subquadratic documentation notes that `"medium"` is accepted upstream as an alias for `"high"`.

---

## Operational Economics & Practical Trade-Offs

1. **Break-even vs. `claude-sonnet-5.5` 2-Hop Agentic RAG:**
   - On **`arena_1m` (`795K` tokens):** Savant costs `$0.0816` cold and `$0.0088` warm (`$0.0160`/q amortized over 10 queries) vs. Sonnet 2-hop at `$0.0541`/q — breaking even after just **`1.6` queries** (`3.37×` cheaper at 10 queries) while delivering **`+20.0` pts higher strict accuracy** (`70.0%` vs. `50.0%`).
   - On **`arena_3m` (`2.88M` tokens):** Savant costs `$0.2909` cold and `$0.0296` warm (`$0.0557`/q amortized over 10 queries) vs. Sonnet 2-hop at `$0.0535`/q — breaking even at **`10.9` queries** (`0.96×` at 10 queries, `1.81×` cheaper per warm query thereafter) while delivering **`+50.0` pts higher strict accuracy** (`88.9%` vs. `38.9%`).
2. **Dense 1M Frontier Alternative (`gpt-6.1-terra-full-1m`):** On `arena_1m`, `gpt-6.1-terra` matched or slightly edged Savant (`23/30` vs. `21/30`, `p = 0.625`) with faster warm latency (`3.83s` vs. `5.96s`) and `30/30` first-attempt reliability — at **`16.0×` higher 10-query amortized cost** (`$0.2562` vs. `$0.0160`) and **`8.7×` higher warm cost**, and it cannot fit `2.88M` tokens at all.
3. **Production Deployment Requirements for `subq-savant-1.4`:**
   - Use **multi-turn message-boundary separation** (`user(corpus) -> assistant(ack) -> user(question)`) to guarantee `99.8%–100.0%` prefix caching.
   - Set **`max_tokens >= 8192`** at `reasoning_effort = "low"` on synthesis/aggregation workloads (even `4096` would truncate over half of our `arena_1m` diffuse tasks, whose median hidden reasoning was `4,933` tokens!).
   - Plan for **TPM rate-limit pacing & exponential retry backoff** at multi-million-token scales (`2/18` first-attempt OK on back-to-back `2.88M` warm queries before retry recovery).

---

## Charts & Reproducibility Artifacts Included

![Savant 1.4 Stratified Endpoint Scaling & Message-Boundary Cache Savings](charts/drop2_01_scaling_and_cache.png)

![Amortized 10-Query Cost vs. Strict Evidence-Verified Accuracy (arena_1m)](charts/drop2_02_pareto_1m.png)

![All 48 Planted Tasks: 1-Hop RAG vs. 2-Hop Agentic RAG vs. Savant 1.4](charts/drop2_03_48task_dividing_line.png)

![Arena 1M vs. Arena 3M & Operational Headroom Requirements](charts/drop2_04_1m_vs_3m_plot_twist.png)

- Publication PNGs: `charts/drop2_01_scaling_and_cache.png`, `charts/drop2_02_pareto_1m.png`, `charts/drop2_03_48task_dividing_line.png`, `charts/drop2_04_1m_vs_3m_plot_twist.png`
- `charts/01_savant_ttft_scaling.svg` — Cold vs. warm TTFT plotted on true numeric token axis (`61.6K → 3.64M`) with raw observations & linear OLS fit (`R² = 0.9973`)
- `charts/02_savant_throughput_and_cache_cost.svg` — Cold vs. warm rate-derived cost per query (`61.6K → 3.64M`, log scale)
- `charts/03_savant_output_tps.svg` — Client-observed visible streaming rate (`tok/s`, excluding hidden reasoning tokens) across `61.6K → 3.64M`
- `charts/04_pareto_cost_vs_accuracy_1m.svg` — Amortized 10-query cost vs. strict evidence-verified accuracy on `arena_1m`
- `charts/05_pareto_latency_vs_accuracy_1m.svg` — Warm median latency vs. strict evidence-verified accuracy on `arena_1m`
- `charts/06_task_breakdown_1m.svg` — Strict accuracy, diffuse recall, and contradiction F1 across all arms on `arena_1m` (including BM25)
- `charts/07_task_breakdown_3m.svg` — Strict accuracy, diffuse recall, and contradiction F1 across all arms on `arena_3m` (including BM25)
- `run_study2.py`, `run_followups.py`, `subq_bench/*.py`, `representative_examples/*.json` — Complete sanitized collector, token-aware BGE/BM25 retrieval engine, and one full request/response pair per arm.

```bash
# 1. Re-score all raw runs offline (verifies built-in failing controls, regenerates scored.json & SVGs)
python3 score.py --tasks tasks.jsonl --runs-dir runs --out-json scored.json --charts-dir charts

# 2. Replay live against Subquadratic's API (exact message-boundary caching & schema)
export SUBQ_API_KEY="your-key"
python3 replay.py --mode scaling --tiers 64K 256K 1M
python3 replay.py --mode tasks --arena arena_1m --limit 4
```
