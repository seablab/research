# Technical Brief: The Inference Workspace

**Andrew Seabrook** · Seabrook Lab · December 18, 2026  
**Full Paper:** [lab.seabrook.co/research/inference-workspace](https://lab.seabrook.co/research/inference-workspace/) · **DOI:** [`10.5281/zenodo.25335403`](https://doi.org/10.5281/zenodo.25335403) · **Code & Repro:** [`papers/2026-12-inference-workspace/repro/`](https://github.com/seablab/research/tree/main/papers/2026-12-inference-workspace/repro)

---

## Problem

Long-lived LLM applications treat a model's single-call context window $W$ as the upper bound on warm working memory. In practice, holding $K$ disjoint, byte-immutable prefix banks warm simultaneously over standard APIs or local inference engines creates a multi-bank **inference workspace** $C(K)$ that can far exceed $W$, until one of four hard physical or policy walls binds: physical KV-cache memory ($M_{\text{pool}}$), slot ceiling ($K \cdot W_{\text{eff}}$), cached-token rate-limit accounting ($\alpha_{\text{read}}$), or interactive batch-slot queueing.

## Experiment

This paper formulates the **Workspace Capacity Law** (`Eq. 1–5`), a queueing-aware local wall predictor (`feasibility_v2.py`), and a strictly causal, zero-lookahead online cache-refresh controller (`causal_controller.py`), then evaluates them across three regimes:

1. **Local 96 GiB Blackwell GPU (`Gate A`, `3,219` live local requests, `$0.00` API spend):** Pure dense GQA (`qwen3-32b-fp8`, `W = 40,960`) comparing `BF16` (`256 KiB/tok`) vs. `FP8` (`128 KiB/tok`) KV cache across `16` prospective `(profile, alpha, burst_width)` conditions, contrasted against hybrid linear/full-attention MoE (`qwen3.6-35b-a3b-fp8`, `20 KiB/tok`, `12.8x` denser KV).
2. **Cloud Multi-Bank Scaling & `10.8`-Hour Sustained Trace (`subq-savant-1.4` `4.19M` window + `OpenAI`):** Characterizing `12.94M` 4-stream sweep, `K >= 12` disjoint slots, $\alpha_{\text{read}} = 1.0$ cached-ITPM throttling, and unpinned replica routing near capacity.
3. **Causal Online Retention (`Gate B`, `gpt-6-luna`, `132` minutes, `$1.0146` metered):** Head-to-head live evaluation of `causal_online` (zero future knowledge, hard causality boundary) against `fixed_25m` periodic pings and `passive` no-keepalive across `15` primes, `144` foreground tasks (`76` calls/policy), and `32` warmers.

## Measured Results

| Experiment (Measured, Not Projected) | Key Finding | Boundary / Caveat |
| :--- | :--- | :--- |
| **Local 96 GiB Dense GPU (`Gate A`, `3,219` requests)** | `FP8` KV nearly doubled usable pool (`231,424 -> 452,608` tok = **`11.05x W`** across `14` warm banks). `feasibility_v2.py` predicted **`16/16` binding walls** (`13/16` exact-$K$ p95, `15/16` median, MAE `0.0625`). | Burst concurrency still queue-chokes past `4–8` banks under interactive deadlines; exceeding VRAM by `3.1%` triggers a `43x–61x` eviction cliff. |
| **Hybrid MoE vs. Pure Dense KV Density** | `qwen3.6-35b-a3b-fp8` (`20 KiB/tok`) held `2.60M` warm tokens (`9.92x W`, `13` banks) on the same 96 GiB GPU (`12.8x` denser than dense `BF16`). | Dense GQA remains VRAM-bound until `FP8` KV flips it toward queueing. |
| **Cloud Multi-Bank Scaling (`subq-savant-1.4`)** | Held `12,939,392 / 12,939,888` (`99.996%`) warm across `4` disjoint streams (`3.1x W`) and `12/12` disjoint slots. | Because cached reads consume full ITPM ($\alpha_{\text{read}} = 1.0$), `90%` invoice discounts still trap cloud workspace scale; lifting $\alpha_{\text{read}}$ to `0.1` models a `7.84x` ceiling increase where $M_{\text{pool}}$ is non-binding (projected, not live-measured on cloud). |
| **Causal Online Refresh (`Gate B`, `132` min, `gpt-6-luna`)** | `causal_online` matched `fixed_25m` at **`76/76` (`100%`) foreground hits** using **`7` vs. `25` warmers (`-72%`)** and cut total cost **`-32.38%`** vs. `passive` (`70/76` hits). | Evaluated on one `132`-minute bimodal arrival trace (`gpt-6-luna`); multi-hour non-stationary production workloads remain to be tested. |

## Scope and Limitations

- **Measured vs. projected:** Local `11.05x W` / `9.92x W` pools, `16/16` wall predictions, `12.94M` 4-stream cloud sweep, and `-72%` Gate B warmer savings are directly measured. Cloud `7.84x–10x` capacity lifts under $\alpha_{\text{read}} = 0.1$ are analytical projections conditioned on non-binding provider KV memory $M_{\text{pool}}$.
- **Black-box cloud routing:** On hosted APIs, unpinned multi-replica routing can cause cache misses even below nominal TPM limits (`10.8h` cloud trace near `0.981` load).

## What You Can Run Today

The public reproduction bundle at [`papers/2026-12-inference-workspace/repro/`](https://github.com/seablab/research/tree/main/papers/2026-12-inference-workspace/repro) uses Python 3.11+ standard library only (`0` third-party packages):

```sh
git clone https://github.com/seablab/research.git
cd research/papers/2026-12-inference-workspace/repro
python3 -B score.py        # Level 1 ($0.00, ~2s): Equations 1-5, 3,219 Gate A attempts, Gate B trace, cloud receipts
python3 -B test_repro.py   # Zero-lookahead causality failing controls, feasibility_v2 controls, SHA256SUMS, privacy scan
python3 -B spxf_probe.py --dry-run   # Preview live OpenAI-compatible multi-bank provider probe ($0.00)
```

- **Level 1 (Offline verification):** Runs at `$0.00` across all `3,219` Gate A local attempts, Gate B's full `132`-minute `state.json`, and v1.4/v2 cloud summaries.
- **Level 2 (Live probe):** `spxf_probe.py` measures message-boundary caching, multi-bank survival, and burst throttling on any local `vLLM` server (`$0.00`) or OpenAI-compatible cloud API.
- **Archived off-repo:** Only raw uncompressed per-call HTTP SSE wire responses (`~95 MB`) remain archived off-repo to keep `git clone` fast; every attempt record, token/latency receipt, prediction, and summary in the paper is public here.

## Next Question

On cloud endpoints that already bill cached reads at `0.05x–0.10x`, is $\alpha_{\text{read}} = 1.0$ TPM accounting an intentional HBM/KV-bandwidth safeguard or an inherited token-limiter default, and how does `feasibility_v2.py`'s local wall predictor behave on multi-GPU tensor-parallel or Apple Silicon unified-memory deployments? Feedback and independent probe runs are welcome via [`seablab/research` Issues](https://github.com/seablab/research/issues).
