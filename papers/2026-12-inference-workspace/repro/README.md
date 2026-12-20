# Paper 1 Public Reproduction Package (`The Inference Workspace`)

Self-contained, Python 3.11+ standard-library-only reproduction bundle for [*The Inference Workspace: Measuring, Predicting, and Increasing Sustainable Capacity Beyond a Single Context Window*](https://lab.seabrook.co/research/inference-workspace/) (DOI [`10.5281/zenodo.25335403`](https://doi.org/10.5281/zenodo.25335403)).

No third-party packages, no API keys for offline verification, and no private staging files are required.

---

## Three Distinct Levels of Evidence

| Evidence Level | Command | Cost & Time | What It Establishes |
| :--- | :--- | :---: | :--- |
| **1. Offline verification of archived measurements** | `python3 -B score.py` and `python3 -B test_repro.py` | `$0.00` (~2 s) | Re-checks Equations 1–5, rescans all `3,219` Gate A local GPU attempts (`BF16` vs. `FP8`), verifies all Gate B `132`-minute causal-refresh decisions/costs, verifies v1.4/v2 cloud and hybrid-MoE receipts, and runs causality failing controls on `causal_controller.py`. |
| **2. Fresh live provider probe (`spxf_probe.py`)** | `python3 -B spxf_probe.py --provider ...` | `$0.00` (local GPU) or pennies (cloud API) | Measures message-boundary caching (`system_prefix` vs. `multi_turn`), disjoint multi-bank survival (`K` banks), and cached-token burst throttling on any OpenAI-compatible API or local `vLLM` server today (`--dry-run` is `$0.00`). |
| **3. Independent outside reproduction** | Run `spxf_probe.py` or `feasibility_v2.py` on your own GPU or API tier | Depends on model / GPU | Tests whether the Workspace Capacity Law wall predictions and causal online retention savings hold on hardware and endpoints outside the original runs. |

---

## Quick Start (Zero Cost, Under 5 Seconds)

```sh
cd papers/2026-12-inference-workspace/repro

# 1. Verify Equations 1-5, all 3,219 Gate A GPU attempts, Gate B 132m trace, and cloud/hybrid receipts ($0.00)
python3 -B score.py

# 2. Run zero-lookahead causality failing controls, feasibility_v2 controls, dry-run probe, SHA256SUMS, privacy scan
python3 -B test_repro.py

# 3. Preview live provider probe layouts & Workspace Capacity Law math without network calls ($0.00)
python3 -B spxf_probe.py --dry-run
```

Verify checksums directly with system `shasum`:

```sh
shasum -a 256 -c SHA256SUMS
```

---

## Running Live Provider Probes (`spxf_probe.py`)

Test any OpenAI-compatible endpoint (`openai`, `subquadratic`, `openrouter`, or local `vLLM` at `http://localhost:8000/v1`):

```sh
# Local vLLM server ($0.00 API cost)
python3 -B spxf_probe.py --provider local --base-url http://127.0.0.1:8000/v1 --model your-local-model --banks 4 --tokens-per-bank 8000

# Cloud API (example: OpenAI or OpenRouter; check --dry-run first for exact token volume)
OPENAI_API_KEY="your-key" python3 -B spxf_probe.py --provider openai --model gpt-6-luna --banks 4 --tokens-per-bank 8000
```

---

## What Is Public Here vs. What Remains Off-Repo

- **Included publicly in this folder (`~1.2 MB` total):**
  - Verbatim executable stdlib code: [`feasibility_v2.py`](feasibility_v2.py) (Workspace Capacity Law & queueing predictor), [`causal_controller.py`](causal_controller.py) (strict zero-lookahead retention controller), and [`spxf_probe.py`](spxf_probe.py) (live OpenAI-compatible multi-bank probe).
  - **Gate A (`data/gate_a/`):** All `3,219` local 96 GiB Blackwell GPU attempts (`attempts_all.jsonl.gz`), `SCORE_SUMMARY.json`, `preflight.json`, `preflight_corrected.json`, `study3/` calibration, and `REPORT.md`.
  - **Gate B (`data/gate_b/`):** Complete `132`-minute `gpt-6-luna` trace (`state.json`: `15` primes, `144` foreground tasks, `32` warmers across `causal_online`, `fixed_25m`, and `passive`), `summary.json`, `predictions.json`, `protocol.json`, and `REPORT.md`.
  - **Cloud & Hybrid Capacity Receipts (`data/v14_receipts/` & `data/v2_summaries/`):** `12.94M` 4-stream sweep, `K >= 12` slots, `9.92x W` hybrid-MoE local pool, replicated TTL survival, `10.8h` `567`-call cloud trace summary, and local eviction cliff summary.
- **Not included in this compact bundle (currently in private staging):**
  - Raw per-call HTTP/SSE wire responses (`~95 MB`, primarily `gate_b` raw `~200 KB` repeated prompt echoes across `275` calls and `gate_a` `48,170` raw Prometheus scrape samples). Every attempt outcome, latency, token count, hit flag, and cost is preserved in `data/gate_a/attempts_all.jsonl.gz` and `data/gate_b/state.json`.
