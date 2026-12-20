# Paper 3 Public Reproduction Package (`Answer Substitution in Multi-Agent Systems`)

Self-contained, Python 3.11+ standard-library-only reproduction bundle for [*Answer Substitution in Multi-Agent Systems: Compiled Conclusions, Pre-Edit Retrieval, and Inline Provenance*](https://lab.seabrook.co/research/answer-substitution/) (DOI [`10.5281/zenodo.25397729`](https://doi.org/10.5281/zenodo.25397729)).

No external packages, no API keys for offline verification, and no private staging files are required to inspect, re-score, or run live replays of the constructed-trap benchmark.

---

## Three Distinct Levels of Evidence

This bundle explicitly separates three things that are not interchangeable:

| Evidence Level | Command | Cost & Time | What It Establishes |
| :--- | :--- | :---: | :--- |
| **1. Offline re-scoring of archived outputs** | `python3 -B score.py` and `python3 -B test_repro.py` | `$0.00` (~3 s) | Confirms that all `1,016` archived randomized sessions grade identically from their raw submitted plans and tool traces via independent execution of all `16` public Python service modules (`1,296` plans/world), and that every reported table, pre-edit timing count, and p-value follows from the released archive. |
| **2. Fresh live model calls** | `python3 -B replay.py ...` | `~$0.05–$0.30` (4-task smoke) or `~$0.16–$2.50` / 24-task arm | Tests whether a current model endpoint reproduces the failure mode and intervention effect under documented prompts, tools, and budget caps today. |
| **3. Independent outside reproduction** | Run `replay.py` on a fresh endpoint or author non-overlapping tasks outside the 4 apps | Depends on author / model | Tests whether the phenomenon survives outside the original workflow and outside the `4` hand-authored four-service applications (`harbor`, `studio`, `rail`, `gallery`). |

---

## Quick Start (Zero Cost, Under 10 Seconds)

From the root of `seablab/research`:

```sh
cd papers/2026-12-answer-substitution/repro

# 1. Re-score all 1,016 archived randomized sessions from scratch ($0.00, stdlib only)
python3 -B score.py

# 2. Run positive + failing controls, sandbox checks, zero-leakage checks, SHA-256 manifest, and privacy scan
python3 -B test_repro.py

# 3. Inspect exact prompts, handoff payloads, and tool schema without making network calls ($0.00)
python3 -B replay.py --dry-run --arms U_unaided B_opaque B_schema_only B_evidence_strict B_combined --limit 2
```

To verify cryptographic checksums directly with system `shasum`:

```sh
shasum -a 256 -c SHA256SUMS
```

---

## Running Fresh Live Model Calls (`replay.py`)

`replay.py` talks to any OpenAI-compatible `/chat/completions` endpoint (OpenRouter, OpenAI, or a local `vLLM` / `SGLang` / `llama-server` instance) using the exact system prompt, user prompt, `work` tool schema, and isolated read-only inspection sandbox (`inspect_worker.py`) from Paper 3.

### Quick 4-task smoke comparison (1 task per application: `harbor`, `studio`, `rail`, `gallery`)

```sh
OPENROUTER_API_KEY="your-key" python3 -B replay.py \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-env OPENROUTER_API_KEY \
  --model openai/gpt-6.1-terra \
  --arms U_unaided B_opaque B_evidence_strict \
  --limit 4 \
  --max-usd 0.50 \
  --out live_smoke_results.json
```

### Local OpenAI-compatible GPU server (`$0.00` API cost)

```sh
python3 -B replay.py \
  --base-url http://127.0.0.1:8000/v1 \
  --allow-empty-key \
  --model your-local-model-id \
  --arms B_opaque B_evidence_strict \
  --limit 24 \
  --out live_local_results.json
```

### Documented Historical Live Budgets (Paper 3 Metered Spend, Full 24-Task Arm)

| Model Tier & Example Cohort | Metered Spend per 24-Task Arm (Historical) | Notes |
| :--- | :---: | :--- |
| Mid-tier (`openai/gpt-6.1-terra`) | `$0.16 – $0.24` | `low` reasoning effort; `4,096` max tokens |
| Mid-tier (`anthropic/claude-sonnet-5.5`) | `$0.66 – $1.38` | `low` reasoning effort; `12,288` max tokens |
| Flagship (`anthropic/claude-opus-5.5`) | `$2.15 – $2.52` | `low` reasoning effort; `12,288` max tokens |
| Flagship (`google/gemini-4-carbon`) | `$5.29 – $7.46` | `low` reasoning effort; `12,288` max tokens |

`replay.py` enforces `--max-usd` (default `$1.00`) as a hard stop between sessions and writes full graded transcripts to `--out`.

---

## What Is Public Here vs. What Remains in Private Staging

To keep `seablab/research` lightweight and clean to clone, this bundle explicitly states its scope:

- **Included publicly in this folder (`~1.9 MB` total):**
  - All `60` public service files across all `4` applications (`benchmark/public/{dev,holdout}/{harbor,studio,rail,gallery}/`), `benchmark/SPEC.md`, `benchmark/design.json`, `benchmark/truth.json`, and all `32` frozen cases (`24` constructed-trap + `8` accurate controls) in `benchmark/cases_32.json`.
  - **All `1,128 / 1,128` distinct editor sessions reported in Paper 3:**
    - `data/archived_sessions.jsonl.gz` (`1,016` sanitized randomized editor transcripts covering Study 1 [`48`], Study 2 [`128`], the 11-cohort 5-family 3-arm matrix [`792`], and Gate C3 `B_combined` [`48`]).
    - `data/genuine_luna_holdout_112.json.gz` (all `112` genuine `gpt-6-luna -> gpt-6.1-terra` holdout sessions from Section 4.4: `48` B0 + `32` B1 Cascade/Provenance + `32` B1 ablation).
  - Five curated human-readable traces in [`traces/`](traces/README.md).
  - Complete standalone oracle (`oracle.py`), retrieval diagnostic (`retrieval.py`), exact statistics (`stats.py`), offline re-scorer (`score.py`), prompt/sandbox harness (`harness.py`, `inspect_worker.py`), live replay runner (`replay.py`), failing-control test suite (`test_repro.py`), golden expectations (`expected_results.json`), and `SHA256SUMS`.
- **Not included in this compact bundle (archived off-repo to keep `git clone` fast):**
  - Raw uncompressed per-call HTTP/SSE wire chunks (`~85 MB` across `6,209` individual per-call `.json.gz` files). Every session's submitted plan, tool actions, tool outputs, retrieval events, and metered spend are preserved in `data/`.

If you run a fresh model, find a discrepancy, or want to test independent non-clustering tasks against this harness, open an issue on [`seablab/research`](https://github.com/seablab/research/issues) with the model ID, date, command, and output JSON.

---

## Files in This Bundle

- [`benchmark/`](benchmark/): Public four-service apps (`60` files), `SPEC.md`, `design.json`, `truth.json`, and `cases_32.json`.
- [`data/archived_sessions.jsonl.gz`](data/archived_sessions.jsonl.gz): All `1,016` sanitized randomized sessions (`1.4 MB`).
- [`traces/`](traces/README.md): Five annotated execution traces readable directly on GitHub.
- [`oracle.py`](oracle.py): Real service code execution + `1,296`-plan exhaustive CSP enumerator and grader.
- [`retrieval.py`](retrieval.py): Exact `all_files` qualifying-evidence and pre-edit timing classifier.
- [`stats.py`](stats.py): Exact conditional Cochran's $Q$, McNemar + Holm, and `16`-service / `4`-app cluster sign-flip tests.
- [`score.py`](score.py): Zero-cost offline re-scorer matching [`expected_results.json`](expected_results.json).
- [`harness.py`](harness.py) & [`inspect_worker.py`](inspect_worker.py): Exact Paper 3 prompt builder, `work` tool schema, and isolated `Desk` runtime.
- [`replay.py`](replay.py): OpenAI-compatible live runner (`--dry-run` free; live `--max-usd` cap).
- [`test_repro.py`](test_repro.py): Positive + failing controls, zero-leakage checks, manifest verification, and privacy scan.
- [`SHA256SUMS`](SHA256SUMS): Cryptographic manifest covering every file in `repro/`.
