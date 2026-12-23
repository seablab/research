# Staged Prefix Fusion — Public Reproduction Package

Self-contained, Python 3.11+ standard-library-only reproduction bundle for [*Staged Prefix Fusion: Constructing and Operating Multi-Bank Inference Workspaces Over Unmodified APIs*](https://lab.seabrook.co/research/staged-prefix-fusion/) (DOI [`10.5281/zenodo.25396207`](https://doi.org/10.5281/zenodo.25396207)).

No third-party packages, no API keys for offline verification or dry runs, and no private staging files or fixed archive paths are required.

---

## Three Distinct Levels of Evidence

| Evidence Level | Command | Cost & Time | What It Establishes (and Does Not) |
| :--- | :--- | :---: | :--- |
| **1. Offline raw-record re-scoring & runtime controls** | `python3 -B score.py` and `python3 -B test_repro.py` | `$0.00` (~3 s) | Verifies the bundled 19-bank `2.75M`-token IETF RFC + Errata corpus (`242` file SHA-256s, exact `corpus_version_sha256`, and all `24` Stratum L/S ground truths), independently sums all `1,216` settled Gate D billing receipts (`$19.44684775`), **rebuilds the entire Gate D `SCORECARD.json` from scratch** off `gate_d_runs.jsonl.gz` (`132` runs) and `gate_d_blind_adjudication.json.gz` (`424 × 3` blind judge verdicts, verifying `84/84` Stage-5 `reopen()` signatures, `9/9` Stage-2 compiled plans, and pooled `n=18` TP/FP/FN counts with zero hard-coded counts), runs raw-record tamper failing controls, runs `runtime/test_spxf_demo.py` (`18` zero-call egress controls), and recomputes v1.4/v2 regime metrics from per-row records. *Establishes deterministic derivation from archived transcripts and judge verdicts; does not re-execute live LLM calls.* |
| **2. Fresh live replay & interactive runtime** | `python3 -B replay.py --dry-run` (or live with `--max-usd`), `runtime/spxf_runtime.py`, or [`seablab/tornus`](https://github.com/seablab/tornus) | `$0.00` (dry run / local `vLLM`) or API list rates (hard-capped) | Runs the verbatim `gate_d` 5-stage cascade (`Unified_SPxF_5Stage`, `Unstaged_AlwaysWarm_SPxF`) and/or `Python_Search_Terra` directly over the bundled 19-bank RFC corpus against any OpenAI-compatible API or local inference server with a hard `--max-usd` cap. |
| **3. Independent outside reproduction** | Run `replay.py` or `spxf_cascade.py` on a fresh corpus or independent model cohort | Depends on corpus / model | Independently tests or challenges where warm multi-bank consultation beats search vs. where search + deterministic parsing remains faster and cheaper. |

---

## Quick Start (Zero Cost, Under 5 Seconds)

```sh
cd papers/2026-12-staged-prefix-fusion/repro

# 1. Verify pinned 19-bank RFC corpus, sum 1,216 receipts, rebuild Gate D SCORECARD from raw runs & blind verdicts ($0.00)
python3 -B score.py

# 2. Run 6/6 SPxF runtime tests, 18 egress failing controls, raw-record tamper failing controls, replay dry-run, SHA256SUMS & privacy scan
python3 -B test_repro.py

# 3. Inspect the bundled 19-bank corpus & run Stage 1 local indexing live over U01..U36 ($0.00)
python3 -B replay.py --dry-run

# 4. Run the standalone SPxF runtime test suite directly
python3 -B runtime/test_spxf_demo.py
```

Run a budgeted live replay against any OpenAI-compatible endpoint (or local `vLLM` at `$0.00` with `--allow-empty-key`):

```sh
OPENROUTER_API_KEY=... python3 -B replay.py \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-env OPENROUTER_API_KEY \
  --model openai/gpt-6.1-terra \
  --systems Unified_SPxF_5Stage \
  --queries U01 U02 U19 \
  --max-usd 0.50 --out live_smoke.json
```

*(Note: `Unified_SPxF_5Stage` and `Unstaged_AlwaysWarm_SPxF` run cross-platform on macOS, Linux, and Windows; `Python_Search_Terra`'s `gate_d/sandbox_worker.py` uses macOS `libsandbox`/`libproc`.)*

Verify checksums directly with system `shasum`:

```sh
shasum -a 256 -c SHA256SUMS
```

---

## What Is Public Here vs. What Remains Off-Repo

- **Included publicly in this folder (`~5.8 MB` total):**
  - **Bundled Pinned 19-Bank RFC + Errata Corpus (`data/gate_d_rfc_corpus.tar.gz`, `~3.0 MB`):** All `142` verbatim public IETF RFCs (`2,752,693` `o200k_base` tokens), all `511` in-corpus errata (`errata_corpus.json`), all `142` corpus `rfc-index.xml` entries (`rfc_index_corpus.xml`), `inventory.json`, `sections.json` (`7,183` canonical sections), and `questions.json` — SHA-256 verified on load to exact `corpus_version_sha256` `03521c19...`. Load directly via `PinnedRFCEstate()` with no environment setup, or override via `--corpus-dir` / `SPXF_RFC_CORPUS_DIR`.
  - **Reference SPxF Runtime (`runtime/`):** Byte-identical [`spxf_runtime.py`](runtime/spxf_runtime.py) (SHA-256 `79ad0227...`) and [`test_spxf_demo.py`](runtime/test_spxf_demo.py) (`6/6` tests + `18` zero-call egress controls).
  - **Gate D 5-Stage Cascade & Live Replay (`gate_d/`, `replay.py`, `score.py`, `data/`):** Complete stdlib cascade, search challenger, sandbox worker, blind adjudicator, offline stats, frozen `protocol.json` (SHA-256 `70ba6bd6...`), `SCORECARD.json`, `REPORT.md`, all **`1,216` settled billing receipts** (`data/gate_d_journal_settled.jsonl.gz`), all **`132` raw run records** (`data/gate_d_runs.jsonl.gz`), and all **`424 × 3` blind judge verdicts** (`data/gate_d_blind_adjudication.json.gz`).
  - **Regime & Boundary Receipts (`data/v14_receipts/` & `data/v2_summaries/`):** Per-task/per-arm/per-query receipts for Exp 1, 2, 3, 5A, 5B, 5D (`-47.06%` OpenAI `272K` cliff), Exp 6 (`46.45x` Grep+BM25 sparse-needle win), Tornus extract, Exp D (`224` turns, `28/28` rejections, `12` hidden corruptions, `2.46x` vs. LLM summary), Migration v2 (`99.63%` boilerplate deletion), and RFC direct-compact verifier (`5.94x` speedup, `N* = 274`).
- **Portability note on frozen `protocol.json`:** `gate_d/protocol.json` (`70ba6bd6...`) is preserved byte-identical to the pre-dispatch commitment recorded before the live Gate D run. `gate_d/corpus_gate_d.py`, `gate_d/adjudicate_blind.py`, and `gate_d/scorecard_builder.py` carry minimal path-portability updates so they load directly from this repository's `data/` bundle without requiring the original private staging directory layout; all cascade, search, grading, and statistical modules (`spxf_cascade.py`, `benchmark_gate_d.py`, `search_agent.py`, `search_workspace.py`, `sandbox_worker.py`, `stats_offline.py`, `privacy.py`) remain byte-identical to `protocol.json["code_sha256"]`.
- **Not included in this compact bundle (archived off-repo):**
  - Only raw uncompressed multi-gigabyte Study 3 v2 HTTP/SSE wire captures (`~4.8 GB` in `receipts_v2/`) and `.sealed/` hidden SWE maintenance test bundles remain archived off-repo to keep `git clone` fast. The pinned 19-bank RFC corpus, every Gate D settled billing receipt, raw run output, Stage-5 cryptographic artifact, blind judge verdict, reference runtime test, and v1.4/v2 regime receipt are public right here.
