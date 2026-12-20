# Paper 2 Public Reproduction Package (`Staged Prefix Fusion`)

Self-contained, Python 3.11+ standard-library-only reproduction bundle for [*Staged Prefix Fusion: Constructing and Operating Multi-Bank Inference Workspaces Over Unmodified APIs*](https://lab.seabrook.co/research/staged-prefix-fusion/) (DOI [`10.5281/zenodo.25396207`](https://doi.org/10.5281/zenodo.25396207)).

No third-party packages, no API keys for offline verification, and no private staging files are required.

---

## Three Distinct Levels of Evidence

| Evidence Level | Command | Cost & Time | What It Establishes |
| :--- | :--- | :---: | :--- |
| **1. Offline runtime tests & archived verification** | `python3 -B score.py` and `python3 -B test_repro.py` | `$0.00` (~3 s) | Runs the reference `spxf_runtime.py` + `18` zero-call `RESTRICTED_BRIDGE_PACKET` egress failing controls, independently sums all `1,216` settled Gate D billing receipts (`$19.44684775`), verifies all `132` Gate D run records and `SCORECARD.json`, and checks v1.4/v2 regime boundaries (Exp 5D, Exp 6, Exp D, Migration v2, RFC compact verifier). |
| **2. Interactive reference runtime / live application** | `runtime/spxf_runtime.py` or [`seablab/tornus`](https://github.com/seablab/tornus) | `$0.00` (mock) or API list rates (live) | Exercises single-writer CAS, causal retraction, Checkpoint-and-Reset, Abort-on-Zero-Cache, and egress filtering directly in Python, or runs live multi-bank SPxF in Tornus. |
| **3. Independent outside reproduction** | Run Gate D's cascade (`gate_d/spxf_cascade.py`) on a fresh corpus or model cohort | Depends on corpus / model | Tests where the 5-stage cascade beats direct file search vs. where search + deterministic parsing remains faster and cheaper. |

---

## Quick Start (Zero Cost, Under 5 Seconds)

```sh
cd papers/2026-12-staged-prefix-fusion/repro

# 1. Verify runtime SHA-256, 1,216 Gate D receipts, 132 run records, SCORECARD, and regime boundaries ($0.00)
python3 -B score.py

# 2. Run 6/6 SPxF runtime invariants + 18 zero-call egress failing controls + stats + SHA256SUMS + privacy scan
python3 -B test_repro.py

# 3. Run the standalone SPxF runtime test suite directly
python3 -B runtime/test_spxf_demo.py
```

Verify checksums directly with system `shasum`:

```sh
shasum -a 256 -c SHA256SUMS
```

---

## What Is Public Here vs. What Remains Off-Repo

- **Included publicly in this folder (`~2.8 MB` total):**
  - **Reference SPxF Runtime (`runtime/`):** Byte-identical [`spxf_runtime.py`](runtime/spxf_runtime.py) (SHA-256 `79ad0227...`) and [`test_spxf_demo.py`](runtime/test_spxf_demo.py) (`6/6` tests + `18` zero-call egress controls).
  - **Gate D 5-Stage Cascade (`gate_d/` & `data/`):** Complete stdlib cascade, search challenger, sandbox worker, blind adjudicator, offline stats, `protocol.json` (SHA-256 `70ba6bd6...`), `SCORECARD.json`, `REPORT.md`, all **`1,216` settled billing receipts** (`data/gate_d_journal_settled.jsonl.gz`), all **`132` run outputs** (`data/gate_d_runs.jsonl.gz`), and blind adjudication (`data/gate_d_blind_adjudication.json.gz`).
  - **Regime & Boundary Receipts (`data/v14_receipts/` & `data/v2_summaries/`):** Exp 1, 2, 3, 5A, 5B, 5D (`-47.06%` OpenAI `272K` cliff), Exp 6 (`46.45x` Grep+BM25 sparse-needle win), Tornus extract, Exp D (`224` turns, `28/28` rejections, `12` hidden corruptions), Migration v2 (`99.63%` boilerplate deletion), and RFC direct-compact verifier (`5.94x` speedup, `N* = 274`).
- **Not included in this compact bundle (currently in private staging):**
  - Raw `~2.75M`-token pinned RFC text banks and `~4.8 GB` of raw uncompressed multi-million-token Study 3 v2 wire logs (`receipts_v2/`). All Gate D settled billing records, run outputs, blind adjudications, scorecards, and v1.4 receipts are public right here.
