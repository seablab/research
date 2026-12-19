# Andrew Seabrook — Empirical AI Research & Benchmarks (`seablab/research`)

Independent, self-funded empirical evaluations of AI models, decision systems, retrieval architectures, and inference infrastructure—conducted on personal time and hardware. Views and work are strictly my own.

> **Read the formatted web reports:** [lab.seabrook.co/research](https://lab.seabrook.co/research/) · Direct link to Study 1: [Dedicated Decision Models vs. Frontier LLM Judges (Field Report)](https://lab.seabrook.co/research/decision-models-audit/)

Every study in this repository is built around four simple standards:
1. **Pinned public corpora with controlled task grounding** pinned to exact public commit SHAs (and strictly license-filtered) so anyone can rebuild identical inputs offline, with tasks grounded in packet membership, synthetically planted metadata/overrides, or both, and verified by counterfactual controls.
2. **Mandatory failing controls** at three layers: build-time leakage & truncation controls on reconstructed text, runtime counterfactual & repeat controls, and deterministic scorer self-checks.
3. **Full untruncated receipts & collectors** — every API call, latency, token count, `returned_model`, retry history, UTC window, and representative request/response pair preserved in JSONL/JSON alongside the complete sanitized collector code, with zero private infrastructure identifiers or keys.
4. **Zero-dependency offline verification** — re-score everything offline (`python3 score.py`) or replay live against the provider API (`python3 replay.py`) using Python 3.11+ standard library only.

See [METHODOLOGY.md](METHODOLOGY.md) for our evaluation principles, statistical standards, and vendor disclosure policy.

---

## Published Studies

| Date | Study | Systems Audited | Headline Findings (Dec 6–7, 2026) | Bundle |
|---|---|---|---|---|
| **2026-12** | **Dedicated Decision Models vs. Generative LLM Judges (12-Arm Audit, Nominal `16K–352K`)** | **6 Decision Endpoints:** `subq-snap-1.3`, `pplx-decider-v1.2`, `pplx-decider-v1.3:free`, `jev-1.14`, `microsoft-decision-1.1`, `gpt-6-luna-decisions` · **6 Generative Configs (3 Models):** `claude-sonnet-5.5` (prompted + strict `json_schema`), `gpt-6-luna` Chat, `qwen3.6-35b` (prompted, strict `json_schema`, raw `logprobs`) | **6-way trade-off across `6,880` choice rotations (`8,540` archived rows, eligible pool of `713` pure CC0/PD PEPs):** **`subq-snap-1.3`** was the only tested decision endpoint with `0/200` cyclic flips (`1.32s` @ `224K`, `1.47s` pooled med @ `352K`, beating `gpt-6-luna-decisions` at `352K` `87.5%` vs `60.0%` acc & `0%` vs `37.5%` flips; Luna Dec had tighter p95 `2.45s` vs `7.47s` and higher `352K` within-family AUROC `0.633` vs `0.381` despite Snap leading pooled `0.869` vs `0.771`); **`pplx-decider-v1.2` (`$0.02/M`) & `v1.3:free`** led matched `16K–224K` (`97.0%`/`96.9%` overall, `91.5%`/`91.1%` shared count+ext vs `64.3%` Snap, `0.976`/`0.985` pooled AUROC, `50/50` status-balanced `B=50` at `$0.095/1K` or `$0`) while flipping `4.4%` (`7/160`), running `7.4×–9.8×` slower at `224K`, and stopping at `224K` (`262K` adv. max); **`claude-sonnet-5.5` prompted (`400/400` extracted, `9.5%` whole-JSON) vs. strict `json_schema` (`381/400`, `99.3%` whole-JSON, `10/100` flips)**; on `20` reused ~30K packets, **Snap → prompted Sonnet scored `20/20` (`-83.5%` vs `$98.66/1K`) and five routers using strict Sonnet scored `16–19/20`** (standalone `pplx-v1.3:free`, `pplx-v1.2`, and fresh `gpt-6-luna` Chat also hit `20/20` at `$0–$3.98/1K`); `20` bidirectional counterfactual abstention swaps (`100%` on 7/9 arms) and status-balanced `B=50` batching (fresh Claude cost `30–144×` as much as paid DMs). | [Field Report (Web)](https://lab.seabrook.co/research/decision-models-audit/) · [2026-12-decision-models-audit/](studies/2026-12-decision-models-audit/) |
| **2026-12** | **4M-Token Sparse-Attention Reality Check (`subq-savant-1.4`)** | `subq-savant-1.4` (`62K→3.64M`), `gpt-6.1-terra` (1M), `gpt-6-luna` (1M + 1-hop/2-hop RAG), `claude-sonnet-5.5` (1-hop/2-hop RAG), local `qwen3.6-35b` (1-hop/2-hop RAG) | Stratified cold TTFT OLS **`1.33s + 21.09s/M` (`R²=0.9973`)** to **3.64M tokens** (`23.0s` warm TTFT, `211 tok/s` visible stream, `99.8%–100%` message-boundary prefix caching, `3.7¢/q`); with zero opaque-ID leaks & 0%-truncation BGE WordPiece chunks (`top_k=40`), **all four 1-hop RAG arms fell to `0/48` (`0.0%`) strict evidence-verified (`F1=0.0`)**, **frontier 2-hop Agentic RAG plateaued at `22/48` (`45.8%`, `0/16` diffuse)**, and **`subq-savant-1.4` led at `37/48` (`77.1%`) strict (`31/32` binary, `16/18 = 88.9%` at `2.88M` tokens, McNemar `p=0.000275`)**; `8/10` starved at `max_tokens=2048` vs. `10/10` parsed at `8192`. | [2026-12-subq-savant-sparse-reality/](studies/2026-12-subq-savant-sparse-reality/) |

---

## Repository Structure

```text
seablab/research/
├── README.md                                  # Master catalog of all Seabrook Lab studies
├── METHODOLOGY.md                             # Evaluation design, controls, statistics & disclosure policy
├── LICENSE                                    # MIT (code) + CC-BY-4.0 (reports, figures & datasets)
├── templates/
│   └── study-template/                        # Reusable self-contained blueprint for future studies
├── docs/                                      # Static GitHub Pages site (https://lab.seabrook.co/research/)
└── studies/
    └── YYYY-MM-<study-slug>/                  # Each study is 100% self-contained
        ├── FIELD_REPORT.md                    # Full narrative field report (where published)
        ├── README.md                          # Executive report, embedded charts, tables & replay steps
        ├── corpus_manifest.json               # Pinned public sources, commit SHAs, licenses & build controls
        ├── build_tasks.py                     # Deterministic task & corpus generator with failing controls
        ├── run_*.py & subq_bench/             # Complete sanitized collector & token-aware retrieval runtime
        ├── tasks.jsonl                        # Exact prompts, permutations, traps & ground truth
        ├── runs/*.jsonl                       # Sanitized untruncated API receipts, retries & raw logprobs
        ├── representative_examples/*.json     # One full request/response pair per evaluated arm
        ├── score.py                           # Zero-dependency scorer with failing controls
        ├── scored.json                        # Full deterministic scored metrics
        ├── charts/                            # Publication 16:9 PNGs & deterministic vector SVGs
        └── replay.py                          # Minimal live replay script
```

## Reproducing Any Study

Pick any directory under `studies/` and run its standalone scripts with Python 3.11+ (no third-party packages required):

```bash
cd studies/2026-12-decision-models-audit
python3 score.py --runs-dir runs --out-json scored.json --charts-dir charts
```

See each study's `README.md` for live API replay flags.

---

## Publishing to `lab.seabrook.co/research/`

GitHub Actions (`.github/workflows/pages.yml`) runs:

```bash
python3 -B tools/build_pages.py --out-dir _site
```

with Python 3.12 standard library only and deploys `_site/` to `https://lab.seabrook.co/research/`.

- **Adding a preprint:** create `papers/YYYY-MM-<slug>/` containing `paper_meta.json`, `WHITEPAPER.md`, `CITATION.cff`, any `figures/*`, and a byte-identical copy of the deposited Zenodo PDF (named `<pdf_file>` with its MD5 recorded in `pdf_md5`).
- **Adding a field report:** create `studies/YYYY-MM-<slug>/` containing `FIELD_REPORT.md`, `page_meta.json`, and `charts/*.png`. Every discovered `studies/*/FIELD_REPORT.md` is built and listed automatically.
- **Keeping the homepage (`seablab-hub`) in sync:** after building, run:

```bash
python3 -B tools/build_pages.py --out-dir _site --sync-hub ../seablab-hub/index.html
```

This updates the `<!-- BEGIN:RESEARCH_ENTRIES -->` block on the homepage from the exact same catalog that builds `/research/`, without adding cross-repository dependencies to CI.
