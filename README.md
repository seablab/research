# Seabrook Lab Research (`seablab/research`)

Independent empirical research by Andrew Seabrook on making long-running, multi-agent AI systems more reliable and efficient: inference workspace capacity, multi-bank prefix architectures, downstream agent reliability, decision models, and long-context evaluation. Conducted on personal time and hardware; all views and work are strictly my own.

- **Web archive & 1-page technical briefs:** [lab.seabrook.co/research](https://lab.seabrook.co/research/)
- **Building with SPxF (engineers & coding agents):** [spxf/ Implementation Kit](spxf/) · [Web Build Guide](https://lab.seabrook.co/research/staged-prefix-fusion/guide/) · [Agent Spec](spxf/AGENT_PROMPT.md) · [Starter App](spxf/quickstart.py)
- **Companion live software:** [Tornus](https://github.com/seablab/tornus) ([lab.seabrook.co/tornus](https://lab.seabrook.co/tornus/))
- **Discussion, reproductions & counterexamples:** [GitHub Issues](https://github.com/seablab/research/issues) · [Substack](https://andrewseabrook.substack.com/) · [lab.seabrook.co](https://lab.seabrook.co/)

---

## Building an App with Staged Prefix Fusion (`SPxF`)?

Start in [`spxf/`](spxf/) (or point your coding agent directly at [`spxf/GUIDE.md`](spxf/GUIDE.md), [`spxf/AGENT_PROMPT.md`](spxf/AGENT_PROMPT.md), and [`spxf/quickstart.py`](spxf/quickstart.py)):

```bash
cd spxf
python3 -B quickstart.py        # $0.00 end-to-end starter app (Stages 1/3A/4/5, inline provenance, EPOCH rebase, causal refresh)
python3 -B test_quickstart.py   # Verifies all 8 mandatory integration failing controls at $0.00
```

Formatted web version: **[lab.seabrook.co/research/staged-prefix-fusion/guide/](https://lab.seabrook.co/research/staged-prefix-fusion/guide/)**

---

## Start Here: Papers and Reproduction Bundles

Every published preprint and field report includes a one-page technical brief (problem, experiment, measured results, limitations, reproduction steps, and open questions) and a self-contained, zero-dependency Python 3.11+ reproduction bundle.

### Preprints (December 18, 2026, Zenodo v1.0)

| Paper | Core Question & Strongest Measured Finding | Start Inspecting |
| :--- | :--- | :--- |
| **Answer Substitution in Multi-Agent Systems** | **Why does a tool-equipped coding agent adopt an erroneous specialist brief even after reading the contradicting source files?** Across `1,128` sessions (`5` model families, `11` cohorts), an erroneous structured brief cut `GPT-6.1 Terra` from `24/24` to `4/24` (`-83.33 pp`, McNemar `p = 1.91e-06`), overriding `all_files` in `15/20` misses. Across `264` matched blocks (`792` editors), candidate framing + inline `claim` & verbatim `lines` drove strictly pre-edit override from `25/173` (`B_opaque`) and `29/211` (`B_schema_only`) to **`0/117` (`B_evidence_strict`)**, recovering `Terra` to `24/24` and `Opus 5.5` to `21/24` while exposing residual zero-read conformity (`14/24`) on `Sonnet 5.5`. | [1-Page Brief](https://lab.seabrook.co/research/answer-substitution/brief/) ([MD](papers/2026-12-answer-substitution/BRIEF.md)) · [Code & Repro](papers/2026-12-answer-substitution/repro/) · [Full Paper](https://lab.seabrook.co/research/answer-substitution/) · [DOI](https://doi.org/10.5281/zenodo.25397729) |
| **The Inference Workspace** | **How much warm context can a system hold across `K` disjoint prefix banks beyond a single context window `W`?** Derives the Workspace Capacity Law across KV memory, slots, cached-read TPM accounting (`alpha_read`), and queueing. On a `96 GiB` GPU (`3,219` requests), `FP8` KV nearly doubled usable pool (`231,424 -> 452,608` tok, `11.05x W`) and `feasibility_v2.py` predicted `16/16` binding walls (`15/16` exact-`K` median). On `gpt-6-luna` (`132` min), strictly causal `causal_controller.py` matched `76/76` foreground hits with `-72%` warmers (`7` vs. `25`) and `-32.38%` total cost vs. passive. On cloud `subq-savant-1.4`, `4` streams held `12.94M` tokens warm (`99.996%`). | [1-Page Brief](https://lab.seabrook.co/research/inference-workspace/brief/) ([MD](papers/2026-12-inference-workspace/BRIEF.md)) · [Code & Repro](papers/2026-12-inference-workspace/repro/) · [Full Paper](https://lab.seabrook.co/research/inference-workspace/) · [DOI](https://doi.org/10.5281/zenodo.25335403) |
| **Staged Prefix Fusion (`SPxF`)** | **When does a multi-bank warm prefix architecture beat plain file search, and when does search win decisively?** Evaluates a client-side `frozen` + `mutable-tail` reference runtime (`spxf_runtime.py`, `18/18` zero-call egress controls) and a 5-stage autonomous router (`Gate D`, `1,216` settled calls over `2.75M` tokens of IETF RFCs + errata): `18/18` paired latency wins (`p = 7.63e-06`), `2.61x` faster p90 (`28.17 s` vs. `73.53 s`), `78.42%` vs. `74.78%` Micro-F1, `-40.0%` warm bank calls and `-31.4%` warm cost vs. always-warm SPxF. Maps clear negative boundaries where Grep/BM25 wins by `46.45x` cost on sparse needles (`Exp 6`) and Python + search wins by `6.5x` on templated monorepos. | [Build Guide](https://lab.seabrook.co/research/staged-prefix-fusion/guide/) ([`spxf/`](spxf/)) · [1-Page Brief](https://lab.seabrook.co/research/staged-prefix-fusion/brief/) ([MD](papers/2026-12-staged-prefix-fusion/BRIEF.md)) · [Code & Repro](papers/2026-12-staged-prefix-fusion/repro/) · [Full Paper](https://lab.seabrook.co/research/staged-prefix-fusion/) · [DOI](https://doi.org/10.5281/zenodo.25396207) |

### Field Reports (August–December 2026)

| Date | Study | Systems Audited | Strongest Measured Finding | Start Inspecting |
| :--- | :--- | :--- | :--- | :--- |
| **Dec 2026** | **Study 2: 4M-Token Sparse-Attention Reality Check (`subq-savant-1.4`)** | `subq-savant-1.4` (`62K -> 3.64M`), `gpt-6.1-terra` (`1M`), `gpt-6-luna` (`1M` + RAG), `claude-sonnet-5.5` (RAG), local `qwen3.6-35b` (RAG) | Cold TTFT fit `1.33s + 21.09s/M` (`R^2 = 0.9973`) to `3.64M` tokens (`23.0s` warm TTFT, `99.8%–100%` prefix caching). Under zero opaque-ID leaks and `0%`-truncation chunks, all `4` 1-hop RAG arms scored `0/48` strict evidence-verified, frontier 2-hop Agentic RAG plateaued at `22/48` (`45.8%`, `0/16` diffuse), and `subq-savant-1.4` reached `37/48` (`77.1%`, McNemar `p = 0.000275`). | [Field Report](https://lab.seabrook.co/research/subq-savant-sparse-reality/) · [Code & Data](studies/2026-12-subq-savant-sparse-reality/) |
| **Dec 2026** | **Study 1: Dedicated Decision Models vs. Generative LLM Judges** | `6` decision endpoints (`subq-snap-1.3`, `pplx-decider-v1.2`, `v1.3:free`, `jev-1.14`, `microsoft-decision-1.1`, `gpt-6-luna-decisions`) + `6` generative configs across `16K–352K` | Across `6,880` choice rotations (`8,540` archived rows, `713` pure CC0/PD PEPs), `subq-snap-1.3` was the only decision endpoint with `0/200` cyclic flips (`1.47 s` pooled med at `352K`, `87.5%` vs. `60.0%` for `gpt-6-luna-decisions`); `pplx-decider` led matched `16K–224K` (`97.0%` acc, `0.985` AUROC) before stopping at `224K`; routing Snap -> prompted Sonnet hit `20/20` at `-83.5%` cost vs. fresh Claude. | [Field Report](https://lab.seabrook.co/research/decision-models-audit/) · [Code & Data](studies/2026-12-decision-models-audit/) |
| **Aug 18, 2026** | **Cosmos DB Vector Recall Part II: Quantizers and Residual Variance on Real Embeddings** | Azure Cosmos DB sharded DiskANN (`product` `quantizationByteSize=256` vs. preview `spherical`, `112K` real DBpedia `text-embedding-3-large` vectors) | Across `3,600` repeat executions (`6` fresh builds), both quantizers returned the exact nearest neighbor at rank 1 on `100%` of queries (`99.0%` vs. `98.8%` strict recall@10). Residual replica variance moved strictly to ranks `5–10` (`8/180` question-container pairs, zero reordering), while product quantization ran `4–5%` cheaper than spherical on real embeddings. | [Field Report](https://lab.seabrook.co/research/cosmos-db-vector-recall-real-embeddings/) · [Report & Charts](studies/2026-08-cosmos-db-vector-recall-real-embeddings/) |
| **Aug 5, 2026** | **Vector Recall in Cosmos DB: Comparison of Quantizers** | Azure Cosmos DB sharded DiskANN (`product` `quantizationByteSize=256` vs. preview `spherical`, `112K` synthetic `3,072`-dim vectors) | Exposed per-execution recall drift across `38` runs (`14,820` subqueries) and `2,400` repeat probes capped at `<= 4` distinct result lists per question, tracing non-determinism to independently built per-replica indexes ([Azure/azure-sdk-for-python#48414](https://github.com/Azure/azure-sdk-for-python/issues/48414)) and prompting a Microsoft documentation update. | [Field Report](https://lab.seabrook.co/research/cosmos-db-vector-recall-quantizers/) · [Report & Charts](studies/2026-08-cosmos-db-vector-recall-quantizers/) |

---

## What You Can Run Right Now (`$0.00` Offline, Python 3.11+ Stdlib Only)

Clone once (`~11 MB` across all three paper reproduction bundles; zero third-party packages, zero Git LFS):

```bash
git clone https://github.com/seablab/research.git
cd research
```

### Answer Substitution in Multi-Agent Systems (`1,128` sessions, `2.63M` deterministic plan evaluations)

```bash
cd papers/2026-12-answer-substitution/repro
python3 -B score.py        # $0.00 (~3s): re-grades all 1,016 randomized sessions + verifies 112 Sec 4.4 holdout sessions
python3 -B test_repro.py   # Oracle, Desk sandbox, retrieval timing, prompt zero-leakage, SHA256SUMS, privacy scan
python3 -B replay.py --dry-run --arms B_opaque B_evidence_strict --limit 2  # Inspect live replay prompts ($0.00)
```

### The Inference Workspace (`3,219` GPU attempts, `132`-min causal refresh trace, cloud receipts)

```bash
cd papers/2026-12-inference-workspace/repro
python3 -B score.py        # $0.00 (~2s): Equations 1-5, Gate A (3,219 attempts), Gate B, v1.4/v2 cloud receipts
python3 -B test_repro.py   # Zero-lookahead causality failing controls, feasibility_v2 controls, SHA256SUMS, privacy scan
python3 -B spxf_probe.py --dry-run  # Preview live OpenAI-compatible multi-bank provider probe ($0.00)
```

### Staged Prefix Fusion (`spxf_runtime.py`, bundled 19-bank RFC corpus, `1,216` Gate D receipts, live `replay.py`)

```bash
cd papers/2026-12-staged-prefix-fusion/repro
python3 -B score.py             # $0.00 (~3s): verifies bundled 19-bank RFC corpus, 1,216 receipts, rebuilds Gate D SCORECARD from raw runs & blind verdicts
python3 -B test_repro.py        # 6/6 runtime tests, 18 egress controls, raw-record tamper failing controls, replay dry-run, SHA256SUMS & privacy
python3 -B replay.py --dry-run  # Preview Gate D Stage 1 indexing over bundled 19-bank RFC corpus ($0.00; omit --dry-run for budgeted live replay)
```

### Studies 1 & 2 (Field Reports)

```bash
cd studies/2026-12-decision-models-audit
python3 -B score.py --runs-dir runs --out-json scored.json --charts-dir charts
```

---

## Three Levels of Verification (And What Stays Off-Repo)

This repository explicitly separates three distinct evidence levels:

| Evidence Level | What It Establishes | How to Run It Here |
| :--- | :--- | :--- |
| **1. Re-scoring archived outputs (`$0.00` offline)** | Published numbers follow deterministically from the released transcripts, receipts, and grading/scoring code. | `python3 -B score.py` and `python3 -B test_repro.py` inside each paper's `repro/` directory (or study root). |
| **2. Fresh live model calls / probes (documented budget)** | The observed behavior or hardware wall can be tested again under current model weights, providers, or local GPUs. | *Answer Substitution*: `replay.py` (with hard `--max-usd` cap; `$0.05–$0.30` for a 4-task smoke run, `$0.16–$2.50` per 24-task arm). *The Inference Workspace*: `spxf_probe.py` (`$0.00` on local `vLLM`, or provider-metered cloud probe). *Staged Prefix Fusion*: `replay.py` over the bundled 19-bank RFC corpus (`--dry-run` at `$0.00`, or budgeted live runs with `--max-usd`). Studies 1 & 2: per-study `replay.py`. |
| **3. Independent outside reproduction** | Someone outside the original authoring workflow can obtain, challenge, or bound the finding on tasks or environments they control. | Open an issue in [`seablab/research/issues`](https://github.com/seablab/research/issues) with model version, environment, and outcome (including negative results or counterexamples). |

**What stays archived off-repo:** Only raw uncompressed multi-gigabyte per-call HTTP/SSE wire dumps (`~85 MB` for *Answer Substitution*, `~95 MB` for *The Inference Workspace*, `~4.8 GB` for *Staged Prefix Fusion* Study 3 v2) and `.sealed/` hidden SWE maintenance test suites remain archived off-repo so `git clone` stays fast and lightweight. The bundled 19-bank `2.75M`-token IETF RFC + Errata corpus, every Gate D raw run record, blind judge verdict, settled billing receipt, benchmark source file, deterministic oracle, runtime, and raw-record re-scorer needed to audit and replay the published tables and figures are public in this repository.

See [METHODOLOGY.md](METHODOLOGY.md) for evaluation design, failing-control standards, statistical conventions, and vendor disclosure policy.

---

## Repository Structure

```text
seablab/research/
├── README.md                                  # Master catalog & offline verification guide
├── METHODOLOGY.md                             # Evaluation standards, controls & statistics
├── LICENSE                                    # MIT (code) + CC-BY-4.0 (papers, briefs & datasets)
├── spxf/                                      # Practical SPxF build guide, coding-agent spec & starter app
│   ├── README.md                              # Builder front door & Go/No-Go summary
│   ├── GUIDE.md                               # Full architecture & integration manual (web: .../guide/)
│   ├── AGENT_PROMPT.md                        # Executable spec & 8 acceptance controls for coding agents
│   ├── quickstart.py                          # Minimal runnable SPxF starter app ($0 simulator or --live)
│   └── test_quickstart.py                     # Offline failing-control suite for quickstart.py
├── papers/
│   ├── 2026-12-inference-workspace/           # The Inference Workspace (WHITEPAPER.md, PDF, BRIEF.md, repro/)
│   ├── 2026-12-staged-prefix-fusion/          # Staged Prefix Fusion (WHITEPAPER.md, PDF, BRIEF.md, repro/)
│   └── 2026-12-answer-substitution/           # Answer Substitution (WHITEPAPER.md, PDF, BRIEF.md, repro/)
├── studies/
│   ├── 2026-12-subq-savant-sparse-reality/    # Study 2 field report, receipts, scorer & replay
│   ├── 2026-12-decision-models-audit/         # Study 1 field report, receipts, scorer & replay
│   ├── 2026-08-cosmos-db-vector-recall-real-embeddings/  # Cosmos DB Part II field report & charts
│   └── 2026-08-cosmos-db-vector-recall-quantizers/       # Cosmos DB Part I field report & charts
├── tools/build_pages.py                       # Zero-dependency static site builder
├── site_assets/                               # Self-hosted Inter + STIX Two Text fonts, CSS, JS
└── docs/                                      # Built static site mirror (lab.seabrook.co/research/)
```

---

## Building `lab.seabrook.co/research/`

GitHub Actions (`.github/workflows/pages.yml`) runs `python3 -B tools/build_pages.py --out-dir _site` with Python 3.12 standard library only and deploys `_site/` to `https://lab.seabrook.co/research/`.

- **Preprints:** `papers/YYYY-MM-<slug>/` containing `paper_meta.json`, `WHITEPAPER.md`, `BRIEF.md`, `CITATION.cff`, `repro/`, optional `figures/*`, and a byte-identical copy of the deposited Zenodo PDF (MD5 verified by `pdf_md5`).
- **Field reports:** `studies/YYYY-MM-<slug>/` containing `FIELD_REPORT.md`, `page_meta.json`, and `charts/*.png`.
- **Homepage sync (`seablab-hub`):** `python3 -B tools/build_pages.py --out-dir _site --sync-hub ../seablab-hub/index.html`.
