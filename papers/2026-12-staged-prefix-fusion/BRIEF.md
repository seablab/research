# Technical Brief: Staged Prefix Fusion (`SPxF`)

**Andrew Seabrook** · Seabrook Lab · December 18, 2026  
**Full Paper:** [lab.seabrook.co/research/staged-prefix-fusion](https://lab.seabrook.co/research/staged-prefix-fusion/) · **DOI:** [`10.5281/zenodo.25396207`](https://doi.org/10.5281/zenodo.25396207) · **Code & Repro:** [`papers/2026-12-staged-prefix-fusion/repro/`](https://github.com/seablab/research/tree/main/papers/2026-12-staged-prefix-fusion/repro)

---

## Problem

Applications that operate over large, evolving corpora (multi-million-token standards archives, SDK trees, multi-service repositories) hit two opposing walls: monolithic single-window prompts break prefix caches whenever session state mutates and hit pricing cliffs (such as OpenAI's `>272K` `2x` multiplier), while stateless search loops burn slow sequential turns on broad cross-document synthesis.

## Experiment

**Staged Prefix Fusion (`SPxF`)** is a client-side architecture that partitions context into byte-immutable `frozen` reference banks and single-writer append-only `mutable-tail` banks over unmodified hosted APIs and local inference servers, coordinating via bounded `FUSION_PACKET` handoffs, deterministic topological projection, and a 5-stage autonomous router (`Gate D`) that exits early on narrow lookups without waking warm banks.

Evaluation maps **both where warm multi-bank workspaces win and where plain file search beats them decisively**:

1. **Unlabeled Mixed-Traffic 5-Stage Cascade (`Gate D`, `1,216` settled calls, `$19.4468` metered):** `2,752,693` tokens of `142` IETF RFCs + `511` errata across `19` warm banks comparing `Unified_SPxF_5Stage`, `Unstaged_AlwaysWarm_SPxF`, and `Python_Search_Terra`.
2. **Multi-Turn Fault-Injected State Safety (`Exp D`, `224` turns, `172,032` tests):** Contrasting causal CAS + retraction commits against LLM conversation summarization.
3. **Provider Pricing-Cliff Arbitrage (`Exp 5D`) vs. Negative Boundaries (`Exp 6` & `7.2M` Monorepo Migration):** Testing OpenAI's `272K` cliff (`528K` monolithic vs. `3 x ~176K` SPxF) alongside `10.83M` sparse needle retrieval and `7.2M` templated codebases.
4. **Reference Runtime & Egress Boundary (`spxf_runtime.py`):** Offline unit tests and `18` adversarial zero-call `RESTRICTED_BRIDGE_PACKET` egress controls.

## Measured Results

| Regime & Evaluation (Measured, Not Projected) | Outcome | Honest Trade-Off / Negative Boundary |
| :--- | :--- | :--- |
| **5-Stage Mixed Cascade (`Gate D`, `2.75M` RFCs, `19` banks)** | **`18/18` paired latency wins** on broad audits (`p = 7.63e-06`), mean `15.28 s` vs. `28.59 s`, p90 **`28.17 s` vs. `73.53 s` (`2.61x`)**; Micro-F1 **`78.42%`** vs. `74.78%` Search; **`-40.0%` warm bank calls** and **`-31.4%` warm cost** vs. always-warm SPxF; `9/9` Stage 2 compiled plans exact. | Warm residency requires repeated queries to amortize cold priming (`N* = 274` vs. full search on one-off cold pricing; cold single-shot queries favor search). |
| **RFC Direct-Compact Verifier (`±12`-line excerpts)** | Cut verifier input tokens **`-50.04%`** (`447K -> 223K`), hitting `78.74%` three-family F1 at **`5.94x` median speedup** vs. Search A. | Applies within a shared trust zone; `local_private -> cloud` bridges strip raw quotes. |
| **OpenAI `272K` Pricing Cliff (`Exp 5D`, `gpt-6-luna`)** | Partitioning `528K` into `3 x ~176K` cut paired usage cost **`-47.06%`** (`12/12` vs. `11/12`). | Traded away **`3.44x` median latency** (`11.18 s` vs. `3.25 s`). |
| **Multi-Turn State Safety (`Exp D`, `224` turns)** | Causal CAS + retraction rejected `28/28` stale/faulted mutations at **`2.46x` speedup** (`7.35 s` vs. `18.10 s`) vs. summarization. | Without causal commits, `100%` passing final tests hid `12` intermediate corrupted states ("Green Final Test Illusion"). |
| **Sparse Needles (`Exp 6`) & Templated Monorepos (`7.2M`)** | **SPxF loses decisively.** Plain Grep+BM25 beat SPxF by **`46.45x` cost** and **`12.04x` latency** on `10.83M` sparse maritime needles; plain `Terra` search + a Python parser won by `6.5x` cost on a `7.2M` monorepo (`99.63%` boilerplate). | Never keep millions of tokens warm for localized symbol lookup or boilerplate-heavy template parsing. |

## Scope and Limitations

- **Warm vs. cold accounting:** Gate D speed and cost advantages hold on *warm* multi-query sessions over dense prose/standards corpora (`19` banks). Cold one-shot queries pay full prime cost upfront.
- **No cross-bank KV attention:** Banks coordinate through bounded text packets (`FUSION_PACKET`), not GPU-level KV tensor blending.
- **Private trust-zone boundary:** `spxf_runtime.py` enforces strict egress stripping on `local_private -> cloud` packets (`18/18` adversarial bypass vectors blocked with zero outbound calls).

## What You Can Run Today

The public reproduction bundle at [`papers/2026-12-staged-prefix-fusion/repro/`](https://github.com/seablab/research/tree/main/papers/2026-12-staged-prefix-fusion/repro) uses Python 3.11+ standard library only (`0` third-party packages):

```sh
git clone https://github.com/seablab/research.git
cd research/papers/2026-12-staged-prefix-fusion/repro
python3 -B score.py                 # Level 1 ($0.00, ~3s): verifies bundled 19-bank RFC corpus, 1,216 receipts, rebuilds SCORECARD from raw runs & blind verdicts
python3 -B test_repro.py            # Runs 6/6 runtime tests, 18 egress controls, raw-record tamper failing controls, replay dry-run, SHA256SUMS & privacy
python3 -B replay.py --dry-run      # Level 2 ($0.00 dry-run, or budgeted live replay over bundled 19-bank RFC corpus)
python3 -B runtime/test_spxf_demo.py
```

- **Level 1 (Offline raw-record re-scoring & reference runtime):** Runs at `$0.00` over the bundled pinned 19-bank `2.75M`-token IETF RFC + Errata corpus (`data/gate_d_rfc_corpus.tar.gz`), verbatim `spxf_runtime.py`, all `1,216` settled Gate D receipts (`$19.44684775`), all `132` raw Gate D runs (`84/84` Stage-5 `reopen()` checks), all `424 × 3` blind judge verdicts, and per-row v1.4/v2 regime receipts—rebuilding `SCORECARD.json` from scratch with zero hard-coded counts.
- **Level 2 (Live Gate D replay & building SPxF into your own app):** Run `replay.py` directly against any OpenAI-compatible API or local `vLLM` server with `--max-usd`, see the [Engineering & Agent Integration Guide](https://lab.seabrook.co/research/staged-prefix-fusion/guide/) ([`spxf/`](https://github.com/seablab/research/tree/main/spxf): `GUIDE.md`, `AGENT_PROMPT.md`, and runnable `quickstart.py`), plus [`github.com/seablab/tornus`](https://github.com/seablab/tornus) for live multi-bank SPxF in an interactive app.
- **Archived off-repo:** Only raw uncompressed multi-million-token Study 3 v2 HTTP/SSE wire captures (`~4.8 GB`) and `.sealed/` hidden SWE test bundles remain archived off-repo to keep `git clone` fast; the pinned 19-bank RFC corpus, every settled receipt, raw run output, blind judge verdict, reference runtime test, and regime receipt in the paper are public here.

## Next Question

Where does the crossover between warm multi-bank prefix residency and lexical/indexed search move when cold-start, refresh, idle-period, and concurrency costs are matched on non-RFC evolving engineering corpora? Counterexamples and independent evaluations are welcome via [`seablab/research` Issues](https://github.com/seablab/research/issues).
