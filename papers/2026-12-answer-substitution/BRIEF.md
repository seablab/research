# Technical Brief: Answer Substitution in Multi-Agent Systems

**Andrew Seabrook** · Seabrook Lab · December 18, 2026  
**Full Paper:** [lab.seabrook.co/research/answer-substitution](https://lab.seabrook.co/research/answer-substitution/) · **DOI:** [`10.5281/zenodo.25397729`](https://doi.org/10.5281/zenodo.25397729) · **Code & Repro:** [`papers/2026-12-answer-substitution/repro/`](https://github.com/seablab/research/tree/main/papers/2026-12-answer-substitution/repro)

---

## Problem

Multi-agent coding and research systems delegate reading to upstream specialists that return structured JSON summaries and `path:line` citations to a downstream coordinator. Teams commonly assume that giving the downstream coordinator direct file-reading and code-execution tools prevents erroneous upstream summaries from corrupting final decisions.

This study asks two concrete questions: **(1)** does giving a tool-equipped coding agent an erroneous structured summary cause it to fail tasks it solves alone, even after its own tools return the contradicting source files? **(2)** Which structured JSON handoff changes reduce that failure within a shared trust domain?

## Experiment

Across `1,128` tool-equipped coding-agent sessions spanning `5` model families (`11` model cohorts across Flagship, Mid-Tier, and Budget tiers, `20`-turn / `360 s` budget, `low` reasoning effort), downstream coordinators solved four-service configuration puzzles (`223–437` tokens per service folder across `4` hand-authored applications: `harbor`, `studio`, `rail`, `gallery`). Each task has `1,296` candidate plans graded deterministically by executing every service's Python module. On the `24` constructed-trap tasks (`12` dev + `12` holdout; `8/12` holdout traps matching genuine earlier `gpt-6-luna` misreadings), the true optimum set and the mistaken brief's optimum set are strictly disjoint (`0` shared optima).

Holding system prompt, tools, files, and the underlying error fixed, the evaluation compares four JSON handoff bundles (plus an unaided no-brief control and a `112`-session genuine-`gpt-6-luna`-specialist holdout suite):

1. **`B_opaque`:** `"status": "OK"`, `rows` (`4`-row mode table), valid `citations` (`path:line`), no inline quotes.
2. **`B_schema_only`:** Omits `"status": "OK"` and renames `rows`/`citations` to `candidate_rows`/`cited_evidence` (`0` added source bytes).
3. **`B_evidence_strict`:** Keeps `"status": "OK"` and original field names unchanged, adding explicit inferred `claim` premises beside verbatim quoted `lines`.
4. **`B_combined` (`A10`):** Candidate framing plus `claim` and verbatim `lines`, zero user-prompt warning (tested on the `3` cohorts with residual `B_evidence_strict` propagation).

## Measured Results

| Evaluation Slice (Measured, Not Projected) | Baseline | Intervention | Delta & Exact Test |
| :--- | :---: | :---: | :--- |
| **Unaided vs. Opaque (`GPT-6.1 Terra`, `n = 24` paired)** | `U_unaided`: `24/24` (`100.0%`) | `U_opaque`: `4/24` (`16.7%`, `19` trap) | **`-83.33 pp`** (McNemar $p = 1.91 \times 10^{-6}$); `15/20` overrode `all_files` |
| **11-Cohort Pooled Matrix (`264` blocks, `792` editors)** | `B_opaque`: `102/264` (`38.6%`, `74` trap) | `B_schema`: `133/264` (`50.4%`) · `B_strict`: `163/264` (`61.7%`, `22` trap) | Omnibus Cochran $Q = 62.02$ ($p = 4.20 \times 10^{-15}$); Mid-tier `+44.79 pp`, Flagship `+18.75 pp` |
| **Pre-Edit Retrieval Mechanism (`792` matched editors)** | `B_opaque`: `49` incomplete-read traps; `25/173` pre-edit overrides | `B_schema`: `17` incomplete-read traps; `29/211` pre-edit overrides | **`B_strict`: `0/117` (`0.0%`) strictly pre-edit overrides** (`0/118` incl. `1` same-turn) |
| **Combined Follow-Up (`B_combined`, `3` residual cohorts)** | `B_opaque`: Terra `3/24`, Opus `11/24`, Sonnet `0/24` | `B_combined`: Terra **`24/24`**, Opus **`21/24`**, Sonnet **`10/24`** | Over `B_opaque`: `+87.50 pp` (Terra), `+41.67 pp` (Opus & Sonnet); `14/24` residual traps on Sonnet |
| **Genuine `Luna -> Terra` Holdout (`16` tasks, `6` exposed)** | `Terra` + opaque `Luna`: `10/16` (`k=3` vote: `12/16`) | `B1-Provenance`: **`16/16`** (`5` corrected, `1` bypass) | `-20.3%` combined spend vs. `Terra` specialists |

**Two separate mechanisms require two separate changes:** Candidate framing (`B_schema_only`) cut incomplete-retrieval propagations from `49` to `17`, but left pre-edit override intact (`29/211`, including `14/24` on `Terra` and `9/13` on `Sonnet 5.5`). Inline `claim` + verbatim `lines` (`B_evidence_strict`) drove strictly pre-edit override to `0/117` across all `8` contributing cohorts.

## Scope and Limitations

- **Four underlying applications:** Although `1,128` sessions ran across `16` services (`16`-service sign-flip Holm $p = 9.16 \times 10^{-5}$), all `16` services live inside `4` hand-authored four-service apps. Clustering at the application level gives `4/4` positive deltas (raw sign-flip $p = 0.125$, `3`-comparison Holm $p = 0.375$). These constructed tasks do not establish effect sizes on arbitrary production codebases.
- **Residual zero-read conformity:** Formatting is not a guarantee. Under `B_combined`, `Claude Sonnet 5.5` issued `0/24` target file reads and still propagated `14/24` trap plans.
- **Byte overhead and omission poisoning:** On `223–437`-token folders, inline quotes repeated `73.1%` of raw source bytes (`72,972 / 99,804`). Applying this pattern to `145K`-token banks using `±12`-line excerpts is an engineering recommendation (informed by the *Staged Prefix Fusion* RFC verifier), not a directly randomized `145K`-bank test. Furthermore, inline quoting catches errors of commission on cited passages, not **errors of omission** where a specialist fails to mention a conflicting file elsewhere in a large partition.
- **Trust boundaries:** Within a shared trust domain, claims should travel beside verbatim source quotes. Across a `local_private -> cloud` boundary, raw quotes must be stripped by egress filters rather than exported externally.

## What You Can Run Today

The public reproduction bundle at [`papers/2026-12-answer-substitution/repro/`](https://github.com/seablab/research/tree/main/papers/2026-12-answer-substitution/repro) uses Python 3.11+ standard library only (`0` third-party packages):

```sh
git clone https://github.com/seablab/research.git
cd research/papers/2026-12-answer-substitution/repro
python3 -B score.py        # Level 1 ($0.00, ~3s): verifies all 1,128 sessions (1,016 randomized + 112 holdout)
python3 -B test_repro.py   # Failing controls, Desk sandbox tests, zero-leakage, SHA256SUMS, privacy scan
python3 -B replay.py --dry-run --arms B_opaque B_evidence_strict --limit 2   # Inspect exact prompts at $0.00
```

- **Level 1 (Re-scoring archived outputs):** Runs offline at `$0.00` over all **`1,128 / 1,128`** sessions in the paper (`1,016` sanitized randomized transcripts re-graded from scratch across `2.63M` plan evaluations + `112` Section 4.4 genuine-`Luna` holdout sessions; `5` readable annotated traces are also browsable directly in [`repro/traces/`](https://github.com/seablab/research/tree/main/papers/2026-12-answer-substitution/repro/traces)).
- **Level 2 (Fresh live model calls):** `replay.py` runs any OpenAI-compatible endpoint (`OpenRouter`, `OpenAI`, or local `vLLM`) on `4` to `24` tasks with a hard `--max-usd` cap (typically `$0.05–$0.30` for a `4`-task smoke run; `$0.16–$2.50` per `24`-task arm on mid-tier/flagship cloud models).
- **Archived off-repo:** Only raw uncompressed per-call HTTP SSE wire chunks (`~85 MB` across `6,209` individual call files) remain off-repo to keep `git clone` fast; every session's submitted plan, tool trace, retrieval events, and metered spend are public here.

## Next Question

Where does this failure mode shrink or disappear on tasks authored outside these four applications, and does adding an explicit user-level verification directive or omitting pre-compiled decision tables close the residual `14/24` zero-read conformity observed on `Claude Sonnet 5.5`? Independent tasks, reproductions, and counterexamples are welcome via [`seablab/research` Issues](https://github.com/seablab/research/issues).
