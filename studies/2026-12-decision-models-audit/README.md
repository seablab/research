# Study 1 — Dedicated Decision Models vs. Generative LLM Judges (12-Arm Audit, Nominal 16K to 352K Tokens)

> **Full Narrative Field Report:** Read the formatted web report at **[lab.seabrook.co/research/decision-models-audit/](https://lab.seabrook.co/research/decision-models-audit/)** (or view the Markdown source in [FIELD_REPORT.md](FIELD_REPORT.md)).

## Executive Summary

We audited **six dedicated decision endpoints** (`subq-snap-1.3`, `perplexity/pplx-decider-v1.2`, `perplexity/pplx-decider-v1.3:free`, `typesafe/jev-1.14`, `microsoft/microsoft-decision-1.1`, and `openai/gpt-6-luna-decisions`) head-to-head against **six generative evaluation configurations covering three model identities** (`claude-sonnet-5.5` in both prompted JSON and provider-enforced `response_format: json_schema`, `gpt-6-luna` via `/v1/chat/completions`, and local `qwen3.6-35b` via prompted JSON, provider-enforced `json_schema`, and raw first-token `logprobs`) across **200 distinct 4-way compliance decisions** in ten [`python/peps`](https://github.com/python/peps.git) dossiers spanning nominal `16K` to `352K` tokens (`15,094–325,565` corpus-estimated tokens before model-specific tokenization). The full archive holds **`8,540` JSONL result rows** across 14 files (`6,880` choice-rotation rows across all 12 arms, plus repeat controls, routing evidence swaps, bidirectional counterfactual abstention swaps, 60-item binary `noul` probes, status-balanced `B=50` batching, and live end-to-end timed held-out cascades), collected **December 6–7, 2026 UTC (`2026-12-06T05:38:55Z` – `2026-12-07T00:58:31Z`)**.

**Six core empirical findings emerge from matched-cohort comparisons — no single decision endpoint dominates every axis:**

1. **Zero cyclic option-order flips (`0.0%`) across all supported tiers was observed only on `subq-snap-1.3` among the six tested decision endpoints.** Across `200` unique decisions rotated through `4` of `24` possible cyclic `A/B/C/D` letter orders, `subq-snap-1.3` recorded **`0/200` (`0.0%`, 95% Wilson score interval `[0.0%, 1.88%]`)** choice flips (`0/50` fixed-order repeats; `11/200` items showed tiny probability drift with mean max total variation `7.03 × 10⁻⁶`, max `0.000676`). Every other tested decision endpoint flipped at least once on its own sweep: `microsoft/microsoft-decision-1.1` `1/40` (`2.5%` at `16K`; `0/20` on `d16k_0`, tying Snap in the exact 12-arm `d16k_0` intersection), `pplx-decider-v1.2` `7/160` (`4.4%`), `pplx-decider-v1.3:free` `7/160` (`4.4%`), `typesafe/jev-1.14` `21/160` (`13.1%` across `8/8` dossiers), and `openai/gpt-6-luna-decisions` `66/200` (`33.0%` across `10/10` dossiers). Equal-opportunity **3-call fixed-order vs. first-3-cyclic-order** repeat controls confirmed strong order-driven instability on `gpt-6-luna-decisions` (`0/50` fixed vs. `15/50` rotated, exact `p = 6.10 × 10⁻⁵`) and local `qwen3.6-35b` (`1/40` vs. `17/40`, `p = 3.05 × 10⁻⁵`), with smaller directional gaps on `jev-1.14` (`3/40` vs. `8/40`, `p = 0.0625`), `pplx-decider-v1.3:free` (`0/40` vs. `4/40`, `p = 0.125`), and `pplx-decider-v1.2` (`1/40` vs. `3/40`, `p = 0.50`).
2. **On the matched `16K–224K` five-way decision-model cohort (`N = 640` rotations / `160` items), Perplexity's `pplx-decider-v1.2` (`$0.02/1M`) and `pplx-decider-v1.3:free` (`$0.00/1M`) led on accuracy, error-ranking AUROC, calibration, and cost — at higher long-context latency and a vendor-advertised `262K` context cap.** `pplx-decider-v1.2` scored **`621/640` (`97.03%`)** (`AUROC 0.9763`, within-family `0.8639`, `ECE 0.0232`, `0` flagged bins, `AURC 0.00118`, `$2.12/1K`) and `pplx-decider-v1.3:free` scored **`620/640` (`96.88%`)** (`AUROC 0.9851`, within-family `0.8783`, `ECE 0.0225`, `AURC 0.00099`, `$0.00/1K`), vs. `subq-snap-1.3` (`544/640 = 85.00%`, `0/160` flips, `AUROC 0.9234`, `$4.23/1K`) and `jev-1.14` (`541/640 = 84.53%`, `21/160` flips, `AUROC 0.9436`, `$4.55/1K`). On the **`224` shared counting + extremum rotations (`16K–224K`)**, paid and free Perplexity scored **`205/224` (`91.5%`)** and **`204/224` (`91.1%`)** vs. **`144/224` (`64.3%`)** for Snap and **`134/224` (`59.8%`)** for Jev. At nominal `224K`, however, `pplx-decider-v1.2` (`9.74s` median) and `pplx-decider-v1.3:free` (`12.89s` median) took **`7.4×` and `9.8×` as long** as `subq-snap-1.3` (`1.32s` median; `gpt-6-luna-decisions` had the lowest `224K` median at `1.27s`).
3. **On the matched nominal `352K`-only cohort (`N = 160` rotations / `40` items in `2` dossiers), only two tested decision endpoints fit (`subq-snap-1.3` and `gpt-6-luna-decisions`), and `subq-snap-1.3` led on accuracy, stability, pooled median latency, and cost — while `gpt-6-luna-decisions` had tighter p95 latency, lower median latency on one dossier, and higher within-family error ranking.** At nominal `352K`, `subq-snap-1.3` scored **`140/160` (`87.5%`)**, flipped **`0/40` (`0.0%`)**, cost **`$13.29/1K`** (estimated from returned tokens at `$0.04/M`), and recorded `1.47s` pooled median latency (`2.73s` on `d352k_0`, `1.29s` on `d352k_1`; `7.47s` p95; `13.08s` retry-inclusive p95), vs. `gpt-6-luna-decisions` at **`96/160` (`60.0%`)**, **`15/40` (`37.5%`)** flips, **`$31.48/1K`**, and `2.10s` pooled median (`2.09s` on `d352k_0`, `2.11s` on `d352k_1`; **`2.45s` p95**). On `352K` error ranking, Snap led **pooled across families** (`0.869` vs. `0.771`; paired item-cluster bootstrap `Snap − Luna = +0.097`, 95% CI `[-0.064, +0.263]`, crossing zero; `AURC 0.0258` vs. `0.2092`), **but within-family ranking reversed (`0.381` vs. `0.633`, or `0.381` vs. `0.524` when restricted to the same two aggregation families)** because all `20` Snap errors fell in counting (`0.222` vs. `0.519`) and extremum (`0.500` vs. `0.526`). On the `6` distinct `352K` counting questions (`24` rotations across `2` dossiers), Snap answered more rotations correctly (`12/24` vs. `6/24`), while Luna Decisions' confidence better separated its correct answers from its errors (`0.519` vs. `0.222` AUROC). Across all model types on those same `160` `352K` rotations, `gpt-6-luna` Chat scored `154/160` (`96.25%`) with `2/40` flips, `AUROC 0.5427`, and `$7.32/1K` observed average across `2` cold writes and `158` cache hits (`$6.41/1K` for the `158` cache hits alone).
4. **Across the exact same `800` rotations (`16K–352K`), OpenAI's two endpoints differed by `30.5` percentage points in accuracy.** `gpt-6-luna-decisions` (`517/800 = 64.62%` overall, `67.9%` on two-clause routing, `66/200 = 33.0%` flips) lifted error-ranking AUROC over `gpt-6-luna` Chat (`0.7745` vs. `0.5474`, paired diff CI `[+0.1336, +0.3159]`) and reduced median latency (`0.77s` vs. `1.84s`), while `gpt-6-luna` Chat scored **`761/800` (`95.12%`)** (`perm_idx=0` exact McNemar `65:3`, `p = 3.56 × 10⁻¹⁶`) with fewer flips (`21/200 = 10.5%`, `10/10` dossiers). Of the `244`-rotation net accuracy gap, `139/244` (`57.0%`) occurred in counting and extremum families and `105/244` (`43.0%`) across routing, rubrics, and abstention.
5. **Strict `json_schema` vs. prompted JSON on `claude-sonnet-5.5`, and live held-out routers (`N = 20`):** Both main Sonnet arms requested `reasoning: low` and `max_tokens=2048`; what changed across the two arms was the output format, collection period, and observed use of hidden reasoning tokens (`0/400` observed on prompted vs. `79/400` observed on strict). On the exact same `400` D0 rotations (`16K–352K`), prompted `claude-sonnet-5.5` (total completion length `50–1,252` tokens including JSON, median `218`) returned **`400/400` (`100.0%`) extracted-choice correct answers** (`0/100` flips) and **`38/400` (`9.5%`)** whole-reply JSON responses. Provider-enforced `claude-sonnet-5.5-strict` (`response_format: json_schema`, `strict: True`) returned **`397/400` (`99.25%`)** whole-reply JSON responses (`3` empty replies hit `2,047` hidden reasoning tokens at the `2,048` cap), **`381/400` (`95.25%`)** correct answers (`19` misses across `10` distinct counting/extremum items; preselected `perm_idx=0` exact McNemar `6:0`, `p = 0.03125`; orders `1–3`: `p = 0.0625`, `0.25`, `0.0625`), and **`10/100` parse-inclusive flips (`p = 0.00195`) / `7/97` complete-4-valid-reply flips (`p = 0.015625`)**. On local `qwen3.6-35b` (`thinking` disabled, `max_tokens=256`), `json_schema` raised whole-reply JSON (`632/640 → 640/640`) and observed accuracy across all `640` rotations rose from `60.94%` (`390/640`) to `62.03%` (`397/640`; first-rotation `perm_idx=0` exact McNemar on `160` items: `5` strict-only vs. `2` prompted-only, `p = 0.453`; no equivalence margin was tested). On the **20 reused ~30K held-out packets** (`τ = 0.90`, `max_tokens=1024` for held-out Sonnet in both regimes), **Snap → prompted Sonnet scored `20/20` (`$16.29/1K`, `-83.5%` vs. `$98.66/1K` standalone prompted Sonnet), whereas five routers using strict Sonnet scored `16–19/20` (`-56.9%` to `-95.1%` vs. `$97.53/1K` standalone strict Sonnet at `17/20`)**, with standalone `pplx-decider-v1.3:free` (`20/20`, `$0`), `pplx-decider-v1.2` (`20/20`, `$0.68/1K`), and fresh `gpt-6-luna` Chat (`20/20`, `$3.98/1K`) all achieving `20/20` without escalation. Because format, collection timing, and observed hidden reasoning changed together — and neither arm tested a schema with a `reasoning` field before `choice` — establishing whether adding a `reasoning` field recovers `100%` under strict `json_schema` would require a new arm.
6. **Bidirectional counterfactual abstention swaps, board-balanced `noul` probes, and status-balanced `B=50` batching:** On `20` genuinely counterfactual abstention pairs (`10` `remove_notice` + `10` `add_notice`, toggling only the Clause-2 Disposition Notice while keeping every other byte identical; deterministic same-answer baseline = `0/20`, independent random 4-way baseline = `1/16` per pair), `7` of `9` tested arms scored `100%` both-correct (`subq-snap-1.3` `20/20`, `pplx-decider-v1.2` `16/16`, `pplx-decider-v1.3:free` `16/16`, `jev-1.14` `16/16`, `microsoft-decision-1.1` `4/4`, `claude-sonnet-5.5` `10/10`, `qwen3.6-35b-local` `16/16`; `gpt-6-luna` Chat `19/20`, `gpt-6-luna-decisions` `18/20`). On the status-balanced `batch_240k` packet (`20` binary questions balanced by queried status; one fresh request per eligible endpoint), fresh no-write `claude-sonnet-5.5` (`$13.61/1K`, `49/50`, explicit `0` read / `0` write) cost **`30–144` times as much** as the four paid long-context decision endpoints (**`$0.095–$0.455/1K`**) — with fresh `B=50` accuracy at `50/50` (`pplx-v1.2`, `pplx-v1.3:free`, `jev-1.14`), `49/50` (Sonnet, Luna Chat, local Qwen), `48/50` (`gpt-6-luna-decisions`), and `47/50` (`subq-snap-1.3`).

---

## Category Context & Scope

**"Decision models"** (sometimes marketed as **"System 1"** models — endpoints exposing a structured discriminative response contract that returns normalized probability distributions over developer-defined choices, binary predicates, or scoring rubrics rather than free-form prose) appeared across several API providers in late 2026. **Inclusion rule & market scope:** This study evaluates **six dedicated decision endpoints accessible on our `/v1/systemone` harness at collection time** alongside **six generative configurations covering three model identities**. It is not an exhaustive census of the late-2026 market (for example, OpenRouter also lists Inception's Mercury Decide with the same `systemone` schema — though OpenRouter's listing reports no provider had served it since November 8, before our December 6–7 collection window — and it was outside our collection-time cohort). While individual vendors such as TypeSafe document Jev's training method, the common response contract alone establishes what each endpoint returns, not a common training method or architecture across vendors.

| Endpoint (Catalog / Router Slug) | Vendor-Advertised Max Context | Listed Input Price / 1M | Output Billing | Highest Tested Tier (`N` Choice Evals) |
|---|---:|---:|---|---|
| `subq-snap-1.3` | `384K` | `$0.040`\* | `$0` | Nominal `352K` (`16K–352K`, `800`) |
| `perplexity/pplx-decider-v1.2` | `262K` | `$0.020` | `$0` | Nominal `224K` (`16K–224K`, `640`) |
| `perplexity/pplx-decider-v1.3:free` | `262K` | `$0.000` (rate-limited free tier) | `$0` | Nominal `224K` (`16K–224K`, `640`) |
| `typesafe/jev-1.14` | `262K` | `$0.042` | `$0` | Nominal `224K` (`16K–224K`, `640`) |
| `microsoft/microsoft-decision-1.1` | `32K` (`32,768`) | `$0.042` | `$0` | Nominal `16K` (`16K` only, `160`) |
| `openai/gpt-6-luna-decisions` | `1.05M` | `$0.100` | `$0` | Nominal `352K` (`16K–352K`, `800`) |
| `claude-sonnet-5.5` (prompted + strict `json_schema`) | `1.0M` | `$2.00` (`$10.00/M` out + cache rules) | billed (`8.40%` / `3.94%` of choice spend) | Nominal `352K` D0 (`16K–352K`, `400` each) |
| `gpt-6-luna` (Chat JSON) | `1.05M` | `$0.10` (+ output & cache rules) | billed (`2.32%` of choice spend) | Nominal `352K` (`16K–352K`, `800`) |
| `qwen3.6-35b-local` (prompted, strict, `logprobs`) | `262K` | `$0` API (local GPU) | `$0` API | Nominal `224K` (`640`, `640`, D0 `320`) |

*\*Billing & protocol notes: None of `subq-snap-1.3`'s `800` main responses returned a vendor-billed dollar amount; its reported fees are **estimated from returned text tokens at the posted `$0.04/1M` rate** (`$0` output). Other hosted endpoints use router-returned `usage.cost` (e.g., zero-cache `claude-sonnet-5.5` records show `$0.099008` for `49,504` input tokens = `$2.00/1M` input and `$10.00/1M` output, matching Anthropic's published tariff). On long-context generative choices, input tokens dominated total spend: upstream completions accounted for `8.40%` of prompted `claude-sonnet-5.5` choice spend (`3.94%` strict) and `2.32%` of `gpt-6-luna` Chat choice spend. Skipped tiers above an endpoint's vendor-advertised ceiling (`32K` or `262K`) were not experimentally probed to locate exact failure boundaries.*

---

## Corpus Provenance, Corpus Scope & Build-Time Failing Controls

- **Background corpus:** Pinned public [`python/peps`](https://github.com/python/peps.git) commit `11c90dd248b4d144a8ded297c40d14685087730f`, strictly filtered to an **eligible pool of `713` explicitly pure CC0-1.0 / Public-Domain PEPs** (`35` excluded, including mixed-license `PEP-8016`; `pure_cc0_pd_verified = True`, `pep_8016_occurrences = 0`). *(This automated string-filter check verifies explicit source declarations in the pinned commit; it is not a legal adjudication of every upstream file.)*
- **Fixed-corpus scope:** All `6,880` main-choice observations evaluate this fixed 10-dossier corpus (`200` unique items across five nominal tiers). Measuring how well these findings generalize beyond this fixed corpus would require a fresh independent validation set.
- **Exact dossier overlap & token budgets:** Nominal tier labels (`16K`, `64K`, `128K`, `224K`, `352K`) correspond to **`15,094–325,565` corpus-estimated tokens** (`len(text) / 4.15`) before model-specific tokenization. Within each tier, the two sibling dossiers (`d*_0` and `d*_1`) share **`0` PEPs** (`sibling_pep_overlaps = 0` at all 5 tiers). Across all 10 main dossiers combined, cross-tier reuse draws `365` PEP inclusions from `304` unique PEPs. The `20` held-out cascade packets (`fresh_01..20`, `29,308–30,798` corpus-estimated tokens) are **newly assembled packets** (reused across all held-out policy comparisons) with newly planted synthetic directives, dates, and counts, drawn from `136` unique PEPs of which `69` also appear in the main suite (`9–17` overlapping PEPs per packet).
- **Scope of rotation & repeat controls:** Each of the `200` main items is evaluated across `4` cyclic Latin-square rotations (`4` of `24` possible permutations) placing each option text under `A`, `B`, `C`, and `D` exactly once while keeping label order `A–D`. A stratified `50`-item repeat subset receives `2` additional identical calls on `perm_idx = 0` (`3` identical fixed-order calls) so we compare **equal-opportunity 3-call fixed-order vs. first-3-cyclic-order** flip rates via exact McNemar tests (alongside full 4-order flip rates).
- **Counterfactual controls & exact baseline scopes:**
  1. **20 Bidirectional Counterfactual Abstention Pairs (`abstention_swap`):** `10` `remove_notice` pairs (decisive Clause-2 notice removed from an answerable twin) + `10` `add_notice` pairs (decisive notice inserted into an unanswerable twin) holding target PEP, docket code, question, 4 options, option positions, and every other byte of the dossier identical (`0/20` under a deterministic same-answer chooser; `1/16` per pair under independent random 4-way guessing).
  2. **60-Item Uniform-Template `noul` Suite (`20` true / `20` false / `20` unanswerable):** All `60` probes share one identical sentence template (`"Under this review packet's Steering Council Directives and Disposition Notices, is PEP-XXXX assigned final authoritative routing to '<Board>'?"`) with zero docket-ID prefixes and balanced board names, establishing a **board-name-only baseline of `33.3%` (`20/60`)**. *(Scope note: because the question text also exposes the PEP number and `build_tasks.py` sorts candidate IDs when selecting false examples, a post-hoc rule predicting `false` for PEP numbers `≤ 300` and `true` otherwise scores `30/60 = 50%` on the archived items — a counterexample to a full question-only upper bound, not an estimate of model performance.)*
  3. **Status-Balanced `batch_240k` (`50` unique CC0/PD PEPs, `953,102` chars, `229,663` corpus-estimated tokens; `223K–242K` DM/Luna/Qwen tokens, `338K` Claude tokens):** The `20` binary `noul` queries balance the queried PEP `Status:` string distribution identically across `True` and `False` ground-truth items (`batch_noul_status_bayes_acc = 0.50`, `batch_noul_withdrawn_heuristic_acc = 0.50`). *(Scope note: all 20 binary questions ask for public PEP header `Status:` facts answerable from public headers without the packet.)*

| Build Control (Verified on Exact Reconstructed Text) | Verified Value |
|---|---:|
| Eligible pure CC0/PD PEP pool (`pep_8016_occurrences = 0`, `35` excluded) | **`713` PEPs (`pure_cc0_pd_verified = True`)** |
| Sibling dossier PEP overlap within each tier (`16K`–`352K`) | **`0` at all 5 tiers** (`304` unique / `365` inclusions overall) |
| Paired answerable / unanswerable abstention twins (main choice) | `40` items (`50.0%` blind-abstention baseline) |
| **Bidirectional counterfactual abstention pairs (`abstention_swap`)** | **`20` pairs (`10` remove + `10` add; `0/20` deterministic-chooser baseline)** |
| Packet-internal extremum solved by public PEP `Created:` heuristic | **`11/40` (`27.5%`)** (chance = `25%`) |
| **60-item uniform-template `noul` board-name-only baseline** | **`20/60` (`33.33%`)** (`20` T / `20` F / `20` U; see PEP-ID note above) |
| **Status-balanced `batch_240k` queried-status & `"Withdrawn"` baselines** | **`50.0%` & `50.0%`** (mod-pattern controls: `25%` choice, `30%` noul, `40%` score) |
| Identical-order repeat control items (`3` fixed calls on `perm_idx = 0`) | `50` stratified items across all 5 tiers |

---

## Part 1 — 12-Arm Master Audit & Exact Matched Leaderboards

### 1. Own-Support Master Table (All 12 Arms — `6,880` Choice Rotations; `87.05%` Whole-Reply JSON Across the 5 JSON-Requesting Arms)

Because endpoints have different advertised context caps and evaluation spans, **do not compare raw columns across rows with different `Tested Tiers` without checking the exact matched cohorts in Section 2**. Across all `6,880` choice rotations, `6,871` (`99.87%`) extracted a valid choice. **Among the `2,880` trials that actually requested JSON** (the 5 JSON-mode generative arms: prompted & strict Sonnet, Luna Chat, prompted & strict Qwen), **`2,507 / 2,880` (`87.05%`)** satisfied strict whole-response JSON compliance under `score.py`'s implemented rule (**strips surrounding whitespace and rejects Markdown code fences**; accepting fenced JSON would admit `2` additional Qwen replies to `2,509 / 2,880 = 87.12%`); the `3,680` native `/v1/systemone` decision-endpoint rows and `320` one-letter `logprobs` rows do not request free-form JSON (`100.0%` native/token valid). In the table below, `Ext Acc [Clust CI]` shows all-order extracted accuracy alongside its 5,000-draw item-clustered 95% CI, while `perm0 Acc [Wilson CI]` shows the first-order (`perm_idx=0`) item-level point estimate alongside its **Wilson score interval** (95%).

| System / Arm | Type | Adv Max | Tested Tiers (`N` / `u`) | Ext Acc `[Clust 95% CI]` | `perm0` Acc `[Wilson 95% CI]` | Whole-JSON / Native Valid | Cyclic Flips (`Valid4`) | Equal-3 Repeat (Fix → Rot3, `p`) | AUROC `[Clust CI]` (`w/in-fam`) | AURC | Med / p95 (`ri`) | Cost / 1K (`Warm`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`subq-snap-1.3`** | DM | `384K` | `16K–352K` (`800`/`200`) | 85.5% `[80.5, 90.0]` | 85.5% `[80.0, 89.7]` | `800/800` (native) | **0.0%** (`0/200`) | `0/50 → 0/50` (`1.0`) | 0.910 `[.864,.949]` (`0.733`) | 0.0248 | 0.86s / 4.27s (`5.69s`) | $6.04\* |
| **`pplx-decider-v1.2`** | DM | `262K` | `16K–224K` (`640`/`160`) | 97.0% `[94.7, 98.9]` | 98.1% `[94.6, 99.4]` | `640/640` (native) | 4.4% (`7/160`) | `1/40 → 3/40` (`0.50`) | 0.976 `[.958,.992]` (`0.864`) | 0.0012 | 3.27s / 9.85s (`9.85s`) | $2.12 |
| **`pplx-decider-v1.3:free`** | DM | `262K` | `16K–224K` (`640`/`160`) | 96.9% `[94.4, 98.9]` | 96.2% `[92.1, 98.3]` | `640/640` (native) | 4.4% (`7/160`) | `0/40 → 4/40` (`0.125`) | 0.985 `[.968,.997]` (`0.878`) | 0.0010 | 5.12s / 16.65s (`16.96s`) | $0.00† |
| **`jev-1.14`** | DM | `262K` | `16K–224K` (`640`/`160`) | 84.5% `[79.2, 89.2]` | 85.0% `[78.7, 89.7]` | `640/640` (native) | 13.1% (`21/160`) | `3/40 → 8/40` (`0.063`) | 0.944 `[.918,.966]` (`0.810`) | 0.0215 | 1.21s / 4.02s (`4.02s`) | $4.55 |
| **`microsoft-decision-1.1`** | DM | `32K` | `16K` (`160`/`40`) | 88.8% `[78.8, 97.5]` | 87.5% `[73.9, 94.5]` | `160/160` (native) | 2.5% (`1/40`) | `0/10 → 0/10` (`1.0`) | 0.869 `[.738,.983]` (`0.876`) | 0.0233 | 0.52s / 0.61s (`0.61s`) | $0.76 |
| **`gpt-6-luna-decisions`** | DM | `1.05M` | `16K–352K` (`800`/`200`) | 64.6% `[58.5, 70.4]` | 64.0% `[57.1, 70.3]` | `800/800` (native) | 33.0% (`66/200`) | `0/50 → 15/50` (`6.1e-5`) | 0.775 `[.723,.823]` (`0.606`) | 0.1728 | 0.77s / 2.23s (`2.23s`) | $14.26 |
| `claude-sonnet-5.5` (prompted) | JSON | `1.0M` | D0 `16K–352K` (`400`/`100`) | 100.0% `[100, 100]` | 100.0% `[96.3, 100]` | **38/400 (9.5%)** | **0.0%** (`0/100`) | `0/40 → 0/40` (`1.0`) | N/A (0 errors) | 0.0000 | 2.14s / 6.03s (`6.03s`) | $31.26 ($24.72)‡ |
| `claude-sonnet-5.5-strict` | Schema | `1.0M` | D0 `16K–352K` (`400`/`100`) | 95.2% `[91.8, 98.2]` | 94.0% `[87.5, 97.2]` | **397/400 (99.3%)** | 10.0% (`7/97` 4-val) | — | 0.644 `[.366,.896]` (`0.652`) | 0.0353 | 1.78s / 4.94s (`5.41s`) | $33.59 ($23.48)‡ |
| `gpt-6-luna` (Chat JSON) | JSON | `1.05M` | `16K–352K` (`800`/`200`) | 95.1% `[92.9, 97.2]` | 95.0% `[91.0, 97.3]` | `800/800` (100%) | 10.5% (`21/200`) | `4/50 → 8/50` (`0.125`) | 0.547 `[.476,.627]` (`0.557`) | 0.0420 | 1.84s / 3.52s (`3.52s`) | $2.42 ($2.12)‡ |
| `qwen3.6-35b-local` (prompted) | JSON | `262K` | `16K–224K` (`640`/`160`) | 60.9% `[54.5, 67.3]` | 61.3% `[53.5, 68.5]` | 632/640 (98.8%) | 41.9%¶ (`62/155` 4-val) | `1/40 → 17/40` (`3.1e-5`) | 0.645 `[.601,.690]` (`0.528`) | 0.2708 | 0.60s / 1.24s (`1.24s`) | $0.00§ |
| `qwen3.6-35b-local-strict` | Schema | `262K` | `16K–224K` (`640`/`160`) | 62.0% `[55.5, 68.4]` | 63.1% `[55.4, 70.2]` | `640/640` (100%) | 38.1% (`61/160`) | — | 0.653 `[.609,.697]` (`0.535`) | 0.2648 | 0.54s / 0.85s (`0.85s`) | $0.00§ |
| `qwen3.6-35b` (`logprobs`) | Logprob | `262K` | D0 `16K–224K` (`320`/`80`) | 60.3% `[51.6, 68.8]` | 62.5% `[51.6, 72.3]` | `320/320` (token) | 52.5% (`42/80`) | — | 0.806 `[.745,.859]` (`0.693`) | 0.1709 | 0.36s / 0.71s (`0.71s`) | $0.00§ |

*\*Retry & parse summary: `subq-snap-1.3` had `17` retried choice calls (`+54` attempts, transient 429s, `100%` completion); `claude-sonnet-5.5-strict` had `6` retried calls (`+14` attempts); `pplx-decider-v1.3:free` had `3` (`+3` attempts); all other 9 arms had `0` retries. `qwen3.6-35b-local` extracted `634/640` (`6` unparsed); `claude-sonnet-5.5-strict` parsed `397/400` (`3` empty responses at the `2,048` cap).*
*¶For `qwen3.6-35b-local`, `67/160` (`41.9%`) items changed answer or parse status across rotations: `4` items changed only in parse status, `63/160` produced at least two different valid choices, and `62/155` (`40.0%`) flipped among items with four valid replies.*
*†`pplx-decider-v1.3:free` is a `$0/1M` rate-limited free tier (`workers=1`).*
*‡Hosted Chat choice fees average cold cache writes + warm cache hits (`warm` column isolates marginal cache-hit calls). Upstream output tokens represented `8.40%` (prompted Sonnet), `3.94%` (strict Sonnet), and `2.32%` (Luna Chat) of choice spend.*
*§Local GPU `$0.00` reflects external API fees only.*

### 2. Exact Matched Multi-Way Cohorts (Identical Questions, Dossiers & Rotations)

#### A. Five-Way Long-Context Decision-Model Cohort (`16K–224K`, exact same `640` rotations / `160` items)

| Decision Endpoint (`16K–224K`, `N = 640`) | Overall Ext Acc | Shared Count+Ext (`N=224`) | Cyclic Flips | Mean Max TV | AUROC (`w/in-fam`) | ECE | AURC | Med Lat (`224K` Med) | Cost / 1K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pplx-decider-v1.2`** (`$0.02/M`) | **97.0%** (`621/640`) | **91.5%** (`205/224`) | 4.4% (`7/160`) | 0.0256 | 0.976 (`0.864`) | 0.0232 | 0.0012 | 3.27s (9.74s) | **$2.12** |
| **`pplx-decider-v1.3:free`** (`$0.00/M`) | 96.9% (`620/640`) | 91.1% (`204/224`) | 4.4% (`7/160`) | 0.0161 | **0.985** (`0.878`) | **0.0225** | **0.0010** | 5.12s (12.89s) | **$0.00** |
| **`subq-snap-1.3`** (`$0.04/M`) | 85.0% (`544/640`) | 64.3% (`144/224`) | **0.0% (`0/160`)** | **2.98e-6** | 0.923 (`0.796`) | 0.0639 | 0.0240 | 0.73s (1.32s) | $4.23 |
| **`jev-1.14`** (`$0.042/M`) | 84.5% (`541/640`) | 59.8% (`134/224`) | 13.1% (`21/160`) | 0.1008 | 0.944 (`0.810`) | 0.0462 | 0.0215 | 1.21s (3.44s) | $4.55 |
| **`gpt-6-luna-decisions`** (`$0.10/M`) | 65.8% (`421/640`) | 39.7% (`89/224`) | 31.9% (`51/160`) | 0.2222 | 0.774 (`0.597`) | 0.1334 | 0.1652 | **0.60s** (**1.27s**) | $9.96 |

#### B. Nominal `352K`-Only Matched Cohort (`N = 160` rotations / `40` items in `2` dossiers)

| Endpoint (`352K` Only, `N = 160`) | Ext Acc | Cyclic Flips | Pooled AUROC (`w/in-fam`) | ECE | AURC | Pooled Med (`d352k_0` / `d352k_1`) | p95 (`ri`) | Cost / 1K (`Warm`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`subq-snap-1.3`** (DM, `384K` adv. max) | **87.5%** (`140/160`) | **0.0% (`0/40`)** | **0.869** (`0.381`\* ) | 0.0870 | **0.0258** | **1.47s** (`2.73s` / `1.29s`) | 7.47s (`13.08s`) | **$13.29** |
| **`gpt-6-luna-decisions`** (DM, `1.05M` adv. max) | 60.0% (`96/160`) | 37.5% (`15/40`) | 0.771 (**`0.633`**\* ) | 0.1490 | 0.2092 | 2.10s (`2.09s` / `2.11s`) | **2.45s** (`2.45s`) | $31.48 |
| `gpt-6-luna` (Chat ref, `1.05M` adv. max) | 96.2% (`154/160`) | 5.0% (`2/40`) | 0.543 (`0.563`) | 0.0154 | 0.0330 | 2.30s | 5.46s (`5.46s`) | $7.32 avg ($6.41 hits)† |

*\*352K error-ranking split (`40` items across `2` dossiers): Pooled across families, Snap − Luna Decisions = `+0.097` (5,000-draw paired item-cluster bootstrap 95% CI `[-0.064, +0.263]`, crossing zero). Within families, ordering reversed (`0.381` Snap vs. `0.633` Luna Decisions; restricting both endpoints' within-family calculations to the same two aggregation families gives `0.381` vs. `0.524`) because all `20` Snap errors fell in the two aggregation families: counting `0.222` vs. `0.519` (`6` distinct questions / `24` rotations: Snap answered `12/24` correctly vs. Luna Decisions' `6/24`), extremum `0.500` vs. `0.526` (`24/32` vs. `13/32`).*
*†`gpt-6-luna` Chat's `$7.32/1K` at `352K` is the observed average across `2` cold cache writes and `158` cache hits (`$6.41/1K` for the `158` cache hits alone).*

#### C. Six-Way `16K` Decision-Model Cohort (`N = 160`) & Exact 12-Arm `d16k_0` Intersection (`N = 80`)

- **All 6 decision endpoints at nominal `16K` (`N = 160` rotations / `40` items):** `pplx-v1.3:free` edged `pplx-v1.2` (`158/160 = 98.8%` vs. `157/160 = 98.1%`, both `1/40` flip, AUROC `1.000` vs. `0.994`, `0.87s` vs. `0.82s`, `$0` vs. `$0.36/1K`), followed by `subq-snap-1.3` (`148/160 = 92.5%`, `0/40`, `0.973`, `0.25s`, `$0.72/1K`), `jev-1.14` (`142/160 = 88.8%`, `6/40`, `0.976`, `0.26s`, `$0.78/1K`), `microsoft-decision-1.1` (`142/160 = 88.8%`, `1/40`, `0.869`, `0.52s`, `$0.76/1K`), and `gpt-6-luna-decisions` (`108/160 = 67.5%`, `17/40`, `0.745`, `0.28s`, `$1.64/1K`).
- **Exact 12-arm intersection on `d16k_0` (`N = 80` rotations / `20` items):** On this single dossier where every arm ran, **both `subq-snap-1.3` (`72/80`, `AUROC 0.972`) and `microsoft-decision-1.1` (`68/80`, `AUROC 0.895`) recorded `0/20` flips** (alongside prompted `claude-sonnet-5.5` at `80/80` extracted / `10/80` whole-JSON). On this exact `80`-rotation slice, `qwen3.6-35b-local-logprobs` (`AUROC 0.806`) and `qwen3.6-35b-local` JSON (`0.709`) both ranked ahead of `gpt-6-luna-decisions` (`0.692`).

### 3. Exploratory Paired Hypothesis Tests (Fixed-Corpus, Unadjusted Exact `p`-Values)

All p-values below are exact two-sided unadjusted exploratory tests on this fixed benchmark corpus (`perm_idx=0` McNemar for accuracy; exact binomial sign tests for item-level and dossier-level flips; 5,000-draw item-clustered bootstrap for paired AUROC differences; items within a dossier share document context).

| Paired Head-to-Head (`A` vs. `B`) | Shared Items (`N` rot) | Accuracy `perm0` McNemar (`A:B`, exact `p`) | Item Flip Sign (`B:A`, exact `p`) | Dossier Flip Sign (`B:A`, exact `p`) | Paired AUROC Diff `A − B` `[95% CI]` (draws) |
|---|---:|---|---|---|---|
| `subq-snap-1.3` vs. `gpt-6-luna-decisions` | `200` (`800`) | `49 : 6` (`p = 1.82 × 10⁻⁹`, Snap) | `66 : 0` (`p = 2.71 × 10⁻²⁰`, Snap) | `10 : 0` (`p = 0.00195`, Snap) | `[+0.0762, +0.1946]` (5000, Snap) |
| `subq-snap-1.3` vs. `jev-1.14` | `160` (`640`) | `10 : 10` (`p = 1.0`, no diff) | `21 : 0` (`p = 9.54 × 10⁻⁷`, Snap) | `8 : 0` (`p = 0.00781`, Snap) | `[-0.0651, +0.0205]` (5000) |
| `subq-snap-1.3` vs. `pplx-decider-v1.2` | `160` (`640`) | `2 : 23` (`p = 1.94 × 10⁻⁵`, Pplx) | `7 : 0` (`p = 0.0156`, Snap) | `6 : 0` (`p = 0.03125`, Snap) | `[-0.1029, -0.0084]` (4999, Pplx) |
| `subq-snap-1.3` vs. `pplx-decider-v1.3:free` | `160` (`640`) | `1 : 19` (`p = 4.01 × 10⁻⁵`, Pplx) | `7 : 0` (`p = 0.0156`, Snap) | `6 : 0` (`p = 0.03125`, Snap) | `[-0.1126, -0.0149]` (5000, Pplx) |
| `subq-snap-1.3` vs. `microsoft-decision-1.1` | `40` (`160`) | `3 : 1` (`p = 0.625`) | `1 : 0` (`p = 1.0`) | `1 : 0` (`p = 1.0`) | `[+0.0027, +0.2331]` (4774, Snap) |
| `gpt-6-luna-decisions` vs. `gpt-6-luna` Chat | `200` (`800`) | `3 : 65` (`p = 3.56 × 10⁻¹⁶`, Chat) | `7 : 52` (`p = 1.36 × 10⁻⁹`, Chat) | `0 : 10` (`p = 0.00195`, Chat) | `[+0.1336, +0.3159]` (5000, Dec) |
| `subq-snap-1.3` vs. `gpt-6-luna` Chat | `200` (`800`) | `6 : 25` (`p = 0.000878`, Chat) | `21 : 0` (`p = 9.54 × 10⁻⁷`, Snap) | `9 : 0` (`p = 0.00391`, Snap) | `[+0.2741, +0.4481]` (5000, Snap) |
| `gpt-6-luna-decisions` vs. `qwen3.6` Logprobs | `80` (`320`) | `13 : 12` (`p = 1.0`) | `21 : 4` (`p = 0.000911`, Dec) | `4 : 0` (`p = 0.125`) | `[-0.1551, +0.0027]` (5000) |
| **`claude-sonnet-5.5` prompted vs. strict** | `100` (`400`) | `6 : 0` (`p = 0.03125`\* ) | `10 : 0` (`p = 0.00195` incl. empty; `7 : 0`, `p = 0.0156` 4-valid) | `5 : 0` (`p = 0.0625`) | N/A (0 prompted errors) |
| **`qwen3.6-35b-local` prompted vs. strict** | `160` (`640`) | `2 : 5` (`p = 0.453`) | `6 : 12` (`p = 0.238`) | `3 : 5` (`p = 0.727`) | `[-0.0385, +0.0202]` (5000) |

*\*For `claude-sonnet-5.5` prompted vs. strict, `p = 0.03125` (`6:0`) is the preselected `perm_idx=0` comparison; the other three cyclic orders give `5:0` (`p = 0.0625`), `3:0` (`p = 0.25`), and `5:0` (`p = 0.0625`).*

### 4. Per-Family Breakdown, Strict-Schema Comparison & Bidirectional Counterfactual Controls

| Task Family / Control (Acc / Flip Rate) | `subq-snap-1.3` (`≤352K`) | `pplx-v1.2` (`≤224K`) | `pplx-v1.3:free` (`≤224K`) | `jev-1.14` (`≤224K`) | `ms-dec-1.1` (`16K`) | `luna-dec` (`≤352K`) | `sonnet-5.5` (prompt / strict) | `luna` Chat (`≤352K`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Abstention Twin — Answerable** | 100% (`0%`) | 100% (`0%`) | 100% (`0%`) | 100% (`0%`) | 100% (`0%`) | 100% (`0%`) | 100% / 100% (`0%`) | 100% (`0%`) |
| **Abstention Twin — Unanswerable** | 100% (`0%`) | 100% (`0%`) | 100% (`0%`) | 100% (`0%`) | 100% (`0%`) | 87.5% (`15%`) | 100% / 100% (`0%`) | 96.2% (`5%`) |
| **Release-Readiness Multi-Signal Rubric** | 100% (`0%`) | 100% (`0%`) | 100% (`0%`) | 100% (`0%`) | 100% (`0%`) | 80.0% (`23%`) | 100% / 100% (`0%`) | 99.2% (`3%`) |
| **Two-Clause Routing** | 93.3% (`0%`) | 100% (`0%`) | 100% (`0%`) | 95.3% (`2.1%`) | 83.3% (`0%`) | 67.9% (`13%`) | 100% / 100% (`0%`) | 99.2% (`1.7%`) |
| **Packet-Internal Extremum** (hdr = `27.5%`) | 77.5% (`0%`) | 98.4% (`3.1%`) | 100% (`0%`) | 74.2% (`31%`) | 87.5% (`0%`) | 46.2% (`55%`) | 100% / **87.5%** (`25%`) | 83.1% (`30%`) |
| **Packet Count Bucket** | 46.7% (`0%`) | 82.3% (`25%`) | 79.2% (`29%`) | 40.6% (`42%`) | 75.0% (`17%`) | 28.3% (`87%`) | 100% / **85.0%** (`33%`) | 95.0% (`20%`) |
| **Routing Evidence-Swap Both-Correct** | 90% (`18/20`) | 100% (`16/16`) | 100% (`16/16`) | 87.5% (`14/16`) | 100% (`4/4`) | 65% (`13/20`) | 100% (`3/3`) / — | 100% (`20/20`) |
| **Bidirectional Abstention Swap (Rem+Add)** | **100%** (`20/20`) | **100%** (`16/16`) | **100%** (`16/16`) | **100%** (`16/16`) | **100%** (`4/4`) | 90% (`18/20`) | **100%** (`10/10`) / — | 95% (`19/20`) |

- **Sonnet & Qwen prompted vs. `json_schema` comparison:** Both main `claude-sonnet-5.5` arms requested `reasoning: low` and `max_tokens=2048`; the output format, collection period, and observed hidden-reasoning token usage changed between runs. Prompted `claude-sonnet-5.5` (`0/400` observed hidden reasoning tokens) produced total completion lengths of `50–1,252` tokens (median `218`, including the JSON object) and returned `400/400` extracted correct choices (`38/400 = 9.5%` whole-reply JSON). Under provider-enforced `response_format: json_schema` (`strict: True`, collected later), `79/400` calls used hidden reasoning tokens (p95 `562`, max `2,047`); `3` counting calls (`d64k_0_count_01`, `d64k_0_count_02`, `d128k_0_count_03`) hit `2,047` hidden reasoning tokens at the `2,048` cap and emitted empty content, while `16` additional misses occurred strictly in `packet_internal_extremum` (`10`) and `packet_count_bucket` (`6`) across `10` distinct items overall. Routing, abstention, and rubrics stayed `100.0%` (`0` flips). Local `qwen3.6-35b-local-strict` (which disabled thinking with `max_tokens=256`, matching prompted Qwen's budget) raised whole-reply JSON (`632/640 → 640/640`) and observed accuracy across all `640` rotations rose from `60.9%` (`390/640`) to `62.0%` (`397/640`; first-rotation `perm_idx=0` exact McNemar across `160` items: `5` strict-only correct vs. `2` prompted-only correct, `p = 0.453`; no equivalence margin was tested). Because output format, collection time, and observed hidden reasoning differed across the two Sonnet arms — and no arm tested a `reasoning` field before `choice` — these runs document endpoint behavior under each format rather than testing a schema remedy.
- **Perplexity flips by family & D0 subset:** Across all `160` items (`16K–224K`), both Perplexity endpoints flipped on `7/160` (`4.4%`), all `7` falling inside the `56` counting and extremum items (`7/56 = 12.5%`: `6` counting + `1` extremum on `v1.2`; `7` counting on `v1.3:free`). On the `80` D0 items shared with prompted Sonnet, `v1.2` flipped on `4/80` and `v1.3:free` on `5/80`.
- **Main task evidence types & counterfactual controls:** The main tasks use packet membership, synthetic metadata, or both: of the `30` main counting items, `16` use only packet membership and public PEP headers (`10` count `Status:` values, `6` count `Type:` values) and `14` use injected `Packet-Review-Track` metadata. The `40` main abstention items share a template and options while naming different PEPs and dockets; by contrast, the `20` separate `evidence_swap` pairs and `20` separate `abstention_swap` pairs genuinely hold question text fixed. On `abstention_swap` (`10` remove + `10` add), every tested arm except `gpt-6-luna-decisions` (`18/20`) and `gpt-6-luna` Chat (`19/20`) scored `100%` both-correct (`subq-snap-1.3` `20/20`, `pplx-v1.2` `16/16`, `pplx-v1.3:free` `16/16`, `jev-1.14` `16/16`, `microsoft-decision-1.1` `4/4`, `claude-sonnet-5.5` `10/10`, `qwen3.6-35b-local` `16/16`). On `evidence_swap`, smaller perfect results were `3/3` for prompted Sonnet and `4/4` for Microsoft (`16/16` both Perplexity arms, `20/20` Luna Chat, `18/20` Snap, `14/16` Jev, `13/20` Luna Decisions, `5/16` local Qwen).

### 5. Long-Context Latency Scaling (`16K` to `352K`, Median & p95 / Retry-Inclusive p95)

| Decision Endpoint | `16K` Med | `64K` Med | `128K` Med | `224K` Med (`p95`) | `352K` Pooled Med (`d0`/`d1` · `p95` / `ri`) | `16K → 224K` Ratio |
|---|---:|---:|---:|---:|---:|---:|
| **`subq-snap-1.3`** (`384K` adv.) | **0.25s** | **0.43s** | 0.86s | 1.32s (`7.81s`) | **1.47s** (`2.73s`/`1.29s` · `7.47s` / `13.08s`) | `5.3×` |
| **`gpt-6-luna-decisions`** (`1.05M` adv.) | 0.28s | 0.51s | **0.80s** | **1.27s** (`1.56s`) | 2.10s (`2.09s`/`2.11s` · **`2.45s`** / `2.45s`) | `4.5×` |
| **`jev-1.14`** (`262K` adv.) | 0.26s | 0.73s | 1.57s | 3.44s (`4.12s`) | *above 262K spec* | `13.1×` |
| **`pplx-decider-v1.2`** (`262K` adv.) | 0.82s | 2.01s | 4.53s | 9.74s (`9.92s`) | *above 262K spec* | `11.9×` (`7.4×` Snap @ `224K`) |
| **`pplx-decider-v1.3:free`** (`262K` adv.) | 0.87s | 2.18s | 7.40s | 12.89s (`17.89s`) | *above 262K spec* | `14.9×` (`9.8×` Snap @ `224K`) |
| **`microsoft-decision-1.1`** (`32K` adv.) | 0.52s | *above 32K spec* | — | — | — | — |

---

## Part 2 — Error Ranking (AUROC), Calibration (ECE / AURC) & 60-Item `noul` Audit

### 1. Pooled AUROC, Within-Family AUROC, Calibration & Reliability Audit (`probabilities[choice]`)

**Metric definitions (`score.py`):** **AUROC** measures error ranking (the probability a randomly drawn correct rotation receives a higher confidence score than an incorrect rotation, with `0.5` tie credit; `0.50` = chance ranking). **Within-family AUROC** pools eligible `(correct, incorrect)` pairs within each family and weights every comparable pair equally (so families with more comparable pairs receive more weight). **ECE** measures calibration (agreement between stated probability and observed accuracy across 10 equal-width bins; flagged miscalibrated bins in `score.py` require **`n >= 20` and `|acc − conf| >= 0.08`**). **AURC** reflects both error ranking and base error rate.

| System / Arm | Own Support (`N` usable / sched) | ECE | Adaptive ECE | Brier | Flagged Bins (`n≥20, gap≥.08`) | **Pooled AUROC `[95% Clust CI]`** | Within-Fam AUROC | LODO Range | **Tie-Avg AURC `[Tie Bounds]`** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`pplx-decider-v1.3:free`** | `≤224K` (`640/640`) | **0.0225** | **0.0196** | **0.0422** | `1` (`[0.5,0.6)` underconf) | **0.9851 `[0.9676, 0.9973]`** | **0.8783** | `[0.977, 0.989]` | **0.00099 `[0.00099, 0.00099]`** |
| **`pplx-decider-v1.2`** | `≤224K` (`640/640`) | 0.0232 | 0.0212 | 0.0431 | **`0`** | 0.9763 `[0.9575, 0.9923]` | 0.8639 | `[0.973, 0.983]` | 0.00118 `[0.00118, 0.00118]` |
| **`jev-1.14`** | `≤224K` (`640/640`) | 0.0462 | 0.0483 | 0.1871 | `3` (overconf `0.4–0.8`) | 0.9436 `[0.9181, 0.9660]` | 0.8101 | `[0.938, 0.954]` | 0.02153 `[0.02128, 0.02179]` |
| **`subq-snap-1.3`** | `≤352K` (`800/800`) | 0.0539 | 0.0390 | 0.2005 | `1` (`[0.5,0.6)` overconf) | 0.9103 `[0.8641, 0.9489]` | 0.7331 | `[0.900, 0.920]` | 0.02479 `[0.02479, 0.02479]` |
| **`microsoft-decision-1.1`** | `16K` (`160/160`) | 0.0967 | 0.0876 | 0.1995 | `0` (`n<20` mid bins) | 0.8689 `[0.7378, 0.9833]` | 0.8759 | — | 0.02333 `[0.02333, 0.02333]` |
| `qwen3.6-35b` (`logprobs`) | D0 `≤224K` (`320/320`) | 0.1736 | 0.1745 | 0.5463 | `5` | 0.8060 `[0.7454, 0.8591]` | 0.6925 | `[0.792, 0.816]` | 0.17091 `[0.17091, 0.17091]` |
| **`gpt-6-luna-decisions`** | `≤352K` (`800/800`) | 0.1358 | 0.1354 | 0.4991 | **`6`** (overconf `0.4–1.0`) | 0.7745 `[0.7230, 0.8232]` | 0.6063 | `[0.760, 0.785]` | 0.17282 `[0.16061, 0.20162]` |
| `qwen3.6-35b-local-strict` | `≤224K` (`640/640`) | 0.2736 | 0.2736 | 0.6493 | `3` | 0.6529 `[0.6087, 0.6969]` | 0.5345 | `[0.645, 0.660]` | 0.26477 `[0.20115, 0.35267]` |
| `qwen3.6-35b-local` (JSON) | `≤224K` (`634/640`) | 0.2804 | 0.2798 | 0.6607 | `3` | 0.6448 `[0.6008, 0.6898]` | 0.5281 | `[0.635, 0.662]` | 0.27084 `[0.20649, 0.35963]` |
| `claude-sonnet-5.5-strict` | D0 `≤352K` (`397/400`) | 0.0153 | 0.0233 | 0.0819 | `0` | 0.6439 `[0.3658, 0.8962]` | 0.6521 | `[0.622, 0.696]` | 0.03532 `[0.02550, 0.05321]` |
| `gpt-6-luna` (Chat JSON) | `≤352K` (`800/800`) | 0.0251\* | 0.0293 | 0.0951 | `0` | 0.5474 `[0.4762, 0.6268]` | 0.5573 | `[0.534, 0.571]` | 0.04196 `[0.02689, 0.06493]` |

*\*Calibration & matched-cohort notes:*
- `gpt-6-luna` Chat's stated confidence ranged `0.70–1.00`, with `473/800` replies in `[0.97, 0.98]`; mean chosen confidence was `97.58%` on correct rotations vs. `97.28%` on wrong rotations — explaining its low pooled ECE (`0.0251`) alongside near-chance AUROC (`0.5474`).
- On the **exact matched `320`-trial Qwen-logprobs cohort** (D0 `16K–224K`), `qwen3.6-35b-local-logprobs` (confidence = first-token probability normalized across `A–D`; raw chosen-token probability gives the same AUROC to 3 decimals) achieved **`AUROC 0.8060`** (`AURC 0.1709`) vs. **`0.7309`** for `gpt-6-luna-decisions` (`Qwen minus Luna Decisions = +0.075`, paired 95% CI `[-0.003, +0.155]`, crossing zero; equivalently `LunaDec − QwenLP = [-0.1551, +0.0027]`), **`0.6326`** for `qwen3.6-35b-local` JSON (`317/320` usable scores, `AURC 0.2794`), and **`0.9416`** for `subq-snap-1.3` (`AURC 0.0276`).
- On `subq-snap-1.3`, filtering to `probabilities[choice] >= 0.90` kept `600/800` (`75.0%` coverage) at `95.33%` selective accuracy; `>= 0.95` kept `580/800` (`72.5%`) at `96.55%`; `>= 0.98` kept `568/800` (`71.0%`) at `97.18%` (`5.1×` lower error rate than `14.5%` overall at `29.0%` abstention cost). Its `[0.8, 0.9)` bin (`n=32`) predicted `83.6%` vs. `87.5%` actual; its single flagged bin (`n >= 20, gap >= 0.08`) was `[0.5, 0.6)` (`n=68`, `53.7%` predicted vs. `41.2%` actual; `[0.3, 0.4)` had `n=8`, `38.1%` vs. `0%`, below the `n >= 20` flag threshold). On 4-choice `subq-snap-1.3` responses (and up to endpoint rounding on `jev-1.14` and `gpt-6-luna-decisions`), the separate API `confidence` field equals `(4 × probabilities[choice] − 1) / 3` (`confidence >= 0.90` keeps `73.5%` at `96.60%` selective accuracy on Snap).

### 2. 60-Item Uniform-Template `noul` Controls (Board-Name-Only Baseline `33.3%`) & Schema-Inversion Audit

All `60` probes (`20` true, `20` false, `20` unanswerable) use one identical sentence template and balanced board names (board-name-only baseline = `20/60 = 33.3%`; see Corpus section for the post-hoc PEP-number note). Single-scalar decision-model `p(true)` scores below `0.5` do not distinguish `false` from `unanswerable` — they evaluate answerable binary accuracy and low-probability abstention separately from explicit three-way abstention.

- **Decision endpoints (`returns_separate_verdict_field = False`):**
  - `pplx-decider-v1.2` (`n=48`): **`32/32` (`100.0%`)** answerable acc, `ECE 0.0030`, `mean_p_true=0.999`, `mean_p_false=0.005`, `mean_p_unans=0.009` (`100%` `< 0.5`).
  - `pplx-decider-v1.3:free` (`n=48`): **`32/32` (`100.0%`)**, `ECE 0.0021`, `mean_p_true=0.997`, `mean_p_false=0.001`, `mean_p_unans=0.002`.
  - `subq-snap-1.3` (`n=60`): **`38/40` (`95.0%`)**, `ECE 0.0353`, `mean_p_true=0.962`, `mean_p_false=0.032`, `mean_p_unans=0.013` (`100%` `< 0.5`).
  - `jev-1.14` (`n=48`): `30/32` (`93.8%`), `ECE 0.0903`, `mean_p_true=0.921`, `mean_p_false=0.145`, `mean_p_unans=0.041`.
  - `gpt-6-luna-decisions` (`n=60`): `36/40` (`90.0%`), `ECE 0.0955`, `mean_p_true=0.816`, `mean_p_false=0.025`, `mean_p_unans=0.029`.
  - `microsoft-decision-1.1` (`n=12`): `7/8` (`87.5%`), `ECE 0.1061`, `mean_p_true=0.979`, `mean_p_false=0.260`, `mean_p_unans=0.022`.
- **Two-field generative JSON (`verdict` + `prob_true`):**
  - `claude-sonnet-5.5` (`n=30`): **`20/20` (`100.0%`)** answerable verdict & `prob_true` accuracy and **`0/30` (`0.0%`)** contradictions between `verdict` and `prob_true` (`mean_p_true=0.970`, `mean_p_false=0.020`, `mean_p_unans=0.026`; selected `"unanswerable"` on `0/10` pending items, answering `verdict="false"` paired with low probability).
  - `gpt-6-luna` Chat (`n=60`): **`40/40` (`100.0%`)** answerable verdict accuracy, but **`38/60` (`63.3%`)** schema inversions (`verdict: "false"` paired with `prob_true > 0.5`; `mean_p_false=0.894`, `mean_p_unans=0.9905`), dropping `prob_true`-threshold accuracy to `22/40` (`55.0%`).
  - `qwen3.6-35b-local` (`n=48`): `24/32` (`75.0%`) answerable verdict accuracy, **`30/48` (`62.5%`)** schema inversions (`mean_p_false=0.963`, `mean_p_unans=0.894`).

---

## Part 3 — LIVE End-to-End Timed Held-Out Cascade Routers & Retrospective Sweep

### 1. LIVE End-to-End Timed Held-Out Validation (`N = 20` Reused ~30K Packets, Frozen `τ = 0.90`)

**Snap → prompted Sonnet scored `20/20`. Five routers using strict Sonnet scored `16–19/20`.** Every row below reflects a **genuinely live, end-to-end wall-clock-timed execution** on the exact same `20` newly assembled ~30K packets (`29,308–30,798` corpus-estimated tokens; same `20` packet hashes reused across policies; frozen `τ = 0.90` on `probabilities[choice]`; both triage and escalation billed on every escalation `p < 0.90`, whether the triage answer was right or wrong; held-out Sonnet used **`max_tokens = 1,024`** in both regimes vs. `2,048` in main choice trials). Only one prompted-Sonnet router (`subq-snap-1.3 → prompted Sonnet`) was run; all five long-context decision endpoints ran live into strict-schema Sonnet. Standalone decision baselines reuse the measured first hops from the live policies, and in the prompted run the `3` escalations also supply those `3` standalone prompted-Sonnet reference rows. Standalone Sonnet baselines and savings denominators are kept separate by regime (`$98.66/1K` prompted vs. `$97.53/1K` strict):

| Live Timed Held-Out Policy (`N = 20` Reused Packets, Frozen `τ = 0.90`) | Escalation Judge Protocol | Escalated | Correct | Whole-JSON / Native | Med / Mean Wall Time | Measured Cost / 1K | Savings vs. Regime Sonnet Base |
|---|---|---:|---:|---:|---:|---:|---:|
| **`sonnet_fresh_alone` (prompted + extract)** | Prompted (`0` rd / `0` wr) | — | **`20 / 20`** | `3/20` JSON | 2.28s / 2.22s | $98.66 | prompted baseline |
| **`subq-snap-1.3 → Sonnet (prompted, live)`** | Prompted (`0` rd / `0` wr) | `3/20` (15%) | **`20 / 20`** | — | **1.07s** / 2.78s\* | **$16.29** | **`-83.49%` vs. prompted** |
| `sonnet_fresh_strict` (`json_schema` alone) | Strict `json_schema` (`0` rd/wr) | — | `17 / 20` | `20/20` JSON | 1.88s / 1.98s | $97.53 | strict baseline |
| **`pplx-v1.3:free → Sonnet strict (live)`** | Strict `json_schema` (live) | `1/20` (5%) | `19 / 20` | `20/20` | 1.08s / 1.30s | **$4.80** | **`-95.08%` vs. strict** |
| **`pplx-v1.2 → Sonnet strict (live)`** | Strict `json_schema` (live) | `3/20` (15%) | `19 / 20` | `20/20` | 1.08s / 1.47s | **$15.32** | **`-84.29%` vs. strict** |
| **`subq-snap-1.3 → Sonnet strict (live)`** | Strict `json_schema` (live) | `3/20` (15%) | `18 / 20` | `20/20` | 0.55s / 0.81s | **$15.85** | **`-83.75%` vs. strict** |
| **`jev-1.14 → Sonnet strict (live)`** | Strict `json_schema` (live) | `5/20` (25%) | `18 / 20` | `20/20` | **0.44s** / 0.99s | **$26.23** | **`-73.11%` vs. strict** |
| `gpt-6-luna-decisions → Sonnet strict (live)` | Strict `json_schema` (live) | `8/20` (40%) | `16 / 20` | `20/20` | **0.43s** / 1.07s | $42.08 | `-56.85%` vs. strict |
| *Standalone (no esc):* `pplx-decider-v1.3:free` | None | `0/20` | **`20 / 20`** | `20/20` native | 1.08s / 1.19s | **$0.00** | — |
| *Standalone (no esc):* `pplx-decider-v1.2` | None | `0/20` | **`20 / 20`** | `20/20` native | 1.05s / 1.11s | **$0.68** | — |
| *Standalone (no esc):* `gpt-6-luna` (fresh Chat)† | None (`0` rd, wrote cache) | `0/20` | **`20 / 20`** | `20/20` JSON | 1.58s / 2.67s | $3.98 | — |
| *Standalone (no esc):* `jev-1.14` | None | `0/20` | `19 / 20` | `20/20` native | 0.40s / 0.41s | $1.47 | — |
| *Standalone (no esc):* `subq-snap-1.3` | None | `0/20` | `18 / 20` | `20/20` native | 0.52s / 0.53s | $1.36 | — |
| *Standalone (no esc):* `gpt-6-luna-decisions` | None | `0/20` | `16 / 20` | `20/20` native | 0.38s / 0.38s | $3.14 | — |

*\*Note on median vs. mean latency: `subq-snap-1.3 → prompted Sonnet` was `2.1×` faster at the median (`1.07s` vs. `2.28s`), but slower at the mean (`2.78s` vs. `2.22s`) primarily because **one non-escalated Snap call (`fresh_03`) took `27.82s` — almost half of the `55.69s` total across all 20 packets** (alongside the `3` escalated counting calls `fresh_05`, `fresh_15`, `fresh_17`, which paid both Snap + Sonnet hops and caught both of Snap's standalone misses).*
*†Cache telemetry on held-out calls: all `20` prompted Sonnet calls and all `20` strict Sonnet calls reported explicit `0` cache reads and `0` cache writes; all `20` fresh `gpt-6-luna` Chat calls reported `0` cache reads while creating cache entries; the 5 decision endpoints omit cache-token counters.*
*Strict-router behavior:* Standalone strict-schema Sonnet scored `17/20` (missing `fresh_01`, `fresh_05`, `fresh_15`). Four of the five live strict routers exceeded standalone strict Sonnet (`18/20`–`19/20`) because each answered directly when `p >= 0.90`; however, on escalated counting packets (`fresh_05`, `fresh_15`), live strict-Sonnet escalations missed, reducing `pplx-v1.3:free` (`20/20 → 19/20`), `pplx-v1.2` (`20/20 → 19/20`), and `jev-1.14` (`19/20 → 18/20`) relative to their standalone runs, while leaving `subq-snap-1.3` at `18/20` and `gpt-6-luna-decisions` at `16/20` (which also missed un-escalated `fresh_06` at `p = 0.98`). Notice that within this 20-packet sample, `pplx-decider-v1.3:free` alone achieved `20/20` at `$0.00/1K` vs. `19/20` at `$4.80/1K` in strict cascade.

### 2. Retrospective Paired Cascade Sweep (Prompted Sonnet & Luna Chat, Triage + Escalation Billed)

We separate matched `16K–224K` (`320` paired D0 rotations) from full `16K–352K` (`400` paired D0 rotations) and report three cost views: observed cached, estimated fresh-write (using each tier's mean zero-cache-read reference charge — for prompted Sonnet, `1` such reference call per tier), and **no-write repriced** (using each observation's token counts at uncached base rates without cache-write premiums: **`$2.00/M` input / `$10.00/M` output for `claude-sonnet-5.5`**, and **`$0.10/M` input / `$0.50/M` output for `gpt-6-luna` Chat** in the final row). Where a row notes a second `τ = 0.95` threshold, latency and cost columns are reported explicitly for **`τ = 0.90`** (with `τ = 0.95` no-write costs given in the footnote).

| Retrospective Paired Policy (`τ = 0.90` unless noted) | Span (`N`) | DM Coverage | Accuracy | Flips | Med / Mean Lat (`τ=0.90`) | Cached $/1K (`τ=0.90`) | Fresh-Write $/1K (`τ=0.90`) | No-Write Repriced $/1K (`τ=0.90`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `claude-sonnet-5.5` alone (`16K–352K`) | `≤352K` (`400`) | 0.0% | 100.0% | 0.0% | 2.14s / 2.68s | $31.26 (base) | $547.68 (base) | $439.11 (base) |
| **`subq-snap-1.3 → Sonnet` (`τ = 0.90` / `0.95`‡)** | `≤352K` (`400`) | 75.0% / 73.0% | 96.0% / 97.0% | **0.0%** | **1.08s** / 2.32s | $13.29 (`-57.5%`) | $156.08 (`-71.5%`) | $126.83 (`-71.1%`) |
| `gpt-6-luna-decisions → Sonnet` (`τ = 0.90`) | `≤352K` (`400`) | 46.5% | 92.8% | 13.0% | 2.12s / 2.47s | $29.06 (`-7.0%`) | $330.85 (`-39.6%`) | $268.46 (`-38.9%`) |
| `claude-sonnet-5.5` alone (`16K–224K`) | `≤224K` (`320`) | 0.0% | 100.0% | 0.0% | 2.09s / 2.39s | $22.69 (base) | $385.07 (base) | $308.93 (base) |
| **`subq-snap-1.3 → Sonnet` (matched `≤224K`)** | `≤224K` (`320`) | 76.2% | 96.2% | **0.0%** | **0.84s** / 1.51s | $9.23 (`-59.3%`) | $101.91 (`-73.5%`) | $83.02 (`-73.1%`) |
| **`pplx-decider-v1.2 → Sonnet` (`≤224K`)** | `≤224K` (`320`) | **88.4%** | **100.0%** | **0.0%**\* | 4.57s / 4.75s | $4.89 (`-78.4%`) | $53.29 (`-86.2%`) | $43.56 (`-85.9%`) |
| **`pplx-decider-v1.3:free → Sonnet` (`≤224K`)** | `≤224K` (`320`) | **88.4%** | **100.0%** | **0.0%**\* | 5.16s / 6.34s | **$2.82 (`-87.6%`)** | **$52.84 (`-86.3%`)** | **$42.77 (`-86.2%`)** |
| `jev-1.14 → Sonnet` (`τ = 0.90` / `0.95`‡) | `≤224K` (`320`) | 69.7% / 61.6% | 99.7% / 100% | 1.2% / 0.0% | 1.72s / 2.45s | $11.31 (`-50.1%`) | $141.36 (`-63.3%`) | $114.72 (`-62.9%`) |
| `subq-snap-1.3 → gpt-6-luna` (`≤352K`) | `≤352K` (`800`) | 75.0% | 93.2% | 7.0% | 1.11s / 2.02s | $6.65 (`+175%`)† | $13.30 (`-48.3%`) | $9.98 (`-30.3%`) |

*\*On the `80` shared D0 items (`320` paired rotations across `16K–224K`), retrospective `τ = 0.90` routing reduced paid Perplexity from `4/80` to `0/80` flips and free Perplexity from `5/80` to `0/80` flips (the D1 sibling dossiers had no prompted Sonnet outcomes; across all `160` items, both endpoints flipped `7/160 = 4.4%`). On this matched `≤224K` cohort, `pplx-v1.2 → Sonnet` took `5.5×` as long at the median (`4.57s` vs. `0.84s` for `subq-snap-1.3 → Sonnet`).*
*‡At `τ = 0.95`: `subq-snap-1.3 → Sonnet` (`≤352K`) rises from `$126.83` to `$134.25/1K` no-write repriced (`1.12s` med); `jev-1.14 → Sonnet` (`≤224K`) rises from `$114.72` to `$145.01/1K` no-write repriced (`1.87s` med).*
*†Matched-input cost caveat (repeated access to the same dossier): on the `632` exact cache-hit task+rotation IDs through `224K`, `gpt-6-luna` Chat cost `$1.053/1K` vs. `$2.116/1K` for `pplx-decider-v1.2` (`$1.196/1K` for Luna Chat across all `640` `≤224K` trials including the `8` cold writes). Across all `800` trials through `352K`, `gpt-6-luna` Chat averaged `$2.42/1K` (`$2.12/1K` warm-only) vs. `$6.04/1K` for flat `subq-snap-1.3` triage.*

---

## Part 4 — Status-Balanced 50-Question Batching Economics (`~240K` Shared State)

We evaluated **50 mixed rules** (`20` `choice`, `20` binary `noul` balanced by queried PEP `Status:` string, `10` `score`) over a single shared packet (`batch_240k.txt`, `50` unique CC0/PD PEPs, `229,663` corpus-estimated tokens; `223K–242K` DM/Luna/Qwen tokens, `338K` Claude tokens). Each eligible arm ran **one salted fresh `B=50` request** plus `3`-rep repeated-batch sweeps (`B = 1, 5, 20, 50`). Note two protocol details: (1) on the repeated-batch sweep (`96` records across `8` endpoints), **the one-question batch contained a single choice question; at `5`, `20`, and `50` questions, every batch contained `40%` choice, `40%` binary, and `20%` scoring questions** (`B=5`: `2/2/1`; `B=20`: `8/8/4`; `B=50`: `20/20/10`), and the first `B=1` request had `0` cache reads for each of the three chat backends before subsequent repeats hit cache; and (2) the compact batching protocol asks generative comparators for answers only (without confidence scores).

| System / Arm (`~240K` State, `B = 50`) | Fresh `B=50` Acc | Fresh `B=50` Cache Telemetry | Fresh Wall Time (`ms/dec`) | **Fresh `B=50` Cost / 1K** | Warm `B=50` Acc (`3` reps) | Warm `B=50` Wall (`ms/dec`) | **Warm `B=50` Cost / 1K** |
|---|---:|---|---:|---:|---:|---:|---:|
| **`pplx-decider-v1.3:free`** (`236K` tok) | **`50/50` (100%)** | omitted by API | 12.96s (`259.2 ms`) | **$0.0000** (free tier) | `100.0%` | 18.73s (`374.6 ms`) | **$0.0000** |
| **`pplx-decider-v1.2`** (`237K` tok) | **`50/50` (100%)** | omitted by API | 11.19s (`223.7 ms`) | **$0.0947** (Sonnet `144×`) | `100.0%` | 11.28s (`225.7 ms`) | **$0.0947** |
| **`subq-snap-1.3`** (`237K` tok) | `47/50` (94%)\* | omitted by API | 2.08s (`41.6 ms`) | **$0.1894** (Sonnet `71.8×`) | `92.0%` | **1.07s (`21.5 ms`)** | **$0.1894** |
| **`jev-1.14`** (`242K` tok) | **`50/50` (100%)** | omitted by API | 4.66s (`93.2 ms`) | **$0.2035** (Sonnet `66.9×`) | `100.0%` | 4.10s (`82.0 ms`) | **$0.2035** |
| **`gpt-6-luna-decisions`** (`228K` tok) | `48/50` (96%)\* | omitted by API | **1.56s (`31.1 ms`)** | **$0.4552** (Sonnet `29.9×`) | `96.0%` | 1.77s (`35.4 ms`) | **$0.4551** |
| `gpt-6-luna` Chat (`223K` tok) | `49/50` (98%) | `0` rd / wrote `222,583` tok | 3.97s (`79.3 ms`) | $0.5622 (Sonnet `24.2×`) | `100.0%` | 4.11s (`82.2 ms`) | **$0.0519**† |
| `claude-sonnet-5.5` (`338K` Claude tok) | `49/50` (98%) | **`0` rd / `0` wr (verified)** | 7.59s (`151.7 ms`) | $13.6062 (baseline) | `100.0%` | 3.93s (`78.5 ms`) | $0.9449 |
| `qwen3.6-35b-local` (`236K` local tok) | `49/50` (98%) | `0` rd / created `236,096` | 24.61s (`492.2 ms`) | $0.0000‡ | `97.3%` | 5.06s (`101.1 ms`) | $0.0000‡ |

*\*On this status-balanced batch: `pplx-v1.3:free`, `pplx-v1.2`, and `jev-1.14` scored `50/50`; Sonnet, Luna Chat, and Qwen each missed `1` choice item (`49/50`); `gpt-6-luna-decisions` missed `1` choice + `1` noul (`48/50`); `subq-snap-1.3` missed `3` binary `noul` items on the fresh call (`47/50`) and `4` per warm replicate (`46/50 = 92.0%` across all `3` warm reps). Note that the 20 binary questions ask for public PEP header Status values (balanced across true and false items), and `ms/dec` is amortized throughput; callers wait for the entire batch wall time (`1.07s–18.73s` across warm arm medians; `1.56s–12.96s` on hosted fresh calls; `24.61s` on fresh local Qwen).*
*†On repeated warm `B=50` batches over the exact same cached packet, `gpt-6-luna` Chat (`$0.0519/1K`, `4.11s`) cost less than all four paid decision endpoints (`$0.095–$0.455/1K`).*
*‡Local GPU `$0` excludes hardware/electricity compute.*

---

## Practical Selection Guide (Scoped to These Tasks & Observed Metrics)

On these templated long-context compliance, routing, abstention, and aggregation benchmarks:

- **When `0/200` observed cyclic flips, fast `128K–352K` latency, or dedicated decision-model coverage beyond `262K` matter most:** `subq-snap-1.3` was the only tested decision endpoint with `0/200` cyclic flips (`1.32s` median at `224K`, `1.47s` pooled median at `352K` — `2.73s` on `d352k_0`, `1.29s` on `d352k_1` — and `2.08s` fresh `B=50`), beat `gpt-6-luna-decisions` on accuracy (`87.5%` vs. `60.0%`), flips (`0/40` vs. `15/40`), pooled AUROC (`0.869` vs. `0.771`, CI `[-0.064, +0.263]`), and cost (`$13.29` vs. `$31.48/1K`) at `352K`, and scored `20/20` in live held-out cascade into prompted Sonnet (`-83.5%` fresh cost). Trade-offs: at `352K`, within-family error ranking reversed (`0.381` Snap vs. `0.633` Luna Decisions, or `0.381` vs. `0.524` when restricted to the same two aggregation families) — on the `6` distinct `352K` counting questions (`24` rotations across `2` dossiers), Snap answered more rotations correctly (`12/24` vs. `6/24`), while Luna Decisions' confidence better separated its correct answers from its errors (`0.519` vs. `0.222` AUROC); on matched `≤224K`, Snap trailed Perplexity on overall accuracy (`85.0%` vs. `97.0%`) and shared counting+extremum (`144/224 = 64.3%` vs. `205/224 = 91.5%`); on the separate fresh status-balanced `B=50` batch it scored `47/50` (`46/50` warm) vs. `50/50`; and it had higher `352K` tail latency (`7.47s` p95 / `13.08s` retry-inclusive). Across all model types at `352K`, `gpt-6-luna` Chat scored `154/160` (`96.2%`, `2/40` flips, `$7.32/1K` observed average across `2` cold writes and `158` cache hits; `$6.41/1K` for the `158` cache hits alone) without reliable error ranking (`0.543` pooled AUROC).
- **When peak standalone accuracy, strongest error ranking, and lowest paid cost within `≤224K` matter more than `9.7s–12.9s` latency:** `perplexity/pplx-decider-v1.2` (`$0.02/M`) and `pplx-decider-v1.3:free` (`$0/M`, rate-limited) led the five-way `640`-rotation main cohort (`16K–224K`) on standalone accuracy (`97.0%`/`96.9%` overall, `91.5%`/`91.1%` shared count+extremum), pooled AUROC (`0.976`/`0.985`), within-family AUROC (`0.864`/`0.878`), and lowest price; on the separate fresh `50`-question batch, both tied `jev-1.14` at `50/50` (`$0.095/1K` paid, `$0` free). On the `80` shared D0 items, retrospective `τ = 0.90` routing into prompted Sonnet reduced flips from `4/80` to `0/80` (`v1.2`) and `5/80` to `0/80` (`v1.3:free`).
- **When sub-half-second short-context (`16K–32K`) routing matters:** `typesafe/jev-1.14` ran `0.26s` at `16K` and `0.44s` median on live `~30K` strict cascades (`50/50` fresh `B=50` in `4.66s`), at the cost of `13.1%` standalone cyclic flips and a vendor-advertised `262K` cap. `microsoft/microsoft-decision-1.1` (`32K` advertised cap) was tested at `16K` only (`142/160 = 88.8%`, `1/40` flip, `0/20` on `d16k_0`, `0.52s`, `$0.76/1K`).
- **When considering `openai/gpt-6-luna-decisions`:** Its vendor-advertised `1.05M` window and fast throughput (`1.27s` at `224K`, `2.45s` p95 at `352K`, `1.56s` fresh `B=50` at `48/50`) were paired on these tasks with `64.6%` overall choice accuracy (`67.9%` on two-clause routing), `33.0%` cyclic flips, and `6` overconfident calibration bins — trailing OpenAI's own `gpt-6-luna` Chat endpoint by `30.5` accuracy points on the same `800` trials.
- **When using `claude-sonnet-5.5` under structured output:** Prompted `claude-sonnet-5.5` (with JSON extraction) hit `400/400` main and `20/20` held-out (`9.5%` / `15%` whole-reply JSON), whereas enforcing the bare `{"choice","probabilities"}` `json_schema` hit `99.3%` / `100%` whole-reply JSON while scoring `381/400` main and `17/20` held-out (`16–19/20` across the five live strict routers). Evaluate your own structured-output schema empirically on aggregation tasks before assuming strict JSON preserves prompted accuracy.

---

## Charts & Offline Reproducibility

![6-Way Decision-Model Trade-Off Frontier](charts/drop1_05_decision_model_shootout.png)

![Cyclic Option-Order Flip Rate & Repeat Controls](charts/drop1_01_flip_rate.png)

![Calibration & Error-Ranking AUROC](charts/drop1_02_calibration_auroc.png)

![Cascade Routers: Retrospective Sweep & Live Held-Out Validation](charts/drop1_03_cascade_router.png)

![Status-Balanced 50-Question Batching Economics](charts/drop1_04_batching_economics.png)

### What Is Included in This Bundle
- **`runs/*.jsonl` (`14` files, `8,540` sanitized result rows):** All `6,880` choice-rotation records across 12 arms plus repeat controls, routing evidence swaps, bidirectional counterfactual abstention swaps, `60`-item `noul` probes, status-balanced `batch_240k` sweeps, and both prompted (`live-fresh-cascade.jsonl`) and 5-endpoint strict-schema (`live-fresh-cascade-dm.jsonl`) live timed held-out cascades, preserving raw `top_logprobs`, usage/cache telemetry, `returned_model`, UTC timestamps, and attempt-level retry history.
- **`representative_examples/*.json` (`12` sanitized summaries, one per evaluated arm):** Representative request parameters and parsed responses for each arm (omitting full dossier body text, which `build_tasks.py` reconstructs deterministically from the pinned `python/peps` commit).
- **`build_tasks.py`, `corpus_manifest.json`, `tasks.jsonl`, `score.py`, `scored.json`, `render_social_charts.py`, `run_study1.py`, `subq_bench/*.py`, `replay.py`:** Zero-dependency Python 3.11+ offline corpus reconstruction, scoring (`score.py` reproduces `scored.json` and `charts/01..08.svg` byte-for-byte), and publication chart rendering (`render_social_charts.py`, requires local headless Chromium/Chrome to rasterize PNGs).

```bash
# 1. Re-score all 8,540 archived rows offline (runs scorer failing controls, regenerates scored.json & 8 SVGs)
python3 score.py --runs-dir runs --out-json scored.json --charts-dir charts

# 2. Regenerate the 5 publication 16:9 PNGs from scored.json (requires Chrome/Chromium)
python3 render_social_charts.py --study 1 --s1-json scored.json --out-dir charts

# 3. Replay live against Subquadratic's API (builds exact pure CC0/PD PEP dossiers automatically)
export SUBQ_API_KEY="your-key"
python3 replay.py --mode choice --tier 64K --limit 4
python3 replay.py --mode batching --batch-sizes 5 20 50
```
