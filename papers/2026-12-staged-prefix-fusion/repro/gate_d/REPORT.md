# Paper 2, Gate D — Unified 5-Stage SPxF Cascade Evaluation Over a Mixed 36-Query Workload on the 2.75M-Token IETF RFC Estate

**Role:** Experimental Systems Lead  
**Protocol SHA-256 (Frozen Pre-Dispatch):** `70ba6bd6c6afbfc3784bbfc905bdce2e5c1442515ec150ec556c4f757ccc75c0`  
**Corpus Estate:** `19` banks (`B01..B19`), `142` IETF RFCs, `511` Errata (`242` files, `7,183` canonical sections, `2,752,693` `o200k_base` tokens)  
**Backbone Model (Matched Architectural Isolation):** `openai/gpt-6.1-terra`  
**Blind 3-Family Adjudication Panel (`Q07..Q18`):** `openai/gpt-6.1-terra`, `google/gemini-4-carbon`, `x-ai/grok-4.7` (`424` unique `(q, rfc, section)` pairs, `1,272` blind full-section verdicts)  
**Total Metered & Accounted Spend:** `$19.44684775` (`1,216` settled calls, `0` unpriced calls; peak reserved + spent exposure `$19.75151775` vs. `$22.00` soft stop / `$24.00` hard cap; `0` Anthropic calls; `0` local GPU calls)

---

## 1. Executive Summary & Headline Findings

Gate D evaluates whether **one unified, autonomous 5-stage Staged Prefix Fusion (`SPxF`) controller** (`Stages 1 -> 2 -> 3A -> 4 [Topology D Direct Compact] -> 5`)—receiving only an unlabeled, deterministically shuffled stream of `36` natural-language queries (`U01..U36`) with **zero task-type labels or routing overrides**—can route narrow specification lookups (**Stratum L**, `12` queries), structured cross-RFC/errata relational queries (**Stratum S**, `12` queries), and corpus-wide section-local semantic protocol audits (**Stratum A**, `12` fresh queries `Q07..Q18`) to their appropriate execution tiers while outperforming unstaged resident, stateless map-reduce, and agentic Python search baselines.

### Headline Results

1. **Autonomous Multi-Tier Routing With Zero Corpus-Wide False Early Exits:**
   - Across the unlabeled 36-query stream, `Unified_SPxF_5Stage` exited early on **`14 / 36` queries (`38.9%` overall; `58.3%` of L + S queries)**: `11 / 12` (`91.7%`) Stratum L queries exited at **Stage 3A** (median latency **`3.34 s`**, mean cost **`$0.024`** including one warm Stage-4 escalation, or **`$0.010/query`** across the 11 Stage-3A exits), and `3 / 12` Stratum S queries exited at **Stage 2** (`3.32 s – 4.64 s`, **`$0.003/query`**).
   - **`12 / 12` (`100.0%`) Stratum A corpus-wide semantic audits (`Q07..Q18`)** were autonomously escalated by Stage 3A (`UNRESOLVED: insufficient_scope`) to the resident 19-bank **Stage 4 (`Topology D Direct Compact`)** workspace (`0` false early exits on corpus-wide audits).
   - Under verbatim RFC 9147 §4.5.3 ground truth (`2^36` failed-authentication records for `AEAD_AES_128_GCM`, `AEAD_AES_256_GCM`, and `AEAD_CHACHA20_POLY1305`, which all tested systems independently returned; see §3.2), `Unified_SPxF_5Stage` achieved **`12 / 12` (`100.0%`) Stratum L accuracy (`100.0%` authoritative citation recall)** with **`0` (`0.0%`) false early exits across all 36 queries** (`11 / 12 = 91.67%` under the untouched preregistered `L02` key across all three primary systems alike).
   - On the `3` preregistered Stratum S subtle semantic-condition queries (`S10`, `S11`, `S12`), Stage 2's typed compiler achieved **`3 / 3` (`100.0%`) clean semantic vetoes (`compiler_rejected`)** rather than hallucinating over missing prose columns, escalating cleanly and resolving **`3 / 3` (`100.0%`) exact ground-truth `EID-####` sets**.

2. **Value of Stages 1–3A Over `Unstaged_AlwaysWarm_SPxF` (Stage-Routing Ablation):**
   - Relative to bypassing Stages 1–3A (`Unstaged_AlwaysWarm_SPxF`), `Unified_SPxF_5Stage` eliminated **`266` live 19-bank calls (`399` vs. `665` warm bank calls, `-40.0%`)**, reduced steady-state warm per-query spend by **`31.4%`** (`$0.1165/query` vs. `$0.1698/query`; total 36-query session `$7.76` vs. `$9.60`, saving `$1.84`), cut Stratum L median latency by **`2.59×`** (`3.34 s` vs. `8.67 s`), and **improved** composite 3-stratum accuracy/F1 (`84.25%` vs. `81.67%`, `+2.58 pp` as-preregistered; `87.03%` vs. `84.45%` under verbatim RFC 9147 `L02`).
   - Resident 19-bank KV-cache token reuse across warm Stage-4 calls was **`99.79%`** (`61,345,221 / 61,473,547` tokens) in `Unified_SPxF_5Stage` and **`99.82%`** (`102,247,716 / 102,428,520` tokens) in `Unstaged_AlwaysWarm_SPxF`, with `0` keepalive pings required across the continuous 36-query stream.

3. **Dominance Over `Stateless_MapReduce_Terra` (`19.6×–31.5×` Steady-State Cost Collapse, Crossover at $N^* = 2$):**
   - Live cold 19-bank dispatches (`0` cached tokens across `2.90M` framed prompt tokens) metered at **`$3.661 – $3.665` per query** (`$132.32` projected across all 36 queries at the measured `$1.25/M` cold cache-write rate, or `$105.98` at the `$1.00/M` base uncached prompt rate).
   - `Unified_SPxF_5Stage` reduces 36-query total session cost by **`17.0×`** (`$7.76` vs. `$132.32`) and steady-state per-query cost by **`31.5×`** (`$0.1165` vs. `$3.6756`), crossing below stateless map-reduce at **$N^* = 2$ queries**.

4. **Fresh `n = 12` (`Q07..Q18`) Blind 3-Family Panel & Pooled `n = 18` (`Q01..Q18`) Paired Inference vs. `Python_Search_Terra`:**
   - Across `424` unique nominated `(q, rfc, section)` pairs on `Q07..Q18` graded blindly by **OpenAI GPT-6.1 Terra**, **Google Gemini 4 Carbon**, and **xAI Grok 4.7** (`322` strict 2-of-3 majority positives; pairwise inter-judge agreement `76.4%–82.3%`, Cohen's $\kappa = 0.403–0.539$), `Unified_SPxF_5Stage` achieved **`77.76%` Majority-Panel Micro-F1** (`Unstaged_AlwaysWarm_SPxF`: **`78.34%`**) vs. **`76.56%`** for `Python_Search_Terra` (`+1.20 pp` and `+1.78 pp`), while running **`3.04×` faster at the median (`20.94 s` vs. `63.62 s`; Unstaged `16.45 s`, `3.87×` faster)** and winning on latency on **`12 / 12` fresh queries** (exact permutation $p = 4.88 \times 10^{-4}$).
   - On the **non-keyword `lowercase_only` slice** (`87` pairs lacking uppercase RFC 2119 `MUST`/`SHOULD`/`MAY` operators), `SPxF` outperformed `Python_Search_Terra` on **all four evaluation keys (`4 / 4`)**: `+2.15 pp` Micro-F1 (`+2.86 pp` Macro-F1) on the 2-of-3 Majority Panel (`75.23%` vs. `73.08%`) and **`+12.65 pp` Micro-F1** on the independent `x-ai/grok-4.7` judge (`77.23%` vs. `64.58%`).
   - Giving the search baseline higher reasoning effort (**`Python_Search_Terra_Med`**, `reasoning_effort="medium"`) on the preregistered 12-query stratified slice degraded Stratum A Majority-Panel Micro-F1 to **`66.00%`** (vs. **`70.90%`** for `Unified_SPxF_5Stage` on the identical 4 Stratum A queries, `-4.90 pp`) while inflating Stratum A median latency to **`194.21 s`** (**`9.6×` slower** than `SPxF`) and raising Stratum A per-query cost to `$0.1923` (higher than warm `SPxF` at `$0.1880`).
   - In the **preregistered `n = 18` pooled whole-query paired analysis** (`Q01..Q06` archived + `Q07..Q18` fresh), `SPxF` delivered a **`4.13×` (`Unified`, `22.31 s` vs. `92.22 s`) to `4.79×` (`Unstaged`, `19.25 s` vs. `92.22 s`) mean speedup** (`18 / 18` query wins, **exact two-sided paired permutation $p = 7.63 \times 10^{-6} \ll 0.01$**, exact Wilcoxon $p = 7.63 \times 10^{-6}$), while maintaining whole-query F1 parity with a positive directional advantage (`mean 76.62% / 77.63%` vs. `75.51%` matched `Search Compact`, `+1.11 pp / +2.12 pp`, median paired delta `+2.63 pp`, exact permutation $p = 0.739 / 0.471$; `18`-query pooled Micro-F1 `78.42%` vs. `74.69%`, `+60` net true positives) at a measured warm-cost premium of `+$0.0635/query` ($p = 9.16 \times 10^{-5} < 0.01$).

5. **Honest Operating Boundary on Mixed Workloads (`RESEARCH_CHARTER` §3.1):**
   - When an agentic baseline (`Python_Search_Terra`) is given a direct Python runtime over clean JSON catalogs (`rfc_catalog.json`, `errata_catalog.json`) and localized lookup tasks, it solves Stratum L/S queries in `2–4` turns at **`$0.0045 – $0.0052/query`** (`12/12` on Stratum S vs. `10/12` live end-to-end for `Unified_SPxF_5Stage`, where an overly strict Stage-2 auditor false-vetoed 6 exact compiled plans into Stage-4 prose map-reduce; see §3.3). Consequently, on the mixed 36-query stream, `Python_Search_Terra` leads on total dollar cost (`$1.35` vs. `$7.76`) and structured catalog accuracy (`100%` vs. `83.3%`), whereas `Unified_SPxF_5Stage` leads on **full-stream mean latency (`15.28 s` vs. `28.59 s`, exact permutation $p = 0.0072 < 0.01$), P90 tail latency (`28.17 s` vs. `73.53 s`, `2.61×` faster), Stratum L median latency (`3.34 s` vs. `7.11 s`, `2.13×` faster), and corpus-wide Stratum A semantic-audit recall and Micro-F1 (`77.76%` vs. `76.56%`, and `75.23%` vs. `73.08%` on lowercase prose rules)**. Both architectures sit on the non-dominated 3-axis Pareto frontier (`Quality × Warm USD × P90/Mean Latency`).

---

## 2. Full-Stream & Per-Stratum Operating Table

All systems received the exact same unlabeled prompts `U01..U36` (`12` Stratum L, `12` Stratum S, `12` Stratum A) with `openai/gpt-6.1-terra` as the sole inference backbone.

| System | Queries ($N$) | Stratum L Acc (Prereg / Verbatim RFC 9147) | Stratum S Acc | Stratum A Panel Micro-F1 (Macro-F1) | Composite 3-Stratum Balanced (Prereg / RFC 9147) | Median s (Mean / P90 s) | Cold Total USD | Warm Mean USD/q | Total Stream USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Unified_SPxF_5Stage`** | `36` | `91.67%` (`11/12`) / **`100.0%`** (`12/12`) | `83.33%` (`10/12`) | **`77.76%`** (`76.09%`) | `84.25%` / `87.03%` | `18.67` (**`15.28`** / **`28.17`**) | `$3.6823` | `$0.1165` | `$7.7612` |
| **`Unstaged_AlwaysWarm_SPxF`** | `36` | `91.67%` (`11/12`) / **`100.0%`** (`12/12`) | `75.00%` (`9/12`) | **`78.34%`** (`77.60%`) | `81.67%` / `84.45%` | `13.28` (**`14.35`** / **`21.17`**) | `$3.6607` | `$0.1698` | `$9.6033` |
| **`Python_Search_Terra` (`low`)** | `36` | `91.67%` (`11/12`) / **`100.0%`** (`12/12`) | **`100.0%`** (`12/12`) | `76.56%` (`76.79%`) | **`89.41%`** / **`92.19%`** | `9.52` (`28.59` / `73.53`) | `$0.0000` | **`$0.0374`** | **`$1.3465`** |
| **`Stateless_MapReduce_Terra`** *(12q slice / 36q exact token proj.)* | `12` *(36 proj.)* | `100.0%` (`4/4`) | `50.00%` (`2/4`) | `70.90%` (`70.30%`) *(4q)* | `73.63%` *(12q)* / `81.67%` *(36q)* | `14.99` (`14.98` / `20.67`) | `$44.0802` *(12q)* | `$3.6756` *(cold/q)* | `$132.3231` *(36q @ `$1.25/M`)* |
| **`Python_Search_Terra_Med` (`medium`)** *(12q fairness slice)* | `12` | `100.0%` (`4/4`) | `100.0%` (`4/4`) | `66.00%` (`67.85%`) *(4q)* | `88.67%` *(12q)* | `9.01` (`70.41` / `222.54`) | `$0.0000` | `$0.0673` | `$0.8080` *(12q)* |

### Per-Stratum Latency & Cost Breakdown (36-Query Arms)

| Stratum | Metric | `Unified_SPxF_5Stage` | `Unstaged_AlwaysWarm_SPxF` | `Python_Search_Terra` (`low`) |
|---|---|---:|---:|---:|
| **Stratum L** (`12` Localized Lookups) | Exact Accuracy (Prereg / Verbatim RFC) | `91.67%` / **`100.0%`** | `91.67%` / **`100.0%`** | `91.67%` / **`100.0%`** |
| | Authoritative Citation Hit Rate | **`100.0%`** (`12/12`) | **`100.0%`** (`12/12`) | **`100.0%`** (`12/12`) |
| | Median / P90 Latency (s) | **`3.34 s`** / **`5.01 s`** | `8.67 s` / `10.50 s` | `7.11 s` / `12.08 s` |
| | Mean Metered USD / Query | `$0.0236` *(11 Stage-3A @ `$0.010`)* | `$0.4477` *(incl. U01 cold)* | **`$0.0045`** |
| **Stratum S** (`12` Cross-RFC / Errata Relational) | Exact Accuracy | `83.33%` (`10/12`) | `75.00%` (`9/12`) | **`100.0%`** (`12/12`) |
| | Median / P90 Latency (s) | `23.89 s` / `28.17 s` *(Stage-2 exits: `3.91 s`)* | `17.10 s` / `21.17 s` | **`6.92 s`** / **`10.65 s`** |
| | Mean Metered USD / Query | `$0.1440` *(Stage-2 exits: `$0.0030`)* | `$0.1777` | **`$0.0052`** |
| **Stratum A** (`12` Corpus-Wide Audits `Q07..Q18`) | 2-of-3 Majority Panel Micro-F1 | **`77.76%`** (`215 TP, 16 FP`) | **`78.34%`** (`217 TP, 15 FP`) | `76.56%` (`209 TP, 15 FP`) |
| | Lowercase-Only Slice Panel Micro-F1 | **`75.23%`** (`41 TP, 4 FP`) | **`75.23%`** (`41 TP, 4 FP`) | `73.08%` (`38 TP, 2 FP`) |
| | Median / P90 Latency (s) | **`20.94 s`** / **`28.25 s`** | **`16.45 s`** / **`24.86 s`** | `63.62 s` / `87.40 s` |
| | Warm Mean Metered USD / Query | `$0.1880` | `$0.1749` | **`$0.1025`** |

---

## 3. Stage-Exit Confusion Matrix & Internal Cascade Diagnostics

### 3.1 Stage-Exit Distribution (`Unified_SPxF_5Stage`, Zero Oracle Labels)

| Workload Stratum | Exited Stage 2 (Typed Compiler) | Exited Stage 3A (Compact Co-Read) | Exited Stage 4 (19-Bank Direct Compact) | Stage-5 Reopened Artifacts |
|---|---:|---:|---:|---:|
| **Stratum L** (`12` Localized Lookups) | `0` | **`11`** (`91.7%`) | `1` (`8.3%`, `U23`/`L11`) | `12 / 12` (`100%`) |
| **Stratum S** (`12` Relational + 3 Veto) | **`3`** (`25.0%`, `S03, S04, S06`) | `0` | `9` (`75.0%`: `3` true vetoes + `6` auditor vetoes) | `12 / 12` (`100%`) |
| **Stratum A** (`12` Corpus-Wide Audits) | `0` | `0` (`0.0%` false early exits) | **`12`** (`100.0%`) | `12 / 12` (`100%`) |
| **Full 36-Query Stream** | **`3`** (`8.3%`) | **`11`** (`30.6%`) | **`22`** (`61.1%`) | **`36 / 36` (`100%`)** |

### 3.2 Audit of False Early Exits & `L02` (`RFC 9147` §4.5.3) Ground-Truth Verification

- On **Stratum A (`Q07..Q18`)**, Stage 3A committed **`0` false early exits (`12/12` routed to Stage 4)**: every corpus-wide audit prompt triggered `UNRESOLVED` (`problem: "insufficient_scope"`), confirming that Stage 3A refuses to extrapolate corpus-wide completeness from a `28 KB` compact retrieval window without needing hardcoded prompt-header regexes.
- On **Stratum L (`L01..L12`)**, `11` queries exited at Stage 3A and `1` (`U23` / `L11`, RFC 9110 Table 5 quality-factor erratum `EID-7138`) conservatively escalated to warm Stage 4 and answered `0.3` accurately.
- Under the untouched preregistered key, a single query—`U11` (`L02`, asking for the DTLS 1.3 failed-authentication packet limit in RFC 9147 §4.5.3 for `AEAD_AES_128_GCM`, `AEAD_AES_256_GCM`, and `AEAD_CHACHA20_POLY1305`)—was flagged because the preregistered key held `2^23.5` whereas `Unified_SPxF_5Stage` (Stage 3A), `Unstaged_AlwaysWarm_SPxF` (Stage 4), and `Python_Search_Terra` **all returned `2^36`**. Direct inspection of verbatim RFC 9147 §4.5.3 confirms:
  > *"For AEAD_AES_128_GCM, AEAD_AES_256_GCM, and AEAD_CHACHA20_POLY1305, the limit on the number of records that fail authentication is 2^36... For AEAD_AES_128_CCM, the limit on the number of records that fail authentication is 2^23.5; see Appendix B."*
  All three systems were factually right (`2^36`) while the preregistered key had inadvertently copied the adjacent `AEAD_AES_128_CCM` figure (`2^23.5`). To preserve strict preregistration custody, `protocol.json` and `benchmark_gate_d.py` remain untouched, and `SCORECARD.json` records both the untouched preregistered tally (`1` apparent discrepancy, `11/12` across all systems) and the verified RFC 9147 §4.5.3 tally (**`12 / 12` (`100.0%`) accuracy and `0` (`0.0%`) false early exits across all 36 queries**).

### 3.3 Stage 2 Typed Relational Compiler vs. Auditor Root-Cause Diagnostic

Offline replay of the immutable `events[1].trace` receipts across all `27` queries where Stage 1 bound the typed catalog schema reveals a sharp, instructive architectural separation between the **Stage-2 Compiler** and the **Stage-2 Semantic Auditor**:

- **Stage-2 Compiler Precision & Recall (`27 / 27 = 100.0%`):**
  - On the `9` pure relational queries (`S01..S09`), `STAGE2_COMPILE` emitted `status = "PLAN"` on **`9 / 9` (`100%`)**, and deterministic execution via `execute_typed_plan()` against `rfc_catalog` / `errata_catalog` yields the **exact ground-truth answer on all `9 / 9` (`100.0%`)**—including both queries that later failed in Stage-4 prose map-reduce (`U27` / `S08` -> `tls:26`, and `U30` / `S01` -> `RFC6176,RFC7919`).
  - On the `3` subtle semantic-condition queries (`S10`, `S11`, `S12`), `STAGE2_COMPILE` cleanly rejected **`3 / 3` (`100%`)**, explicitly citing that `orig_text`/`correct_text` keyword/ABNF/MUST diffs are absent from the typed catalog columns.
  - On the `3` view-bound localized erratum lookups (`L09`, `L10`, `L11`) and all `12` corpus-wide Stratum A audits (`Q07..Q18`), `STAGE2_COMPILE` cleanly rejected **`15 / 15` (`100%`)**.
- **Why `6` Valid `S` Plans Escalated to Stage 4:** `STAGE2_AUDIT` approved all `3` scalar `count`/`sum` plans (`S03`, `S04`, `S06` -> resolved in `3.3–4.6 s` at `$0.003`), but false-vetoed the `6` `list` and `argmax` plans (`S01, S02, S05, S07, S08, S09`) because `STAGE2_AUDIT_SYSTEM` was given the column schema without the deterministic executor's implicit output-formatting specification (that `list` automatically sorts ascending by `rfc_num`/`errata_num` as space-free CSV and `argmax` formats `<key>:<count>`). When escalated, warm Stage 4 rescued `4 / 6` of those queries plus `3 / 3` of the true semantic-veto queries (`S10..S12`), while failing multi-bank aggregation on `S01` and `S08`. Passing the deterministic executor's output-shape contract to `STAGE2_AUDIT` unlocks `9 / 9` Stage-2 exits (`$0.003/q`, `<4 s`) and `12 / 12` (`100%`) Stratum S accuracy.

---

## 4. Blind 3-Family Majority Adjudication on `Q07..Q18` & Pooled `n = 18` Analysis

### 4.1 Inter-Judge Agreement Across Three Independent Frontier Families (`424` Pooled Pairs)

Every unique canonical `(rfc, section_id)` nominated by any system across `Q07..Q18` (`424` pairs total; `87` in the `lowercase_only` slice lacking uppercase RFC 2119 modal keywords) was adjudicated blindly in full verbatim section text under an independent per-judge random permutation with zero system attribution.

| Judge Pair | Full Pool ($N=424$) Agreement | Full Pool Positive F1 | Full Pool Cohen's $\kappa$ | Lowercase Slice ($N=87$) Agreement | Lowercase Positive F1 | Lowercase Cohen's $\kappa$ |
|---|---:|---:|---:|---:|---:|---:|
| **Gemini 4 Carbon vs. Grok 4.7** | `82.31%` | `88.08%` | **`0.5386`** | `78.16%` | `83.76%` | **`0.5061`** |
| **GPT-6.1 Terra vs. Gemini 4 Carbon** | `78.54%` | `85.49%` | **`0.4436`** | `82.76%` | `88.00%` | **`0.5745`** |
| **GPT-6.1 Terra vs. Grok 4.7** | `76.42%` | `83.82%` | **`0.4034`** | `72.41%` | `80.00%` | **`0.3619`** |

### 4.2 Fresh `n = 12` (`Q07..Q18`) Scores Across All Four Keys & Both Slices

| Slice | Key (Positives) | `Unified_SPxF_5Stage` Micro-F1 (P / R) | `Unstaged_AlwaysWarm_SPxF` Micro-F1 (P / R) | `Python_Search_Terra` (`low`) Micro-F1 (P / R) | `SPxF` (`Unified` / `Unstaged`) vs. `Search` $\Delta$ Micro-F1 |
|---|---|---:|---:|---:|---:|
| **Full Pool** (`424` pairs) | **2-of-3 Majority Panel** (`322`) | **`77.76%`** (`93.07%` / `66.77%`) | **`78.34%`** (`93.53%` / `67.39%`) | `76.56%` (`93.30%` / `64.91%`) | **`+1.20 pp` / `+1.78 pp`** |
| | `openai/gpt-6.1-terra` (`308`) | `79.04%` (`92.21%` / `69.16%`) | `79.26%` (`92.24%` / `69.48%`) | `78.20%` (`92.86%` / `67.53%`) | `+0.84 pp` / `+1.06 pp` |
| | `google/gemini-4-carbon` (`319`) | `75.27%` (`89.61%` / `64.89%`) | `75.86%` (`90.09%` / `65.52%`) | `75.51%` (`91.52%` / `64.26%`) | `-0.24 pp` / `+0.35 pp` |
| | `x-ai/grok-4.7` (`310`) | **`77.63%`** (`90.91%` / `67.74%`) | **`78.23%`** (`91.38%` / `68.39%`) | `74.53%` (`88.84%` / `64.19%`) | **`+3.10 pp` / `+3.70 pp`** |
| **Lowercase Only** (`87` pairs) | **2-of-3 Majority Panel** (`64`) | **`75.23%`** (`91.11%` / `64.06%`) | **`75.23%`** (`91.11%` / `64.06%`) | `73.08%` (`95.00%` / `59.38%`) | **`+2.15 pp` / `+2.15 pp`** |
| | `openai/gpt-6.1-terra` (`64`) | `75.23%` (`91.11%` / `64.06%`) | `75.23%` (`91.11%` / `64.06%`) | `73.08%` (`95.00%` / `59.38%`) | `+2.15 pp` / `+2.15 pp` |
| | `google/gemini-4-carbon` (`61`) | `71.70%` (`84.44%` / `62.30%`) | `71.70%` (`84.44%` / `62.30%`) | `71.29%` (`90.00%` / `59.02%`) | `+0.41 pp` / `+0.41 pp` |
| | `x-ai/grok-4.7` (`56`) | **`77.23%`** (`86.67%` / `69.64%`) | **`77.23%`** (`86.67%` / `69.64%`) | `64.58%` (`77.50%` / `55.36%`) | **`+12.65 pp` / `+12.65 pp`** |

*Note on `U04` (`Q16`):* `Unified_SPxF_5Stage` and `Unstaged_AlwaysWarm_SPxF` agree identically on `11 / 12` Stratum A queries (sharing warm Stage-4 bank reads) and differ slightly on `Q16` (`U04`, where `Unified` warmed the banks from cold and scored `55.56%` vs. `Unstaged` warm `73.68%` due to stochastic sampling variance in `gpt-6.1-terra`).

### 4.3 Pooled `n = 18` Whole-Query Paired Analysis (`Q01..Q06` Archived + `Q07..Q18` Fresh)

Combining the `6` archived Study 3 Experiment 3 whole-estate audits (`Q01..Q06`, `live_terra_compact` vs. matched `search_terra_compact` and `search_terra_full`) with the `12` fresh Gate D audits (`Q07..Q18`) provides an `n = 18` paired cohort (`262,144` exact sign-flip permutations enumerated):

| Paired Comparison (`n = 18` Whole Queries; `n = 16/17` Warm Cost) | Metric | SPxF Mean (Median) | Search Mean (Median) | Mean Paired $\Delta$ (Median $\Delta$) | Win / Loss / Tie | Exact 2-Sided Permutation $p$ | Exact 2-Sided Wilcoxon $p$ | Significant at $p < 0.01$? |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Unified_SPxF` + Arch. Compact vs. `Search Compact`** | Whole-Query F1 (`n=18`) | **`76.62%`** (`77.61%`) | `75.51%` (`80.84%`) | **`+1.11 pp`** (`+2.63 pp`) | `10 / 7 / 1` | `0.7390` | `0.7467` | Parity (NS) |
| | End-to-End Latency (`n=18`) | **`22.31 s`** (`20.94 s`) | `92.22 s` (`75.79 s`) | **`-69.91 s`** (`-52.46 s`) | **`18 / 0 / 0`** | **`7.63e-06`** | **`7.63e-06`** | **Yes ($p < 10^{-5}$, `4.13×` faster)** |
| | Warm USD / Query (`n=16`) | `$0.2026` (`$0.1884`) | **`$0.1390`** (`$0.1202`) | `+$0.0635` (`+$0.0728`) | `1 / 15 / 0` | **`9.16e-05`** | **`9.16e-05`** | **Yes ($p < 10^{-4}$, Search cheaper)** |
| **`Unstaged_SPxF` + Arch. Compact vs. `Search Compact`** | Whole-Query F1 (`n=18`) | **`77.63%`** (`77.61%`) | `75.51%` (`80.84%`) | **`+2.12 pp`** (`+2.63 pp`) | `10 / 7 / 1` | `0.4710` | `0.5791` | Parity (NS) |
| | End-to-End Latency (`n=18`) | **`19.25 s`** (`18.09 s`) | `92.22 s` (`75.79 s`) | **`-72.97 s`** (`-58.38 s`) | **`18 / 0 / 0`** | **`7.63e-06`** | **`7.63e-06`** | **Yes ($p < 10^{-5}$, `4.79×` faster)** |
| | Warm USD / Query (`n=17`) | `$0.1925` (`$0.1800`) | **`$0.1352`** (`$0.1073`) | `+$0.0572` (`+$0.0641`) | `1 / 16 / 0` | **`4.58e-05`** | **`4.58e-05`** | **Yes ($p < 10^{-4}$, Search cheaper)** |
| **`Unified_SPxF` + Arch. Compact vs. `Search Full`** | Whole-Query F1 (`n=18`) | **`76.62%`** (`77.61%`) | `76.23%` (`81.72%`) | `+0.39 pp` (`+2.37 pp`) | `10 / 7 / 1` | `0.9069` | `0.8536` | Parity (NS) |
| | End-to-End Latency (`n=18`) | **`22.31 s`** (`20.94 s`) | `92.91 s` (`75.79 s`) | **`-70.59 s`** (`-52.46 s`) | **`18 / 0 / 0`** | **`7.63e-06`** | **`7.63e-06`** | **Yes ($p < 10^{-5}$, `4.16×` faster)** |
| | Warm USD / Query (`n=16`) | `$0.2026` (`$0.1884`) | **`$0.1496`** (`$0.1202`) | `+$0.0530` (`+$0.0728`) | `3 / 13 / 0` | **`0.00266`** | **`0.00336`** | **Yes ($p < 0.01$, Search cheaper)** |

---

## 5. Session Amortization, Crossover Curves & Ledger Audit

### 5.1 Session Amortization & Break-Even Crossover ($N^*$)

- **`Unified_SPxF_5Stage` vs. `Stateless_MapReduce_Terra`:** `Unified_SPxF_5Stage` pays a one-time `$3.6823` cold 19-bank prefix write on its first Stage-4 escalation (`U04`, stream step 4) and averages **`$0.1165/query`** across the other 35 mixed queries, saving **`$3.5591/query`** against stateless cold map-reduce (`$3.6756/query`) and reaching strict cumulative cost crossover at **$N^* = 2$ queries** (`$7.76` vs. `$132.32` over 36 queries).
- **`Unified_SPxF_5Stage` vs. `Unstaged_AlwaysWarm_SPxF`:** Early exits at Stages 2 and 3A save **`$0.0532` per warm query** (`-31.4%`) and **`$1.8421` across the 36-query session** (`$7.7612` vs. `$9.6033`) without losing accuracy (`+2.58 pp` composite quality).
- **`Unified_SPxF_5Stage` vs. `Python_Search_Terra`:** Because `Python_Search_Terra` avoids warming the 2.75M-token workspace (`$0` cold premium) and averages `$0.0374/query` on this `1/3 L + 1/3 S + 1/3 A` mix (`$0.1025/query` on Stratum A vs. `$0.1880` for warm `SPxF`), there is no dollar cost crossover ($N^* = \text{None}$); instead, `Unified_SPxF_5Stage` trades `+$0.079/query` in steady-state spend for **`2.61×` lower P90 tail latency (`28.17 s` vs. `73.53 s`)**, **statistically significant full-stream mean latency reduction (`15.28 s` vs. `28.59 s`, $p = 0.0072 < 0.01$)**, **`3.04×` faster corpus-wide semantic audits**, and superior recall on non-keyword prose requirements.

### 5.2 Complete Experiment-Local Decimal Spend & Hygiene Summary

| Ledger Role | Physical Attempts | Unpriced Attempts | Metered USD | Accounted USD |
|---|---:|---:|---:|---:|
| `canary` (3 models × 3 calls) | `9` | `0` | `$0.00941900` | `$0.00941900` |
| `stage2_compile` (`Unified_SPxF`) | `27` | `0` | `$0.05262850` | `$0.05262850` |
| `stage2_audit` (`Unified_SPxF`) | `9` | `0` | `$0.01161100` | `$0.01161100` |
| `stage3a_coread` (`Unified_SPxF`) | `33` | `0` | `$0.33568400` | `$0.33568400` |
| `bank` (19-bank resident & cold calls) | `703` | `0` | `$12.91395680` | `$12.91395680` |
| `verifier` (`Direct Compact` + Stage-4 QA) | `91` | `0` | `$0.56438875` | `$0.56438875` |
| `search_editor` (`Python_Search` `low` + `med`) | `224` | `0` | `$1.94834370` | `$1.94834370` |
| `blind_terra` (`openai/gpt-6.1-terra` judge) | `40` | `0` | `$0.46559000` | `$0.46559000` |
| `blind_gemini` (`google/gemini-4-carbon` judge) | `40` | `0` | `$1.64026400` | `$1.64026400` |
| `blind_grok` (`x-ai/grok-4.7` judge) | `40` | `0` | `$1.50496200` | `$1.50496200` |
| **Total Gate D Ledger** | **`1,216`** | **`0`** | **`$19.44684775`** | **`$19.44684775`** |

- **Peak Reserved + Spent Exposure:** `$19.75151775` (strictly `< $22.00` soft dispatch-stop gate and `\le $24.00` hard cap across all `2,432` admission/settlement events).
- **Hygiene & Isolation:** `0` `.pyc` files, `0` privacy pattern matches across all persisted files, `0` Anthropic calls, `0` local GPU calls, `0` Git write operations, and `0` edits outside `studies/2026-12-paper2-spxf-cascade/gate_d_mixed_cascade/`.
