# Gate B: Causal Zero-Lookahead Online Cache-Refresh Validation

**Model:** `openai/gpt-6-luna` · **Duration:** 7920.0 s (132.00 min) · **Validation Metered/Accounted USD:** `$1.014612010` / `$1.014612010` (absent cost: `0`)

## Headline Comparison (132-Minute Open-Loop Trace, 48 Tasks / 76 Bank Requests per Policy)

| Policy | Lookahead | Token reuse | Request hits | All banks warm | Correct | Median TTFT | p95 task latency | Warmers | Maint USD | Total USD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `passive` | none | 90.67% | 70/76 | 43/48 | 43/48 | 1.318 s | 14.203 s | 0 | $0.000000 | $0.416622 |
| `fixed_25m` | none | 99.98% | 76/76 | 48/48 | 43/48 | 1.155 s | 10.700 s | 25 | $0.049086 | $0.316272 |
| `causal_online` | none | 99.98% | 76/76 | 48/48 | 41/48 | 1.175 s | 10.104 s | 7 | $0.015292 | $0.281717 |
| `archived_demand_aware` (Paper I ref) | future trace + end | 98.68% | 75/76 | 47/48 | 46/48 | 1.087 s | 7.313 s | 7 | $0.015291 | $0.302916 |

### Key Contrasts

- **`causal_online` vs. `fixed_25m`:** 7 vs. 25 warmers (72.0% fewer warmers), $0.015292 vs. $0.049086 maintenance USD (68.85% reduction), and $0.281717 vs. $0.316272 total USD (+10.93% savings).
- **`causal_online` vs. `passive`:** 48/48 vs. 43/48 all-banks-warm tasks, 76/76 vs. 70/76 foreground cache hits, and $0.281717 vs. $0.416622 total USD (+32.38% savings).
- **Zero-lookahead parity with archived lookahead `demand_aware`:** `causal_online` uses strictly past observations (`t_obs <= now_s`, zero access to future scheduled arrivals or total trace duration) and fires 7 warmers (vs. 7 in the archived lookahead run).

## Offline Pre-Run Simulation (Frozen Before Live Dispatch)

| Policy | Predicted Warmers | Predicted FG Reuse | Predicted Warm Tasks | Predicted Maint USD | Predicted Total USD |
|---|---:|---:|---:|---:|---:|
| `passive` | 0 | 90.68% | 43/48 | $0.000000 | $0.416315 |
| `fixed_25m` | 25 | 100.00% | 48/48 | $0.049084 | $0.315629 |
| `causal_online` | 7 | 100.00% | 48/48 | $0.015284 | $0.281829 |
| `archived_demand_aware` | 7 | 100.00% | 48/48 | $0.015284 | $0.281829 |

## Per-Bank Breakdown & Miss Audit

| Policy | Bank | FG Hits | FG Reuse | Maint Calls | Max Inter-Arrival (s) | 24m Coverage |
|---|---|---:|---:|---:|---:|---:|
| `passive` | A | 29/29 | 99.98% | 0 | 492.0 | 100.00% |
| `passive` | B | 21/21 | 99.98% | 0 | 657.8 | 100.00% |
| `passive` | C | 17/17 | 99.98% | 0 | 803.0 | 100.00% |
| `passive` | D | 2/5 | 39.99% | 0 | 2508.2 | 68.85% |
| `passive` | E | 1/4 | 25.00% | 0 | 2950.0 | 56.63% |
| `fixed_25m` | A | 29/29 | 99.98% | 5 | 480.0 | 100.00% |
| `fixed_25m` | B | 21/21 | 99.98% | 5 | 657.8 | 100.00% |
| `fixed_25m` | C | 17/17 | 99.98% | 5 | 766.4 | 100.00% |
| `fixed_25m` | D | 5/5 | 99.98% | 5 | 1500.0 | 98.50% |
| `fixed_25m` | E | 4/4 | 99.99% | 5 | 1500.0 | 98.48% |
| `causal_online` | A | 29/29 | 99.98% | 0 | 492.0 | 100.00% |
| `causal_online` | B | 21/21 | 99.98% | 0 | 658.9 | 100.00% |
| `causal_online` | C | 17/17 | 99.98% | 0 | 767.0 | 100.00% |
| `causal_online` | D | 5/5 | 99.98% | 3 | 1443.6 | 99.95% |
| `causal_online` | E | 4/4 | 99.99% | 4 | 1440.9 | 99.99% |

### Observed Foreground Cache Misses

- `passive` (6): passive_16_E, passive_24_D, passive_32_E, passive_38_D, passive_47_D, passive_47_E
- `fixed_25m` (0): none
- `causal_online` (0): none

## Causal Controller Design & Offline Causality Proof

- **Hard interface boundary (`CausalObservation`):** Frozen slotted dataclass holding only `now_s`, bank names, and completed past `AccessEvent` records. Its `__post_init__` rejects any event with `request_start_s > now_s` or `completion_s > now_s`, and exposes no fields for future arrivals, remaining queues, or trace duration.
- **Refresh & dormancy logic:** Anchors each bank's next refresh to `last_ok_request_start_s + 1440.0 s` (24.0-min horizon from frozen calibration, 60 s below the 5/5 proven 25.0-min hit point), paced at `<= 2` maintenance starts per rolling 60.3 s. Computes a strictly causal Bayesian foreground arrival rate `lambda_hat = (n_fg + 1) / (max(now_s, 1) + 1440)` and suppresses refreshes for dormant banks whenever Bayesian renewal break-even fails (`1 - exp(-lambda_hat * H) <= c_warm / (c_miss - c_warm)`), Karlin ski-rental cap is reached, or elapsed idle time exceeds `max(3H, 2 * max_past_fg_gap)`.
- **Unit-tested invariance:** Offline verification replays `CausalOnlineController.decide()` across all trace timestamps under future truncation and randomized future mutations, confirming byte-identical decisions, plus counterfactual 6-hour dormancy cooling and foreground reactivation.

## Integrity & Verification

- Frozen protocol SHA-256: `afc9a5dafb0f494dd43c0c0b557a86ba38c77fafda50e3be4fd0cc1e28e1076e`
- Frozen predictions SHA-256: `f9c78b5f49aa8b3cc5f7ee9830ef40af949896f487c19352f4d5924dfdda8383`
- Frozen calibration SHA-256 (reused read-only): `f0585871dd6c6322211be4d903ee73533bbe7e99ed87879e2a06bdbfddd97e3f`
- Complete run: `True` · Interruptions: `0` · HTTP 429: `0` · Failed attempts: `0`

Run standalone offline verification (network-blocked, read-only):

```sh
python3 -B verify.py
shasum -a 256 -c SHA256SUMS
```
