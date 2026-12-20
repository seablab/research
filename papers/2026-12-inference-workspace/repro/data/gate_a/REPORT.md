# What limits a resident inference workspace?

**Paper 1 · Gate A · Dense-attention replication**

A 1.956-fold increase in KV capacity moved the discounted spread workload from **seven banks to at least fourteen**. Full-price traffic stayed quota-limited at four spread banks and three burst banks. Discounted bursts hit response deadlines well before consuming the enlarged cache. The model identified the limiting resource more reliably than it predicted the exact burst capacity.

## Prospective predictions and observations

K is the number of distinct banks that remain warm and meet every deadline over three scheduled periods. An arrow connects the frozen p95 prediction to the measured result. A pass at fourteen reaches the study ceiling. It sets a lower bound on physical capacity.

| Traffic | Slots | Read weight | D1 predicted → observed | D1 wall | D2 predicted → observed | D2 wall |
|---|---:|---:|---:|---|---:|---|
| Spread | 8 | 1.0 | 4 → 4 | Quota | 4 → 4 | Quota |
| Spread | 8 | 0.1 | 7 → 7 | Memory | 14 → ≥14 | Study ceiling |
| Spread | 8 | 0.0 | 7 → 7 | Memory | 14 → ≥14 | Study ceiling |
| Burst | 8 | 1.0 | 3 → 3 | Quota¹ | 3 → 3 | Quota |
| Burst | 8 | 0.1 | 3 → 5 | Queue SLA | 7 → 7 | Queue SLA |
| Burst | 8 | 0.0 | 3 → 5 | Queue SLA | 8 → 8 | Queue SLA |
| Burst | 4 | 0.1 | 4 → 4 | Queue SLA | 5 → 5 | Queue SLA |
| Burst | 4 | 0.0 | 4 → 4 | Queue SLA | 5 → 6 | Queue SLA |

¹ D1's full-price burst prediction tied quota with the deadline. The frozen tie rule selected quota. Only the quota failed in the four-bank test.

**Capacity and classification.** The frozen p95 predictor classified 43/46 primary trials correctly and 46/51 with the five boundary follow-ups. It identified **14/14 observed resource walls**. The other two conditions passed at the study ceiling, as predicted. The true limit in those conditions remains unknown.

| Capacity accuracy | Exact K | Mean absolute error in banks |
|---|---:|---:|
| D1 | 6/8 | 0.5000 |
| D2, capped at fourteen | 7/8 | 0.1250 |
| Both, capped at fourteen | 13/16 | 0.3125 |
| Only adjacent pass and failure pairs | 11/14 | 0.3571 |

**Why D1 missed two capacities.** Both D1 discounted eight-slot burst brackets ended with passes at four banks. Four additional cells established passes at five and warm deadline failures at six (3.559 and 3.845 seconds). Tightening the cap reduced observed capacity from five to four. The primary prediction reversed this direction. D1's user width-eight p95 was 3.776 seconds against a median of 2.198 seconds. Only five calibration batches were available, so one slow batch set the p95.

**The D2 miss.** In D2 the width-eight p95 was 1.539 seconds. The four-slot zero-price burst passed at six with a maximum of 3.425 seconds, while the 0.1-weight trial missed at 3.524 seconds. A 24-millisecond overrun warrants caution about the repeatability of that boundary.

The [D2 follow-up](d2_followup/bracket.csv) closed the remaining interval. At seven banks and zero read price, fourteen requests competed for four slots. Two of fourteen missed the 3.5-second deadline in each period. The slowest responses took 4.346, 4.211 and 4.111 seconds against a 4.464-second p95 forecast. All 42 user responses contained all three codes and reused at least 99.5% of prompt tokens. All 21 refreshes finished within 0.810 seconds. The predictor correctly anticipated failure at seven but placed the boundary at five because it also forecast failure at six (3.580 seconds).

**Sensitivity.** The frozen median variant classified 45/46 primary trials and 50/51 including follow-ups. It matched 15/16 capacities on the capped scale with a mean absolute error of 0.0625 banks. It remains a secondary analysis. The p95 score retains all misses. These are finite scheduled trials on one deployment, with shared banks and no independent estimate of workload-to-workload variance.

## Physical capacity and retrieval

At 64 full-attention layers, eight KV heads and 128 dimensions per head, keys and values require 256 KiB per token at 16 bits and 128 KiB at eight bits. The 16-bit requirement is 12.8 times the archived hybrid's 20 KiB. D1 supplied 3,616 blocks of 64 tokens (231,424 tokens, 5.65 native windows). D2 supplied 7,072 blocks (452,608 tokens, 11.05 windows). Both exceed the initial pool forecasts. The same model architecture, weight byte count and 40,960-token native window were checked before each phase. Changing cache dtype can also change service speed, so the burst shift cannot be attributed to memory size alone.

| Untouched-victim sweep | D1 · 16-bit | D2 · FP8 |
|---|---:|---:|
| Estimated blocks below the crossing | 3,206–3,330 | 6,942–7,067 |
| Estimated blocks above the crossing | 3,734–3,736 | 7,471–7,472 |
| Resident prefixes below → above | 7 → 8 | 15 → 16 |
| Warm and exact idle probes | 21/21 | 45/45 |
| Oldest-bank reuse under pressure | 71.3–78.4% | 4.2–26.8% |
| Newest bank warm under pressure | 3/3 | 3/3 |

The mean prime was 29,857 tokens. Each matched pair probed the oldest bank before any sweep. D2 used fresh namespace copies beyond the fourteen distinct banks solely for physical pressure. The idle arm waited for the competing prime's duration. All six pairs met the timing tolerances. Partial eviction of the oldest prefix with warm newest prefixes is consistent with LRU. Six trials cannot uniquely identify the entire replacement policy.

**Recall is separate from service.** Every pressure victim returned all three codes, including victims below 90% reuse. Conversely, warm service did not always recover every code. Exact ordered recall among served user requests was 600/600 for D1 and 738/744 for D2. All six D2 omissions were the ALPHA value in B08. Three occurred at 13 spread banks with weight 0.1 and three at nine burst banks with zero price and eight slots. No error occurred in either 14-bank spread cell. Neither failed-recall cell overlapped recorded Mac sleep. The trial cannot isolate quantization as the cause.

## Timing interruption and evidence

The initial served alias pointed to a 28-layer, 1.50 GB mount. A read-only preflight caught the mismatch before inference. The corrected mount had 64 layers, 64 query heads and 34,322,567,640 bytes of FP8 weights. The [initial](preflight.json) and [corrected](preflight_corrected.json) checks are retained.

Four Mac idle sleeps fell between requests in four D2 cells. A fifth coincided with a setup connection reset. Recovery preserved the original grid and all 949 original attempts. Nine completed cells were retained. All four affected cells were repeated under a temporary idle-sleep assertion and reproduced their original classifications and refusal counts. The interrupted setup restarted in a fresh namespace. The [recovery plan](d2/recovery_plan.json) specifies the selection independently of performance. The raw archive includes 124 superseded attempts and five interrupted setup calls.

After all primary cells completed, the first attempt at a seven-bank follow-up lost its model endpoint during the second prime. The calendar subsequently showed a different model and a competing request. That attempt stopped before any measured requests. The 96-millisecond HTTP error ended 55 milliseconds after the final counter sample. The missing right bracket is explicit in the [continuation table](d2/continuation/counter_brackets.csv). The follow-up restarted in a later booking with the [original forecast](d2/d2_alpha_queueing/frozen_predictions_d2.json), the same 7,072-block FP8 pool and a fresh namespace. The six-bank pass and seven-bank failure therefore span a model restart. No calibration or threshold changed.

Across both dense regimes, 3,218/3,219 attempts have both counter samples, including all measured cells. The two unsuccessful setup calls returned no usage. All reported metering excludes unknown token counts. External API expenditure was **$0.00**.

## Study 3 retrodiction

The original study recorded predictions alongside observations in the observed grid. We reconciled it with the frozen v1 plan, regenerated the seeded traces, and retained the secondary lower bracket separately. The same v2 equations use the original deadlines, 2.1-million-token quota, bank costs, arrival traces and eight slots.

| Traffic | Read weight | v1 K | v2 K | Observed K | First wall |
|---|---:|---:|---:|---:|---|
| Spread | 1.0 | 5 | 5 | 5 | Quota |
| Spread | 0.1 | 13 | 13 | 13 | Memory |
| Spread | 0.0 | 13 | 13 | 13 | Memory |
| Burst | 1.0 | 3 | 3 | 3 | Quota |
| Burst | 0.1 | 5 | 3 | 4 | Queue SLA |
| Burst | 0.0 | 5 | 3 | 3² | Queue SLA |

² Only the secondary three-bank pass closes this bracket. The primary observations establish failure at four.

V2 classified 19/20 primary cells correctly versus 17/20 for v1. Both models had 0.20-bank mean error and identified 5/5 walls on the five resolved primary conditions. Including the secondary point, error fell from 0.50 to 0.17 banks. Both versions identified 6/6 walls. This is retrospective evidence.

V1 already summed wave times, but its width multiplier used ratios to slow single-bank reference measurements. The width-eight reference included a 1.793-second outlier. Applying its 1.474 multiplier to a faster bank set understated the measured width-eight median of 2.643 seconds. V2 interpolates measured p95 batch maxima by width, then scales by active mean prompt tokens divided by calibration mean prompt tokens. The archived width-eight p95 was 2.995 seconds. No held-out observations set the coefficients.

## Prespecified workload and scoring

The model intersects the first memory, retention, quota and deadline limits. Memory sums whole blocks including output allowances. Warm calibration makes retention a conditional ceiling of fourteen within the observed interval. There is no independent long-term expiration estimate. Calibration used widths 1, 2, 4 and 8. Two fanouts over four resident banks allowed width eight under D1. The 112-row grid for each regime was frozen after 182 calibration calls and before test setup.

Each cell starts with fresh primes outside its synthetic ledger. Three 62-second periods then share a 270,000-token rolling 60-second ceiling. Spread alternates user and refresh pairs every two seconds. Burst releases two user fanouts together and one refresh fanout eight seconds later. Each admission reserves a full prompt. The ledger refunds the discounted cached share in tenths of a token. The predictor sums synchronized waves of up to the available slots and accounts for refund delays. The actual proxy releases slots individually at completion.

A cell passes if every read is at least 90% cached, no request is refused, and the last response arrives within 3.5 seconds for users and 5.0 seconds for refreshes from scheduled release. For concurrent failures, cache loss takes precedence over refusals, which precede warm deadline misses. This classification describes the first observed boundary and does not independently establish causation. All predictions, receipts and source digests are local commitments with no external timestamp authority.
