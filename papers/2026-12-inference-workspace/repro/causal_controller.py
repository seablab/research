"""Strictly causal, zero-lookahead online cache-refresh controller with hard interface boundary."""
import sys
sys.dont_write_bytecode = True

import math
from dataclasses import dataclass

# List-rate constants for openai/gpt-6-luna (USD per 1M tokens)
LUNA_WRITE_RATE = 0.125
LUNA_CACHED_RATE = 0.010
DEFAULT_WARM_TO_MISS_RATIO = LUNA_CACHED_RATE / (LUNA_WRITE_RATE - LUNA_CACHED_RATE)


@dataclass(frozen=True, slots=True)
class AccessEvent:
    """One completed past observation strictly at or before now_s."""
    bank: str
    phase: str  # "prime", "foreground", or "maintenance"
    request_start_s: float
    completion_s: float
    ok: bool
    hit: bool | None = None

    def __post_init__(self):
        if self.phase not in ("prime", "foreground", "maintenance"):
            raise ValueError(f"Invalid phase: {self.phase}")
        if self.completion_s < self.request_start_s - 1e-6:
            raise ValueError("completion_s precedes request_start_s")


@dataclass(frozen=True, slots=True)
class CausalObservation:
    """Hard causal interface boundary: strictly past observations t_obs <= now_s only.

    Intentionally excludes any future scheduled arrival timestamps, remaining task queues,
    or total trace duration / end time.
    """
    now_s: float
    banks: tuple[str, ...]
    events: tuple[AccessEvent, ...]
    horizon_s: float = 1440.0  # 24.0-minute safety horizon anchored to request_start_ts
    rpm_limit: int = 2
    rpm_window_s: float = 60.3
    retry_backoff_s: float = 60.0
    warm_to_miss_ratio: float = DEFAULT_WARM_TO_MISS_RATIO
    dormancy_prior_alpha: float = 1.0
    dormancy_prior_beta_s: float = 1440.0
    min_dormancy_horizons: float = 3.0
    gap_multiplier: float = 2.0

    def __post_init__(self):
        if self.horizon_s <= 0 or self.rpm_limit <= 0:
            raise ValueError("Invalid controller horizon or RPM limit")
        if not (0.0 < self.warm_to_miss_ratio < 1.0):
            raise ValueError("warm_to_miss_ratio must lie in (0, 1)")
        for ev in self.events:
            if ev.request_start_s > self.now_s + 1e-9 or ev.completion_s > self.now_s + 1e-9:
                raise ValueError(
                    f"Causality violation: event ({ev.bank}, {ev.phase}, start={ev.request_start_s}, "
                    f"end={ev.completion_s}) exceeds now_s={self.now_s}"
                )


@dataclass(frozen=True, slots=True)
class CausalDecision:
    action: str  # "dispatch", "wait", "idle_cooled"
    bank: str | None
    due_s: float | None
    paced_due_s: float | None
    seq: int | None
    reason: str
    bank_diagnostics: dict


class CausalOnlineController:
    """Zero-lookahead online cache-refresh controller.

    Rules (derived solely from past events t_obs <= now_s and calibrated horizon H = 24.0 min):
    1. Anchor each bank's next refresh strictly to request_start_s of its most recent successful
       prime/foreground/maintenance access: due_s = last_ok_start_s + H.
    2. Compute a causal Bayesian foreground arrival rate strictly from past foreground accesses:
         lambda_hat(b, now) = (n_fg + alpha_0) / (max(now, 1.0) + beta_0).
       Under a memoryless renewal model, expected maintenance spend per foreground hit is
       c_warm / (1 - exp(-lambda_hat * H)); refreshing is strictly cost-saving iff
         p_hit = 1 - exp(-lambda_hat * H) > c_warm / (c_miss - c_warm).
    3. Enforce causal dormancy cooling using observed past inter-arrival history:
       Let idle_fg = max(0, now - last_fg_or_prime_s) and max_past_gap be the longest completed
       inter-arrival gap between past foreground accesses of bank b. Cool bank b (suppress
       refreshes until a new foreground request reactivates it) if ANY of:
         - p_hit <= warm_to_miss_ratio (Bayesian economic break-even violated), OR
         - consecutive_idle_warmers >= floor(1 / warm_to_miss_ratio) (Karlin ski-rental cap), OR
         - idle_fg >= min(k_ski * H, max(min_dormancy_horizons * H, gap_multiplier * max_past_gap)).
    4. Pace maintenance dispatches to at most rpm_limit starts per rolling 60.3 s window.
    """

    @staticmethod
    def decide(obs: CausalObservation) -> CausalDecision:
        maint_events = sorted(
            (e for e in obs.events if e.phase == "maintenance"),
            key=lambda e: e.request_start_s,
        )
        if len(maint_events) >= obs.rpm_limit:
            paced_floor_s = maint_events[-obs.rpm_limit].request_start_s + obs.rpm_window_s
        else:
            paced_floor_s = -1e9

        k_ski = max(1, int(1.0 / obs.warm_to_miss_ratio))
        t_eff = max(obs.now_s, 1.0)

        candidates = []
        diagnostics = {}

        for bank in obs.banks:
            bank_events = [e for e in obs.events if e.bank == bank]
            ok_events = [e for e in bank_events if e.ok]
            if not ok_events:
                diagnostics[bank] = {"status": "unprimed"}
                continue

            last_ok_start = max(e.request_start_s for e in ok_events)
            primes = [e.request_start_s for e in bank_events if e.phase == "prime" and e.ok]
            prime_start = min(primes) if primes else min(e.request_start_s for e in ok_events)

            fg_starts = sorted(e.request_start_s for e in bank_events if e.phase == "foreground")
            n_fg = len(fg_starts)
            last_fg_anchor = fg_starts[-1] if fg_starts else prime_start

            bank_maint = sorted(
                (e for e in bank_events if e.phase == "maintenance"),
                key=lambda e: e.request_start_s,
            )
            consecutive_idle_warmers = sum(1 for e in bank_maint if e.request_start_s > last_fg_anchor)
            max_past_gap = max((y - x for x, y in zip(fg_starts, fg_starts[1:])), default=0.0)
            idle_since_fg = max(0.0, obs.now_s - last_fg_anchor)

            lambda_hat = (n_fg + obs.dormancy_prior_alpha) / (t_eff + obs.dormancy_prior_beta_s)
            p_hit = 1.0 - math.exp(-lambda_hat * obs.horizon_s)
            dormancy_limit_s = min(
                k_ski * obs.horizon_s,
                max(obs.min_dormancy_horizons * obs.horizon_s, obs.gap_multiplier * max_past_gap),
            )

            cooled_reason = None
            if p_hit <= obs.warm_to_miss_ratio:
                cooled_reason = "bayesian_breakeven"
            elif consecutive_idle_warmers >= k_ski:
                cooled_reason = "ski_rental_cap"
            elif idle_since_fg >= dormancy_limit_s:
                cooled_reason = "dormancy_horizon"

            raw_due = last_ok_start + obs.horizon_s
            if bank_maint and not bank_maint[-1].ok:
                raw_due = max(raw_due, bank_maint[-1].completion_s + obs.retry_backoff_s)
            paced_due = max(raw_due, paced_floor_s)

            diagnostics[bank] = {
                "last_ok_start_s": round(last_ok_start, 3),
                "n_fg": n_fg,
                "idle_since_fg_s": round(idle_since_fg, 3),
                "max_past_fg_gap_s": round(max_past_gap, 3),
                "consecutive_idle_warmers": consecutive_idle_warmers,
                "lambda_hat_per_s": round(lambda_hat, 8),
                "p_hit_horizon": round(p_hit, 6),
                "dormancy_limit_s": round(dormancy_limit_s, 3),
                "cooled": cooled_reason is not None,
                "cooled_reason": cooled_reason,
                "due_s": round(raw_due, 3),
                "paced_due_s": round(paced_due, 3),
            }

            if cooled_reason is None:
                candidates.append((paced_due, raw_due, bank, len(bank_maint) + 1))

        if not candidates:
            return CausalDecision(
                action="idle_cooled",
                bank=None,
                due_s=None,
                paced_due_s=None,
                seq=None,
                reason="all_banks_cooled_or_unprimed",
                bank_diagnostics=diagnostics,
            )

        candidates.sort(key=lambda x: (x[0], x[1], x[2]))
        paced_due, raw_due, bank, seq = candidates[0]
        if paced_due <= obs.now_s + 1e-9:
            return CausalDecision(
                action="dispatch",
                bank=bank,
                due_s=raw_due,
                paced_due_s=paced_due,
                seq=seq,
                reason="horizon_due",
                bank_diagnostics=diagnostics,
            )
        return CausalDecision(
            action="wait",
            bank=bank,
            due_s=raw_due,
            paced_due_s=paced_due,
            seq=seq,
            reason="next_causal_deadline",
            bank_diagnostics=diagnostics,
        )


def fixed_25m_next_due(
    now_s: float,
    banks: tuple[str, ...],
    events: tuple[AccessEvent, ...],
    *,
    period_s: float = 1500.0,
    rpm_limit: int = 2,
    rpm_window_s: float = 60.3,
    retry_backoff_s: float = 60.0,
) -> tuple[float, float, str, int] | None:
    """Deterministic fixed 25.0-minute refresh grid anchored to each bank's prime request_start_ts.

    Matches the archived exp_c_luna `fixed` baseline (5 refreshes per bank over 132 min,
    irrespective of foreground arrivals, paced at <= rpm_limit starts per rolling 60.3 s).
    """
    maint_events = sorted(
        (e for e in events if e.phase == "maintenance"),
        key=lambda e: e.request_start_s,
    )
    if len(maint_events) >= rpm_limit:
        paced_floor_s = maint_events[-rpm_limit].request_start_s + rpm_window_s
    else:
        paced_floor_s = -1e9

    candidates = []
    for bank in banks:
        bank_events = [e for e in events if e.bank == bank]
        primes = [e for e in bank_events if e.phase == "prime" and e.ok]
        if not primes:
            continue
        prime_start = primes[0].request_start_s
        bank_maint = sorted(
            (e for e in bank_events if e.phase == "maintenance"),
            key=lambda e: e.request_start_s,
        )
        seq = len(bank_maint) + 1
        raw_due = prime_start + seq * period_s
        if bank_maint and not bank_maint[-1].ok:
            raw_due = max(raw_due, bank_maint[-1].completion_s + retry_backoff_s)
        paced_due = max(raw_due, paced_floor_s)
        candidates.append((paced_due, raw_due, bank, seq))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    return candidates[0]
