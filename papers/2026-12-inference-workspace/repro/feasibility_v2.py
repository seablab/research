import sys
sys.dont_write_bytecode = True

"""Forward predictions using only calibrated inputs and the offered trace."""
from itertools import groupby
from statistics import fmean

BANKS = tuple(f"B{i:02d}" for i in range(1, 15))
WIDTHS = (1, 2, 4, 8)
LIMITS = {"prime": 6, "user": 64, "refresh": 6}
ALPHAS = (1.0, 0.1, 0.0)
CONDITIONS = tuple((p, a, 8) for p in ("spread", "burst") for a in ALPHAS) + (
    ("burst", 0.1, 4), ("burst", 0.0, 4))
KINDS = ("user", "refresh")


def events(profile, k):
    """Three successive periods share one ledger. Release times are scheduled."""
    if profile not in ("spread", "burst") or not 1 <= k <= len(BANKS):
        raise ValueError("invalid trace")
    active = BANKS[:k]
    jobs = []

    def release(t, kind, group):
        for bank in group:
            jobs.append(dict(at_s=float(t), kind=kind, bank=bank, seq=100000 + len(jobs)))

    if profile == "spread":
        for i in range(0, k, 2):
            release(2 * i, "user", active[i:i + 2])
            release(2 * i + 2, "refresh", active[i:i + 2])
    else:
        release(0, "user", active * 2)
        release(8, "refresh", active)
    return [dict(job, at_s=cycle * 62. + job["at_s"], seq=job["seq"] + cycle * 100)
            for cycle in range(3) for job in jobs]


def batch_service(model, kind, banks, quantile="p95"):
    """Interpolate direct batch times and reference context sizes by width.

    Approximate dense attention work at fixed width as proportional to mean
    prompt length. No individual single-request latency normalizes a batch.
    """
    if not 1 <= len(banks) <= max(WIDTHS) or quantile not in ("p95", "median"):
        raise ValueError("invalid batch")
    costs = model["bank_costs"]
    n = len(banks)
    curve = model["calibration"][kind]
    low = max(w for w in WIDTHS if w <= n)
    high = min(w for w in WIDTHS if w >= n)

    def interpolate(field):
        a = curve[str(low)][field]
        if low == high:
            return a
        b = curve[str(high)][field]
        return a + (b - a) * (n - low) / (high - low)

    actual = fmean(costs[b][kind]["prompt_tokens"] for b in banks)
    if all("mean_prompt_tokens" in curve[str(w)] for w in (low, high)):
        reference = interpolate("mean_prompt_tokens")
    else:
        reference = fmean(v[kind]["prompt_tokens"] for v in costs.values())
    return interpolate(quantile + "_batch_s") * (actual / reference)


def simulate(model, jobs, slots, alpha_read=None, quantile="p95"):
    """FIFO synchronized completions. A wave releases its slots together.

    The unconstrained pass isolates slot delay. The constrained pass reserves
    whole prompts, settles tenths at the end of each wave, and retains each
    settled charge until 60 s from admission. Stop at the first refusal since
    one lost job already invalidates the workload. Study 3 additionally caps
    the quota wait at the FIFO head. The dense trial waits for pending refunds.
    """
    if slots not in WIDTHS or (alpha_read is not None and alpha_read not in ALPHAS):
        raise ValueError("invalid scheduler inputs")
    costs = model["bank_costs"]
    window = model.get("window_s", 60)
    wait_limit = model.get("quota_wait_s")
    ceiling = model["T_TPM"] * 10 if alpha_read is not None else float("inf")
    discount = 10 - round(10 * alpha_read) if alpha_read is not None else 0
    charges = []
    now = 0.
    metric = dict(user_s=0., refresh_s=0., user_waves=0, refresh_waves=0,
                  peak_reserved_units=0, shed=False)
    for at, group in groupby(jobs, key=lambda j: j["at_s"]):
        queue = list(group)
        kind = queue[0]["kind"]
        if any(j["kind"] != kind for j in queue):
            raise ValueError("mixed release")
        now = max(now, at)
        waves = 0
        wait = 0.
        while queue:
            charges = [(t, fee) for t, fee in charges if t + window > now]
            balance = sum(fee for t, fee in charges)
            banks = []
            fees = []
            reserved = 0
            for j in queue[:slots]:
                b = j["bank"]
                row = costs[b][kind]
                full = row["prompt_tokens"] * 10
                if balance + reserved + full > ceiling:
                    break
                banks.append(b)
                fees.append(full - discount * row["cached_tokens"])
                reserved += full
            if not banks:
                # Archived finite waits can straddle an expiration.
                if wait_limit is not None and charges:
                    expiry = min(t for t, fee in charges) + window
                    if wait + (expiry - now) <= wait_limit:
                        wait += expiry - now
                        now = expiry
                        continue
                metric["shed"] = True
                return metric
            metric["peak_reserved_units"] = max(metric["peak_reserved_units"], balance + reserved)
            charges.extend((now, fee) for fee in fees)
            duration = batch_service(model, kind, banks, quantile)
            now += duration
            del queue[:len(banks)]
            waves += 1
            metric[kind + "_waves"] = max(metric[kind + "_waves"], waves)
            metric[kind + "_s"] = max(metric[kind + "_s"], now - at)
            # Slot wait never consumes the FIFO head's quota timeout.
            wait = duration if queue and len(banks) < slots else 0.
            if wait_limit is not None and wait > wait_limit:
                metric["shed"] = True
                return metric
    return metric


def predict(model, profile, alpha_read, slots, k, *, workload=events, limits=LIMITS):
    """Compute all walls independently, then score their intersection."""
    jobs = workload(profile, k)
    costs = model["bank_costs"]
    block = model["block_size"]
    tokens = sum(costs[b]["prime"]["prompt_tokens"] for b in BANKS[:k])
    blocks = sum(max((costs[b][kind]["prompt_tokens"] + limit + block - 1) // block
                     for kind, limit in limits.items()) for b in BANKS[:k])
    memory_ok = blocks * block <= model["M_pool"]
    # Retention is bounded only over the calibrated warm probes. No TTL extrapolation.
    ret_ok = all(10 * costs[b][z]["cached_tokens"] >= 9 * costs[b][z]["prompt_tokens"]
                 for b in BANKS[:k] for z in KINDS)
    result = dict(profile=profile, alpha_read=alpha_read, slots=slots, k=k,
                  logical_tokens=tokens, projected_blocks=blocks, memory_ok=memory_ok,
                  retention_ok=ret_ok)

    def on_time(m):
        return all(m[z + "_s"] <= model["SLA_s"][z] for z in KINDS)

    for q, prefix in (("p95", ""), ("median", "median_")):
        intrinsic = simulate(model, jobs, slots, None, q)
        joint = simulate(model, jobs, slots, alpha_read, q)
        # Warm completions after either slot or reservation delay miss the SLA.
        queue_ok = on_time(intrinsic) and (joint["shed"] or on_time(joint))
        quota_ok = not joint["shed"]
        values = dict(user_s=intrinsic["user_s"], refresh_s=intrinsic["refresh_s"],
                      user_waves=intrinsic["user_waves"], refresh_waves=intrinsic["refresh_waves"],
                      joint_user_s=None if joint["shed"] else joint["user_s"],
                      joint_refresh_s=None if joint["shed"] else joint["refresh_s"],
                      peak_reserved_units=joint["peak_reserved_units"], shed=joint["shed"],
                      quota_ok=quota_ok, queue_ok=queue_ok,
                      serviceable=memory_ok and ret_ok and quota_ok and queue_ok)
        result.update({prefix + key: value for key, value in values.items()})
    return result


def plan(model, *, workload=events, limits=LIMITS, conditions=CONDITIONS):
    """The first infeasible K limits sustainable capacity, even after a later pass."""
    grid, boundaries = [], []
    for profile, alpha, slots in conditions:
        rows = [predict(model, profile, alpha, slots, k, workload=workload, limits=limits)
                for k in range(1, len(BANKS) + 1)]
        grid.extend(rows)

        def ceiling(flag):
            return next((r["k"] - 1 for r in rows if not r[flag]), len(BANKS))

        boundary = dict(profile=profile, alpha_read=alpha, slots=slots,
                        k_mem=ceiling("memory_ok"), k_ret=ceiling("retention_ok"))
        for prefix in ("", "median_"):
            quota = ceiling(prefix + "quota_ok")
            queue = ceiling(prefix + "queue_ok")
            # Deterministic priority in ties. Failed retention also loses residency.
            walls = {"memory": min(boundary["k_mem"], boundary["k_ret"]),
                     "quota": quota, "queue_sla": queue}
            capacity = min(walls.values())
            tied = [wall for wall, k in walls.items() if k == capacity] if capacity < 14 else []
            if capacity != ceiling(prefix + "serviceable"):
                raise ValueError("inconsistent joint boundary")
            boundary.update({prefix + "k_quota": quota, prefix + "k_queue": queue,
                             prefix + "k_pred": capacity,
                             prefix + "binding": tied[0] if tied else "unconstrained_14",
                             prefix + "tied_walls": "+".join(tied) if len(tied) > 1 else ""})
        boundaries.append(boundary)
    return dict(grid=grid, boundaries=boundaries)
