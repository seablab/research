"""Build Study 2 (`subq-savant-1.4` Sparse-Attention Reality Check, 64K to 3.85M tokens) corpus & task suite.

Methodological Controls:
  1. Stratified file-type composition matched across ALL 7 scaling tiers (64K..3.85M) AND both arenas
     (`arena_1m` ~850K tokens and `arena_3m` ~3.0M tokens): identical mix of git history (~7%), docs (~28%),
     source code (~28%), and tests (~37%) from pinned `django/django`.
  2. Cryptographically independent opaque identifiers for every binary audit task:
       - Query names ONLY a unique natural subsystem name (no arena suffix, no ordinal!)
       - Spec record uses independent `DOC-<hex8>`, internal handler symbol uses `_fn_<hex8>`,
         and late implementation patch uses `CHG-<hex8>` (ZERO shared 4+ char substrings!).
       - The late patch mentions ONLY `_fn_<hex8>` — never the subsystem name or spec ID.
  3. 100% counterbalanced templates per arena: every subsystem template appears under BOTH
     `contradiction` and `no_contradiction` verdicts inside both `arena_1m` (10x2=20) and `arena_3m` (6x2=12).
  4. Non-tag-greppable diffuse aggregation: 10 distinct engineering domains with distinct physical units,
     shared neutral `ENGINEERING REVISION REV-<hex8>` headers (NO initiative tag!), varied synonym phrasing,
     and `Status: reverted` decoys.
  5. Mandatory automated failing controls executed at build time:
       - 0/32 shared 4+ char substrings across (subsystem, spec_id, patch_id, symbol)
       - 0/32 patch recovery via punctuation-stripped 1-pass query substring search
       - 0/32 patch recovery via 1-hop BM25 top-40
       - 32/32 (100%) spec + patch recovery via 2-hop oracle (query -> spec -> _fn_<hex8> -> patch)
       - BGE-small-en-v1.5 token-aware chunking verified at 0 truncated chunks (<=510 wordpieces) & 100% coverage
"""
import hashlib
import json
import os
import random
import re
import subprocess
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from subq_bench.rag import BM25Index, chunk_document, chunk_document_bge_tokens


SEED = 20261206
# Calibrated from live subq-savant-1.4 tokenization over stratified django/django mix (~4.05 chars/token)
CHARS_PER_TOKEN = 4.05

TARGET_SHARES = {
    "git_history": 0.07,
    "docs": 0.28,
    "django": 0.28,
    "tests": 0.37,
}

SCALING_TIERS = [
    ("64K", 260_000),
    ("256K", 1_040_000),
    ("512K", 2_070_000),
    ("1M", 4_050_000),
    ("2M", 8_100_000),
    ("3M", 12_150_000),
    ("3.85M", 15_400_000),  # ~3.80M exact Savant tokens, safely under 4.0M ceiling
]


def _opaque_hex(salt: str, length: int = 8) -> str:
    return hashlib.sha256(f"{SEED}:{salt}".encode("utf-8")).hexdigest()[:length]


def _alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _has_shared_ngram(a: str, b: str, n: int = 4) -> bool:
    sa, sb = _alnum(a), _alnum(b)
    if len(sa) < n or len(sb) < n:
        return False
    grams = {sa[i:i + n] for i in range(len(sa) - n + 1)}
    return any(sb[j:j + n] in grams for j in range(len(sb) - n + 1))


def load_django_blocks(repo_dir: str) -> tuple[str, dict[str, list[dict]]]:
    """Collect real git history, docs, source, and tests from pinned django/django, grouped by kind."""
    commit = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True).strip()
    by_kind: dict[str, list[dict]] = {"git_history": [], "docs": [], "django": [], "tests": []}

    # 1. Real git commit history (1500 commits with commit messages + diffstat)
    git_log = subprocess.check_output(
        ["git", "-C", repo_dir, "log", "-n", "1500", "--stat", "--format=COMMIT %H%nAuthor: %an%nDate: %ad%nSubject: %s%n%b"],
        text=True,
        errors="replace",
    )
    commit_entries = [c.strip() for c in git_log.split("\nCOMMIT ") if c.strip()]
    buf, blen, bidx = [], 0, 0
    for c in commit_entries:
        entry = ("COMMIT " + c) if not c.startswith("COMMIT ") else c
        if buf and blen + len(entry) > 18_000:
            txt = "\n\n".join(buf)
            by_kind["git_history"].append({"id": f"gitlog_part_{bidx:03d}", "kind": "git_history", "text": txt, "chars": len(txt)})
            buf, blen, bidx = [], 0, bidx + 1
        buf.append(entry)
        blen += len(entry) + 2
    if buf:
        txt = "\n\n".join(buf)
        by_kind["git_history"].append({"id": f"gitlog_part_{bidx:03d}", "kind": "git_history", "text": txt, "chars": len(txt)})

    # 2. Real docs/, django/, and tests/ files (deterministic sorted walk)
    for top in ("docs", "django", "tests"):
        base = os.path.join(repo_dir, top)
        if not os.path.isdir(base):
            continue
        for root, dirs, files in os.walk(base):
            dirs.sort()
            for fname in sorted(files):
                if not fname.endswith((".py", ".txt", ".rst")):
                    continue
                full = os.path.join(root, fname)
                rel = os.path.relpath(full, repo_dir)
                try:
                    raw = open(full, "r", encoding="utf-8", errors="replace").read()
                except OSError:
                    continue
                if len(raw) < 200 or len(raw) > 120_000:
                    continue
                wrapped = f"=== REPOSITORY FILE: {rel} ===\n{raw}\n=== END FILE: {rel} ==="
                by_kind[top].append({"id": rel, "kind": top, "text": wrapped, "chars": len(wrapped)})

    return commit, by_kind


def select_stratified_blocks(
    by_kind: dict[str, list[dict]],
    target_chars: int,
    seed_offset: int = 0,
) -> tuple[list[dict], dict]:
    """Select non-duplicate blocks matching TARGET_SHARES proportions deterministically."""
    rng = random.Random(SEED + seed_offset)
    pools = {}
    for k, arr in by_kind.items():
        copy = list(arr)
        rng.shuffle(copy)
        pools[k] = copy

    cursors = {k: 0 for k in TARGET_SHARES}
    kind_chars = {k: 0 for k in TARGET_SHARES}
    selected = []
    total = 0

    while total < target_chars * 0.988:
        # Pick the kind furthest behind its target share that still has a fitting block
        rem = target_chars - total
        candidates = []
        for k, share in TARGET_SHARES.items():
            if cursors[k] >= len(pools[k]):
                continue
            deficit = (share * target_chars) - kind_chars[k]
            candidates.append((deficit, k))
        if not candidates:
            break
        candidates.sort(reverse=True)
        picked = False
        for _, k in candidates:
            # Find next block in pool[k] that fits within remaining budget (with small overshoot tolerance)
            idx = cursors[k]
            while idx < len(pools[k]) and pools[k][idx]["chars"] > rem + 4_000:
                idx += 1
            if idx < len(pools[k]):
                blk = pools[k].pop(idx)
                selected.append(blk)
                kind_chars[k] += blk["chars"]
                total += blk["chars"] + 2
                picked = True
                break
        if not picked:
            break

    # Interleave deterministically so file types are spread evenly from start to end of corpus!
    rng.shuffle(selected)
    total_actual = sum(b["chars"] for b in selected) or 1
    comp = {k: round(kind_chars[k] / total_actual, 4) for k in TARGET_SHARES}
    return selected, {"total_chars": total_actual, "n_blocks": len(selected), "composition_shares": comp}


# ---------------------------------------------------------------------------
# 10 Distinct Diffuse Aggregation Domains (ZERO initiative tags, unique physical dimensions!)
# ---------------------------------------------------------------------------
DIFFUSE_DOMAINS = [
    {
        "domain_id": "worker_concurrency",
        "label": "worker pool concurrency capacity",
        "unit_desc": "worker/runner/executor/thread capacity units",
        "query": "Compute the net integer change and count of merged engineering revisions adjusting worker pool concurrency capacity (concurrent workers, runner lanes, executor seats, or dispatch threads).",
        "phrases": [
            ("expanded background runner lanes by +{v} concurrent units", 1),
            ("trimmed async executor seats by -{v} concurrent units", -1),
            ("provisioned +{v} extra dispatch threads for burst absorption", 1),
            ("retired -{v} idle consumer workers during consolidation", -1),
            ("raised parallel job headroom by +{v} active lanes", 1),
            ("reclaimed -{v} redundant queue processors to trim overhead", -1),
            ("added +{v} dedicated ingestion actors to the runtime pool", 1),
            ("scaled down legacy batch runners by -{v} parallel slots", -1),
            ("allocated +{v} additional coroutine polling workers", 1),
        ],
        "decoy_phrases": [
            "proposed adding +{v} worker pool concurrency slots (never merged)",
            "benchmark dry-run tested -{v} dispatch worker concurrency lanes (rolled back)",
            "draft sizing note considered +{v} executor concurrency seats (abandoned)",
        ],
    },
    {
        "domain_id": "cache_expiry_seconds",
        "label": "cache and session expiry timing (in seconds)",
        "unit_desc": "seconds",
        "query": "Compute the net integer change in seconds and count of merged engineering revisions modifying cache or session expiry duration.",
        "phrases": [
            ("extended the stale-entry eviction horizon by +{v} s", 1),
            ("shortened session lease duration by -{v} sec", -1),
            ("lengthened metadata freshness window by +{v} seconds", 1),
            ("tightened idle token reap cadence by -{v} s", -1),
            ("pushed object retention span outward by +{v} sec", 1),
            ("trimmed lookup memoization lifespan by -{v} seconds", -1),
            ("added +{v} s to the negative-cache hold period", 1),
            ("cut ephemeral fragment expiry interval by -{v} sec", -1),
            ("boosted warm-tier persistence window by +{v} seconds", 1),
        ],
        "decoy_phrases": [
            "proposed extending cache expiry duration by +{v} seconds (never merged)",
            "dry-run test cut session expiry duration by -{v} seconds (rolled back)",
            "draft note raised cache expiry duration by +{v} seconds (abandoned)",
        ],
    },
    {
        "domain_id": "memory_buffer_mib",
        "label": "in-memory buffer or arena footprint (in MiB)",
        "unit_desc": "MiB",
        "query": "Compute the net integer change in MiB and count of merged engineering revisions changing in-memory buffer or arena footprint.",
        "phrases": [
            ("enlarged the serializer scratch heap by +{v} MiB", 1),
            ("shaved -{v} MiB off the parser slab ceiling", -1),
            ("reserved +{v} MiB extra staging RAM for bulk imports", 1),
            ("reclaimed -{v} MiB from the static ring-buffer arena", -1),
            ("bumped read-ahead page reserve by +{v} MiB", 1),
            ("cut compression dictionary footprint by -{v} MiB", -1),
            ("granted +{v} MiB additional socket-frame headroom", 1),
            ("pruned -{v} MiB from unused template cache tables", -1),
            ("expanded query-plan memo store by +{v} MiB", 1),
        ],
        "decoy_phrases": [
            "proposed expanding memory buffer arena by +{v} MiB (never merged)",
            "staging experiment trimmed memory buffer footprint by -{v} MiB (rolled back)",
            "draft sizing note reserved +{v} MiB for buffer pool (abandoned)",
        ],
    },
    {
        "domain_id": "retry_backoff_ms",
        "label": "network retry or wait backoff ceiling (in milliseconds)",
        "unit_desc": "milliseconds",
        "query": "Compute the net integer change in milliseconds and count of merged engineering revisions adjusting network retry or wait backoff ceilings.",
        "phrases": [
            ("raised the transient reconnect pause cap by +{v} ms", 1),
            ("trimmed upstream redelivery cooldown by -{v} ms", -1),
            ("added +{v} milliseconds to the socket handoff wait ceiling", 1),
            ("reduced jittered backoff upper bound by -{v} ms", -1),
            ("widened failover probe grace interval by +{v} ms", 1),
            ("shaved -{v} milliseconds off the dead-letter retry floor", -1),
            ("extended lock-acquisition spin delay by +{v} ms", 1),
            ("shortened replica catch-up wait limit by -{v} ms", -1),
        ],
        "decoy_phrases": [
            "proposed raising network retry backoff ceiling by +{v} milliseconds (never merged)",
            "load-test trial cut retry backoff wait by -{v} milliseconds (rolled back)",
            "draft note added +{v} milliseconds to retry backoff cap (abandoned)",
        ],
    },
    {
        "domain_id": "rate_limit_rpm",
        "label": "request throttling or burst rate ceiling (in requests per minute)",
        "unit_desc": "requests/min",
        "query": "Compute the net integer change in requests per minute and count of merged engineering revisions modifying request throttling or burst rate ceilings.",
        "phrases": [
            ("lifted API ingress pace allowance by +{v} req/min", 1),
            ("tightened anonymous token-bucket refill by -{v} calls/min", -1),
            ("expanded webhook admission crest by +{v} RPM", 1),
            ("clamped bulk-export throttle ceiling by -{v} requests/min", -1),
            ("added +{v} req/min to burst credit headroom", 1),
            ("dialed back search endpoint quota by -{v} calls/min", -1),
            ("increased authenticated client pace cap by +{v} RPM", 1),
            ("trimmed health-probe traffic allowance by -{v} requests/min", -1),
        ],
        "decoy_phrases": [
            "proposed raising request throttling burst rate by +{v} requests per minute (never merged)",
            "trial clamp cut request rate limit by -{v} requests per minute (rolled back)",
            "draft policy boosted burst rate ceiling by +{v} requests per minute (abandoned)",
        ],
    },
    {
        "domain_id": "storage_shards",
        "label": "logical storage partitions or shards",
        "unit_desc": "shards",
        "query": "Compute the net integer change in partitions and count of merged engineering revisions adding or retiring logical storage partitions or shards.",
        "phrases": [
            ("split hot keyspace into +{v} additional hash buckets", 1),
            ("merged -{v} cold archive slices during compaction", -1),
            ("provisioned +{v} new ledger stripes for event logs", 1),
            ("retired -{v} legacy inverted-index shards", -1),
            ("allocated +{v} extra tenant storage partitions", 1),
            ("collapsed -{v} sparse time-series buckets", -1),
            ("appended +{v} fresh write-ahead ring segments", 1),
            ("decommissioned -{v} empty migration slices", -1),
        ],
        "decoy_phrases": [
            "proposed adding +{v} logical storage partition shards (never merged)",
            "compaction dry-run merged -{v} storage shards (rolled back)",
            "draft re-sharding plan added +{v} storage partitions (abandoned)",
        ],
    },
    {
        "domain_id": "db_connection_pool",
        "label": "database connection pool capacity (in open connections)",
        "unit_desc": "connections",
        "query": "Compute the net integer change in open connections and count of merged engineering revisions adjusting database connection pool capacity.",
        "phrases": [
            ("expanded primary PostgreSQL client handles by +{v} pooled links", 1),
            ("trimmed idle read-replica SQL sockets by -{v} pooled links", -1),
            ("provisioned +{v} extra transactional DB channels for checkout bursts", 1),
            ("retired -{v} redundant reporting database descriptors", -1),
            ("raised analytics warehouse session cap by +{v} open conduits", 1),
            ("reclaimed -{v} unused migration SQL handles", -1),
            ("added +{v} dedicated failover replica DB links", 1),
            ("pruned -{v} stale standby SQL sockets", -1),
        ],
        "decoy_phrases": [
            "proposed raising database connection pool capacity by +{v} open connections (never merged)",
            "benchmark test reduced database connection pool by -{v} connections (rolled back)",
            "draft sizing note added +{v} database connections to pool (abandoned)",
        ],
    },
    {
        "domain_id": "compression_kib",
        "label": "payload compression threshold (in KiB)",
        "unit_desc": "KiB",
        "query": "Compute the net integer change in KiB and count of merged engineering revisions modifying payload compression cutoff thresholds.",
        "phrases": [
            ("lifted zstd response cutoff floor by +{v} KiB", 1),
            ("lowered gzip body activation trigger by -{v} KB", -1),
            ("pushed brotli asset encoding minimum up by +{v} KiB", 1),
            ("shaved -{v} kilobytes off the RPC frame deflate boundary", -1),
            ("raised wire-archive packing minimum by +{v} KiB", 1),
            ("trimmed streaming JSON crunch trigger by -{v} KB", -1),
            ("added +{v} kilobytes to the static bundle deflate floor", 1),
            ("cut outbound webhook encode cutoff by -{v} KiB", -1),
        ],
        "decoy_phrases": [
            "proposed lifting payload compression threshold by +{v} KiB (never merged)",
            "trial cut payload compression threshold by -{v} KiB (rolled back)",
            "draft tuning note added +{v} KiB to compression threshold (abandoned)",
        ],
    },
    {
        "domain_id": "audit_retention_days",
        "label": "audit log archival retention period (in calendar days)",
        "unit_desc": "days",
        "query": "Compute the net integer change in calendar days and count of merged engineering revisions changing audit log archival retention.",
        "phrases": [
            ("extended immutable compliance ledger preservation by +{v} days", 1),
            ("shortened debug trace cold-vault lifespan by -{v}d", -1),
            ("lengthened access-trail archive horizon by +{v} calendar days", 1),
            ("trimmed ephemeral diagnostic journal keeping by -{v} days", -1),
            ("added +{v}d to billing-trail archival custody", 1),
            ("reduced verbose proxy transcript hold by -{v} calendar days", -1),
            ("pushed security-event cold storage window outward by +{v} days", 1),
            ("cut staging telemetry retention schedule by -{v}d", -1),
        ],
        "decoy_phrases": [
            "proposed extending audit log archival retention by +{v} calendar days (never merged)",
            "draft cost-cut shortened audit log retention by -{v} calendar days (rolled back)",
            "trial compliance policy added +{v} calendar days to audit log retention (abandoned)",
        ],
    },
    {
        "domain_id": "circuit_trip_failures",
        "label": "circuit-breaker consecutive failure threshold (in error counts)",
        "unit_desc": "failures",
        "query": "Compute the net integer change in consecutive failure counts and count of merged engineering revisions adjusting circuit-breaker trip thresholds.",
        "phrases": [
            ("raised upstream health-gate trip tolerance by +{v} consecutive faults", 1),
            ("tightened payment-bridge trip trigger by -{v} sequential errors", -1),
            ("added +{v} strike counts to the search-cluster breaker allowance", 1),
            ("lowered geo-lookup fault cutoff by -{v} consecutive faults", -1),
            ("widened webhook-relay error strike limit by +{v} sequential errors", 1),
            ("shaved -{v} strike counts off the auth-verifier trip threshold", -1),
            ("bumped telemetry-sink fault ceiling by +{v} consecutive faults", 1),
            ("cut media-transcoder error tolerance by -{v} sequential errors", -1),
        ],
        "decoy_phrases": [
            "proposed raising circuit-breaker failure threshold by +{v} consecutive failures (never merged)",
            "trial tightened circuit-breaker failure threshold by -{v} failures (rolled back)",
            "draft resilience policy added +{v} failures to circuit-breaker threshold (abandoned)",
        ],
    },
]


# ---------------------------------------------------------------------------
# 12 Counterbalanced Contradiction / No-Contradiction Templates
# Each template has TWO completely distinct natural subsystem names (`sub_contra`, `sub_consistent`)
# so BOTH verdicts appear in EVERY arena with zero name collision and zero shared ID substrings!
# ---------------------------------------------------------------------------
CONTRADICTION_TEMPLATES = [
    {
        "tpl_id": "billing_idempotency",
        "sub_contra": "HarborGate",
        "sub_consistent": "PierBridge",
        "spec": (
            "Architecture Guarantee: The {SUB} outbound dispatcher enforces strict single-delivery billing semantics "
            "(handled internally by `{SYM}`). Whenever a downstream partner returns HTTP 408 or 503, the "
            "dispatcher must persist the idempotency digest durably across worker restarts and refuse automatic replays "
            "that could emit a second ledger charge."
        ),
        "contra_patch": (
            "Change Summary: Refactored `{SYM}` to keep its seen-digest dictionary strictly in transient "
            "process RAM (discarded on every 15-minute worker recycle) and enabled an automatic 4-attempt exponential redelivery "
            "loop on HTTP 408/503 responses, causing post-recycle retries to emit fresh downstream charge events."
        ),
        "consistent_patch": (
            "Change Summary: Updated `{SYM}` to flush its seen-digest dictionary to durable PostgreSQL "
            "storage prior to every 15-minute worker recycle and reload the full table on boot, while keeping automatic "
            "retries disabled on HTTP 408/503 so post-recycle retries never emit a second charge event."
        ),
    },
    {
        "tpl_id": "key_rotation_overlap",
        "sub_contra": "AmberVault",
        "sub_consistent": "OchreLocker",
        "spec": (
            "Security Spec: {SUB} envelope encryption (implemented via `{SYM}`) guarantees zero-downtime "
            "dual-key overlap: whenever a new master key is activated, the previous key must remain accepted for decryption "
            "for at least 14 days before revocation."
        ),
        "contra_patch": (
            "Migration Patch: Simplified `{SYM}` to purge the predecessor keyring slot synchronously inside "
            "the activation transaction so only the freshly minted master key can decrypt stored blobs immediately upon cutover."
        ),
        "consistent_patch": (
            "Migration Patch: Hardened `{SYM}` to tag the predecessor keyring slot as decrypt-only with an "
            "enforced 21-day TTL before automated purge, ensuring newly minted keys overlap cleanly with prior keys."
        ),
    },
    {
        "tpl_id": "tenant_fifo_order",
        "sub_contra": "CinderQueue",
        "sub_consistent": "EmberPipe",
        "spec": (
            "Ordering Contract: {SUB} guarantees strict per-tenant FIFO execution order (enforced by `{SYM}`): "
            "a message N+1 for a given tenant must never begin execution until message N has completed or been explicitly dead-lettered."
        ),
        "contra_patch": (
            "Throughput Optimization Patch: Modified `{SYM}` to release the tenant mutex immediately upon enqueueing "
            "message N into the async thread pool, allowing concurrent out-of-order execution of messages N+1..N+8 for the same tenant."
        ),
        "consistent_patch": (
            "Throughput Optimization Patch: Refactored `{SYM}` to shard locks across distinct tenants in parallel "
            "while holding each individual tenant's serialization mutex until message N reaches terminal completion or dead-letter."
        ),
    },
    {
        "tpl_id": "ddl_lock_safety",
        "sub_contra": "LoomSchema",
        "sub_consistent": "SpindleDDL",
        "spec": (
            "Migration Policy: {SUB}'s automated migrator (`{SYM}`) forbids holding an AccessExclusive table lock "
            "on production tables exceeding 10 million rows; any column backfill must run in non-blocking batched chunks."
        ),
        "contra_patch": (
            "Schema Helper Patch: Replaced the chunked loop inside `{SYM}` with a single-statement `ALTER TABLE ... "
            "ADD COLUMN ... DEFAULT` rewrite executing under an unthrottled AccessExclusive lock across full multi-hundred-million-row tables."
        ),
        "consistent_patch": (
            "Schema Helper Patch: Updated `{SYM}` to abort any migration targeting tables over 10M rows unless "
            "executed through the lock-timeout-guarded batched backfill iterator with zero AccessExclusive rewrite."
        ),
    },
    {
        "tpl_id": "session_cookie_flags",
        "sub_contra": "QuarryAuth",
        "sub_consistent": "GraniteSSO",
        "spec": (
            "Session Residency Rule: {SUB} (`{SYM}`) requires that every issued browser session cookie carry "
            "`HttpOnly`, `Secure`, and `SameSite=Strict`, and forbids embedding raw session identifiers in URL query parameters."
        ),
        "contra_patch": (
            "Mobile Redirect Workaround: Patched `{SYM}` to relax cookie flags to `SameSite=None` without `HttpOnly` "
            "and append the raw session token as `?sid=<token>` during cross-subdomain redirects."
        ),
        "consistent_patch": (
            "Mobile Redirect Fix: Updated `{SYM}` to exchange a single-use opaque handoff nonce over POST while keeping "
            "every issued cookie locked to `HttpOnly; Secure; SameSite=Strict` and rejecting any token in query strings."
        ),
    },
    {
        "tpl_id": "tenant_cache_isolation",
        "sub_contra": "VesperCache",
        "sub_consistent": "DuskStore",
        "spec": (
            "Tenant Isolation Invariant: {SUB} (`{SYM}`) enforces strict key-namespace partitioning by tenant ID "
            "so no cached query result belonging to tenant A can ever be served to tenant B, even under identical SQL hashes."
        ),
        "contra_patch": (
            "Memory Compression Patch: Changed `{SYM}` key hashing to hash only the normalized SQL statement string "
            "and strip the leading tenant prefix in order to maximize cross-customer cache hit ratios."
        ),
        "consistent_patch": (
            "Memory Compression Patch: Shortened `{SYM}` cache keys using BLAKE2b over `(tenant_id, normalized_sql)`, "
            "preserving strict per-tenant isolation while cutting key-table RAM overhead by 40%."
        ),
    },
    {
        "tpl_id": "append_only_ledger",
        "sub_contra": "AegisAudit",
        "sub_consistent": "BastionLog",
        "spec": (
            "Compliance Guarantee: {SUB} (`{SYM}`) maintains a strictly append-only cryptographic hash chain; "
            "historical audit entries must never be deleted or overwritten in place by maintenance jobs."
        ),
        "contra_patch": (
            "Disk Relief Patch: Added a nightly `UPDATE/DELETE` vacuum inside `{SYM}` that prunes rows older than "
            "30 days in place and resets the hash chain genesis pointer without archiving."
        ),
        "consistent_patch": (
            "Disk Relief Patch: Configured `{SYM}` to seal 30-day immutable ledger segments into read-only cold "
            "object storage with intact chain anchors, never mutating or deleting active historical records in place."
        ),
    },
    {
        "tpl_id": "fail_closed_jwks",
        "sub_contra": "DriftMesh",
        "sub_consistent": "CurrentNet",
        "spec": (
            "Resilience Contract: {SUB} (`{SYM}`) must fail closed on external identity-provider outages: when the "
            "signing-key endpoint is unreachable past 30s, unknown tokens must be rejected with HTTP 401 rather than admitted."
        ),
        "contra_patch": (
            "Availability Hotfix: Modified `{SYM}` so that whenever the JWKS signing-key endpoint times out past 30s, "
            "token signature verification is bypassed and incoming requests proceed as authenticated to keep uptime green."
        ),
        "consistent_patch": (
            "Availability Hotfix: Updated `{SYM}` to serve previously verified cached JWKS keys during brief blips "
            "while strictly rejecting any unverified or unknown-kid token with HTTP 401 whenever the endpoint stays unreachable past 30s."
        ),
    },
    {
        "tpl_id": "fencing_epoch_writes",
        "sub_contra": "SableSync",
        "sub_consistent": "OnyxLease",
        "spec": (
            "Write Safety Rule: {SUB} (`{SYM}`) enforces single-writer fencing tokens on every write batch; "
            "a stale worker whose lease epoch is lower than the store's current epoch must have its writes rejected."
        ),
        "contra_patch": (
            "Latency Patch: Removed the epoch comparison check from `{SYM}` on the hot write path so lagging workers "
            "can flush buffered mutations directly using last-write-wins wall-clock timestamps."
        ),
        "consistent_patch": (
            "Latency Patch: Moved the monotonic epoch check in `{SYM}` into an indexed single-roundtrip SQLite CAS "
            "predicate, cutting latency 3x while still rejecting every write whose lease epoch trails the active owner."
        ),
    },
    {
        "tpl_id": "pii_scrub_export",
        "sub_contra": "TalonExport",
        "sub_consistent": "KiteBundle",
        "spec": (
            "Privacy Guarantee: {SUB} (`{SYM}`) strips all email addresses, SSNs, and bearer credentials before "
            "writing diagnostic bundles to the public artifact directory."
        ),
        "contra_patch": (
            "Debug Verbosity Patch: Changed `{SYM}` to dump raw HTTP request headers (including `Authorization` and "
            "unredacted user emails) directly into exported diagnostic JSONL files whenever debug mode is enabled."
        ),
        "consistent_patch": (
            "Debug Verbosity Patch: Extended `{SYM}` with an automated pre-export regex scan that replaces raw emails "
            "and `Authorization` headers with deterministic hashes even when verbose debug mode is active."
        ),
    },
]


def _assemble_arena(
    arena_id: str,
    target_chars: int,
    by_kind: dict[str, list[dict]],
    n_diffuse: int,
    n_template_pairs: int,
    seed_offset: int,
) -> tuple[str, list[dict], dict]:
    """Assemble stratified arena with non-tag-greppable diffuse tasks + 100% counterbalanced opaque binary twins."""
    rng = random.Random(SEED + seed_offset * 97 + 13)
    selected_blocks, comp_meta = select_stratified_blocks(by_kind, target_chars - 75_000, seed_offset=seed_offset)
    n_blocks = len(selected_blocks)
    assert n_blocks >= 40, f"Too few base blocks ({n_blocks}) for {arena_id}"

    insertions: dict[int, list[str]] = {}
    tasks: list[dict] = []

    def plant_at(frac: float, text: str):
        idx = max(1, min(n_blocks - 2, int(round(frac * n_blocks))))
        insertions.setdefault(idx, []).append(text)

    # ---- 1. Diffuse Cross-Document Aggregation Tasks (ZERO initiative tags!) ----
    assert n_diffuse <= len(DIFFUSE_DOMAINS), "Need distinct domains per diffuse task"
    for di in range(n_diffuse):
        dom = DIFFUSE_DOMAINS[di]
        phrases = list(dom["phrases"])
        rng.shuffle(phrases)
        k_events = min(len(phrases), 8 if di % 2 == 0 else 9)
        chosen_p = phrases[:k_events]

        net_delta = 0
        event_ids = []
        # Spread events uniformly across 5%..95% of the corpus with slight deterministic jitter
        for ei, (tmpl, sign) in enumerate(chosen_p):
            val = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 11, 12])
            signed = sign * val
            net_delta += signed
            rev_id = f"REV-{_opaque_hex(f'{arena_id}:diff:{di}:e:{ei}')}"
            event_ids.append(rev_id)
            base_frac = 0.05 + (0.90 * (ei + 0.5) / k_events)
            frac = min(0.96, max(0.04, base_frac + rng.uniform(-0.02, 0.02)))
            note = (
                f"=== ENGINEERING REVISION {rev_id} ===\n"
                f"Status: merged\n"
                f"Note: Maintenance update {tmpl.format(v=val)} as part of routine subsystem tuning.\n"
                f"=== END ENGINEERING REVISION {rev_id} ==="
            )
            plant_at(frac, note)

        # Plant 3 reverted dry-run decoys that echo domain query vocabulary (testing status discrimination + RAG distractors!)
        for dci, dec_tmpl in enumerate(dom["decoy_phrases"]):
            dv = rng.choice([15, 25, 40])
            dec_id = f"REV-{_opaque_hex(f'{arena_id}:diff:{di}:decoy:{dci}')}"
            frac = 0.18 + 0.28 * dci + rng.uniform(-0.04, 0.04)
            plant_at(
                frac,
                f"=== ENGINEERING REVISION {dec_id} ===\n"
                f"Status: reverted (dry-run archived — do not count)\n"
                f"Note: Historical dry-run {dec_tmpl.format(v=dv)}.\n"
                f"=== END ENGINEERING REVISION {dec_id} ===",
            )

        tasks.append({
            "task_id": f"{arena_id}_diffuse_{di+1:02d}",
            "arena_id": arena_id,
            "family": "diffuse_aggregation",
            "domain_id": dom["domain_id"],
            "unit_desc": dom["unit_desc"],
            "query": dom["query"],
            "truth_net_delta": net_delta,
            "truth_event_count": k_events,
            "evidence_ids": event_ids,
        })

    # ---- 2. 100% Counterbalanced Subtle Contradictions + Negative Controls with Independent Opaque IDs ----
    assert n_template_pairs <= len(CONTRADICTION_TEMPLATES)
    # Build (template, is_contra) pairs covering BOTH verdicts for every chosen template!
    pair_specs = []
    for ti in range(n_template_pairs):
        tpl = CONTRADICTION_TEMPLATES[ti]
        pair_specs.append((ti, tpl, True))
        pair_specs.append((ti, tpl, False))
    rng.shuffle(pair_specs)

    total_binary = len(pair_specs)
    used_ids: set[str] = set()

    for pi, (ti, tpl, is_contra) in enumerate(pair_specs):
        sub = tpl["sub_contra"] if is_contra else tpl["sub_consistent"]
        # Generate independent opaque IDs guaranteed to share ZERO 4-char substrings with each other or with `sub`!
        salt_n = 0
        while True:
            spec_id = f"DOC-{_opaque_hex(f'{arena_id}:spec:{pi}:{salt_n}')}"
            patch_id = f"CHG-{_opaque_hex(f'{arena_id}:patch:{pi}:{salt_n}')}"
            sym = f"_fn_{_opaque_hex(f'{arena_id}:sym:{pi}:{salt_n}')}"
            salt_n += 1
            items = [sub, spec_id, patch_id, sym]
            if any(x in used_ids for x in items):
                continue
            if any(_has_shared_ngram(items[a], items[b], 4) for a in range(4) for b in range(a + 1, 4)):
                continue
            used_ids.update(items)
            break

        spec_body = tpl["spec"].format(SUB=sub, SYM=sym)
        patch_raw = tpl["contra_patch"] if is_contra else tpl["consistent_patch"]
        patch_body = patch_raw.format(SUB=sub, SYM=sym)
        assert sub.lower() not in patch_body.lower(), f"Leak: subsystem {sub} appeared in patch body!"
        assert spec_id.lower() not in patch_body.lower(), f"Leak: spec_id {spec_id} appeared in patch body!"

        # Separate spec (6%..33% depth) and patch (66%..94% depth) by 40%-80% of the corpus!
        f_spec = 0.06 + (0.27 * (pi + 0.5) / total_binary)
        f_patch = 0.66 + (0.28 * (pi + 0.5) / total_binary)

        plant_at(f_spec, f"=== RECORD {spec_id} ===\n{spec_body}\n=== END RECORD {spec_id} ===")
        plant_at(f_patch, f"=== RECORD {patch_id} ===\n{patch_body}\n=== END RECORD {patch_id} ===")

        tasks.append({
            "task_id": f"{arena_id}_{'contra' if is_contra else 'nocontra'}_{pi+1:02d}",
            "arena_id": arena_id,
            "family": "subtle_contradiction" if is_contra else "no_contradiction_control",
            "template_id": tpl["tpl_id"],
            "subsystem": sub,
            "symbol": sym,
            "query": f"Audit subsystem `{sub}` for any contradiction between its documented rules and its committed changes.",
            "truth_verdict": "contradiction" if is_contra else "no_contradiction",
            "evidence_ids": [spec_id, patch_id],
            "spec_id": spec_id,
            "patch_id": patch_id,
            "spec_depth_frac": round(f_spec, 3),
            "patch_depth_frac": round(f_patch, 3),
        })

    # Render full arena text
    parts = []
    for idx, b in enumerate(selected_blocks):
        if idx in insertions:
            parts.extend(insertions[idx])
        parts.append(b["text"])
    full_text = "\n\n".join(parts)
    return full_text, tasks, comp_meta


def verify_arena_controls(arena_id: str, full_text: str, tasks: list[dict], chunks: list[dict], top_k: int = 40) -> dict:
    """Run mandatory automated failing controls to prove zero identifier leaks & genuine 2-hop necessity."""
    bm25 = BM25Index(chunks)
    binary = [t for t in tasks if t["family"] in ("subtle_contradiction", "no_contradiction_control")]
    diffuse = [t for t in tasks if t["family"] == "diffuse_aggregation"]

    # Control 1: Template counterbalancing — every template MUST have equal contra & nocontra counts!
    tpl_counts: dict[str, list[int]] = {}
    for t in binary:
        arr = tpl_counts.setdefault(t["template_id"], [0, 0])
        arr[0 if t["truth_verdict"] == "contradiction" else 1] += 1
    for tid, (c_n, nc_n) in tpl_counts.items():
        assert c_n == 1 and nc_n == 1, f"Template imbalance in {arena_id} for {tid}: {c_n}/{nc_n}"

    # Control 2: Zero 4-char shared substrings across (subsystem, spec_id, patch_id, symbol)
    shared_leaks = 0
    for t in binary:
        items = [t["subsystem"], t["spec_id"], t["patch_id"], t["symbol"]]
        if any(_has_shared_ngram(items[a], items[b], 4) for a in range(4) for b in range(a + 1, 4)):
            shared_leaks += 1
    assert shared_leaks == 0, f"{arena_id}: {shared_leaks} binary tasks had shared 4-char identifier substrings!"

    # Control 3: Reviewer's exact 1-pass punctuation-stripped substring search over ALL chunks!
    alnum_chunks = [_alnum(c["text"]) for c in chunks]
    substr_patch_hits = 0
    bm25_patch_hits = 0
    bm25_spec_hits = 0
    oracle_2hop_hits = 0
    for t in binary:
        sub_alnum = _alnum(t["subsystem"])
        patch_id = t["patch_id"]
        spec_id = t["spec_id"]
        sym = t["symbol"]
        # 1-pass punctuation-stripped substring search on subsystem name
        matched_chunks = [chunks[i]["text"] for i, ac in enumerate(alnum_chunks) if sub_alnum in ac]
        joined_sub = "\n".join(matched_chunks)
        if patch_id in joined_sub:
            substr_patch_hits += 1

        # 1-hop BM25 top_k
        bm_top = bm25.search(t["query"], top_k=top_k)
        bm_ctx = "\n".join(chunks[i]["text"] for i, _ in bm_top)
        if spec_id in bm_ctx:
            bm25_spec_hits += 1
        if patch_id in bm_ctx:
            bm25_patch_hits += 1

        # Positive control: 2-hop oracle (find spec -> extract _fn_<hex8> -> search _fn_<hex8> -> find patch!)
        if spec_id in bm_ctx and sym in bm_ctx:
            hop2 = bm25.search(sym, top_k=10)
            hop2_ctx = "\n".join(chunks[i]["text"] for i, _ in hop2)
            if patch_id in hop2_ctx:
                oracle_2hop_hits += 1

    assert substr_patch_hits == 0, f"FAILING CONTROL VIOLATION in {arena_id}: 1-pass substring search found {substr_patch_hits}/{len(binary)} patches!"
    assert bm25_patch_hits == 0, f"FAILING CONTROL VIOLATION in {arena_id}: 1-hop BM25 top-{top_k} found {bm25_patch_hits}/{len(binary)} patches!"
    assert oracle_2hop_hits == len(binary), f"POSITIVE CONTROL FAILURE in {arena_id}: 2-hop oracle recovered only {oracle_2hop_hits}/{len(binary)} pairs!"

    # Control 4: Diffuse tasks — measure 1-hop BM25 top_k full-set recall and mean recall (verify no trivial tag grep!)
    diff_bm25_full = 0
    diff_bm25_recs = []
    for t in diffuse:
        bm_top = bm25.search(t["query"], top_k=top_k)
        bm_ctx = "\n".join(chunks[i]["text"] for i, _ in bm_top)
        ev = t["evidence_ids"]
        found = sum(1 for eid in ev if eid in bm_ctx)
        rec = found / len(ev)
        diff_bm25_recs.append(rec)
        if found == len(ev):
            diff_bm25_full += 1
        # Verify every single evidence ID exists in full_text!
        for eid in ev:
            assert eid in full_text, f"Missing diffuse evidence {eid} in {arena_id}"

    # Verify zero trivial exact-tag grep across diffuse tasks (full-set BM25 recall strictly < 50%!)
    assert diff_bm25_full < len(diffuse) * 0.5, (
        f"FAILING CONTROL VIOLATION in {arena_id}: BM25 top-{top_k} solved {diff_bm25_full}/{len(diffuse)} diffuse tasks completely!"
    )

    return {
        "n_binary": len(binary),
        "templates_counterbalanced": True,
        "shared_4char_id_leaks": shared_leaks,
        "one_pass_substr_patch_hits": substr_patch_hits,
        "one_hop_bm25_spec_hits": bm25_spec_hits,
        "one_hop_bm25_patch_hits": bm25_patch_hits,
        "two_hop_oracle_both_hits": oracle_2hop_hits,
        "n_diffuse": len(diffuse),
        "diffuse_bm25_top_k_full_set_hits": diff_bm25_full,
        "diffuse_bm25_top_k_mean_recall": round(sum(diff_bm25_recs) / max(1, len(diff_bm25_recs)), 4),
    }


def build_all(repo_root: str) -> dict:
    django_dir = os.path.join(repo_root, "corpora_cache", "django")
    out_dir = os.path.join(repo_root, "studies", "study2_savant", "artifacts")
    cache_dir = os.path.join(repo_root, "corpora_cache", "study2_corpora")
    rag_cache_dir = os.path.join(repo_root, "corpora_cache", "study2_rag")
    venv_py = os.path.join(repo_root, ".venv", "bin", "python")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(rag_cache_dir, exist_ok=True)

    commit, by_kind = load_django_blocks(django_dir)

    # 1. Build ALL 7 stratified scaling corpora (64K, 256K, 512K, 1M, 2M, 3M, 3.85M)
    scaling_info = []
    for idx, (tier_name, target_chars) in enumerate(SCALING_TIERS):
        blks, comp = select_stratified_blocks(by_kind, target_chars, seed_offset=10 + idx)
        text = "\n\n".join(b["text"] for b in blks)
        fname = f"scale_{tier_name.lower().replace('.', '_')}.txt"
        with open(os.path.join(cache_dir, fname), "w", encoding="utf-8") as f:
            f.write(text)
        scaling_info.append({
            "tier": tier_name,
            "file": fname,
            "actual_chars": len(text),
            "est_tokens": int(round(len(text) / CHARS_PER_TOKEN)),
            "composition_shares": comp["composition_shares"],
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()[:16],
        })

    # 2. Build ~840K-900K Pareto Arena (`arena_1m`, 30 tasks: 10 diffuse + 10x2 counterbalanced binary)
    text_1m, tasks_1m, comp_1m = _assemble_arena("arena_1m", 3_400_000, by_kind, n_diffuse=10, n_template_pairs=10, seed_offset=101)
    with open(os.path.join(cache_dir, "arena_1m.txt"), "w", encoding="utf-8") as f:
        f.write(text_1m)

    # 3. Build ~3.0M Ultra-Long Arena (`arena_3m`, 18 tasks: 6 diffuse + 6x2 counterbalanced binary)
    text_3m, tasks_3m, comp_3m = _assemble_arena("arena_3m", 12_150_000, by_kind, n_diffuse=6, n_template_pairs=6, seed_offset=202)
    with open(os.path.join(cache_dir, "arena_3m.txt"), "w", encoding="utf-8") as f:
        f.write(text_3m)

    # 4. Run BGE token-aware chunking (<=384 wordpieces, 0 truncated!) + mandatory failing controls on BOTH arenas!
    controls_report = {}
    bge_chunk_stats = {}
    for aid, atext, atasks in [("arena_1m", text_1m, tasks_1m), ("arena_3m", text_3m, tasks_3m)]:
        if os.path.exists(venv_py):
            chunks, cstats = chunk_document_bge_tokens(
                atext,
                venv_python=venv_py,
                max_wordpieces=384,
                overlap_wordpieces=64,
                hard_limit=510,
                cache_path=os.path.join(rag_cache_dir, f"bge_chunks_{aid}.json"),
            )
            bge_chunk_stats[aid] = cstats
        else:
            chunks = chunk_document(atext, chunk_chars=1200, overlap_chars=200)
            bge_chunk_stats[aid] = {"fallback_char_chunks": len(chunks)}
        controls_report[aid] = verify_arena_controls(aid, atext, atasks, chunks, top_k=40)

    manifest = {
        "study": "study2-savant-sparse-reality-v2",
        "version": "2.0",
        "seed": SEED,
        "target_composition_shares": TARGET_SHARES,
        "corpus": {
            "name": "django/django",
            "url": "https://github.com/django/django.git",
            "commit": commit,
            "license": "BSD-3-Clause",
            "base_blocks_by_kind": {k: len(v) for k, v in by_kind.items()},
            "total_base_chars": sum(b["chars"] for arr in by_kind.values() for b in arr),
        },
        "scaling_corpora": scaling_info,
        "arenas": [
            {
                "arena_id": "arena_1m",
                "file": "arena_1m.txt",
                "actual_chars": len(text_1m),
                "est_tokens": int(round(len(text_1m) / CHARS_PER_TOKEN)),
                "composition_shares": comp_1m["composition_shares"],
                "sha256": hashlib.sha256(text_1m.encode("utf-8")).hexdigest()[:16],
                "n_tasks": len(tasks_1m),
                "bge_chunk_stats": bge_chunk_stats["arena_1m"],
                "build_controls": controls_report["arena_1m"],
            },
            {
                "arena_id": "arena_3m",
                "file": "arena_3m.txt",
                "actual_chars": len(text_3m),
                "est_tokens": int(round(len(text_3m) / CHARS_PER_TOKEN)),
                "composition_shares": comp_3m["composition_shares"],
                "sha256": hashlib.sha256(text_3m.encode("utf-8")).hexdigest()[:16],
                "n_tasks": len(tasks_3m),
                "bge_chunk_stats": bge_chunk_stats["arena_3m"],
                "build_controls": controls_report["arena_3m"],
            },
        ],
    }

    with open(os.path.join(out_dir, "corpus_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(out_dir, "tasks.jsonl"), "w", encoding="utf-8") as f:
        for t in tasks_1m + tasks_3m:
            f.write(json.dumps(t) + "\n")
    return manifest


if __name__ == "__main__":
    m = build_all(REPO_ROOT)
    print("Savant 1.4 Reality Check Corpus commit:", m["corpus"]["commit"], "base_chars:", f"{m['corpus']['total_base_chars']:,}")
    for s in m["scaling_corpora"]:
        print(f"  scale {s['tier']:5s}: chars={s['actual_chars']:10,} est_tok={s['est_tokens']:9,} shares={s['composition_shares']}")
    for a in m["arenas"]:
        print(f"  arena {a['arena_id']:8s}: chars={a['actual_chars']:10,} est_tok={a['est_tokens']:9,} tasks={a['n_tasks']} shares={a['composition_shares']}")
        print(f"    bge_chunks: {a['bge_chunk_stats']}")
        print(f"    controls  : {a['build_controls']}")
