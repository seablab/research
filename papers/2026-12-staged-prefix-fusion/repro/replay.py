#!/usr/bin/env python3
"""Self-contained live replay & dry-run runner for Staged Prefix Fusion (`SPxF`, Gate D).

Loads the bundled pinned 19-bank, 2,752,693-token IETF RFC + Errata corpus directly from
`data/gate_d_rfc_corpus.tar.gz` (or `--corpus-dir` / `SPXF_RFC_CORPUS_DIR`) and executes
the verbatim `gate_d` 5-stage SPxF cascade (`Unified_SPxF_5Stage`, `Unstaged_AlwaysWarm_SPxF`)
and/or `Python_Search_Terra` baseline against any OpenAI-compatible Chat Completions endpoint
(OpenRouter, OpenAI, or a local `vLLM`/`SGLang` server). Zero third-party dependencies.

Examples:
    # Zero-cost dry run ($0.00): verifies the 19-bank RFC corpus, builds the Stage 1 index,
    # and runs Stage 1 discovery on representative L/S/A queries from U01..U36:
    python3 -B replay.py --dry-run

    # Live smoke test of Unified 5-Stage SPxF on localized + catalog queries (no 19-bank prime
    # needed for U01/U02/U19 unless escalated, hard-capped at $0.50):
    OPENROUTER_API_KEY=... python3 -B replay.py \
        --base-url https://openrouter.ai/api/v1 \
        --api-key-env OPENROUTER_API_KEY \
        --model openai/gpt-6.1-terra \
        --systems Unified_SPxF_5Stage \
        --queries U01 U02 U19 \
        --max-usd 0.50 --out live_smoke.json

    # Compare Unified_SPxF_5Stage vs Python_Search_Terra (macOS sandbox required for search):
    OPENROUTER_API_KEY=... python3 -B replay.py \
        --base-url https://openrouter.ai/api/v1 \
        --api-key-env OPENROUTER_API_KEY \
        --model openai/gpt-6.1-terra \
        --systems Unified_SPxF_5Stage Python_Search_Terra \
        --queries U01 U05 U04 \
        --max-usd 5.00 --out live_compare.json
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
GATE_D_DIR = HERE / "gate_d"
if str(GATE_D_DIR) not in sys.path:
    sys.path.insert(0, str(GATE_D_DIR))

from benchmark_gate_d import build_shuffled_workload, grade_stratum_l, grade_stratum_s  # noqa: E402
from corpus_gate_d import PinnedRFCEstate  # noqa: E402
from search_agent import run_python_search_query  # noqa: E402
from spxf_cascade import (  # noqa: E402
    DeterministicCatalogIndex,
    ResidentWorkspaceState,
    run_direct_stage4_only_query,
    run_unified_spxf_query,
)


def _post_chat_completion(
    base_url: str,
    api_key: str,
    body: dict,
    timeout_s: float = 240.0,
) -> tuple[int, dict]:
    """Send a non-streaming OpenAI-compatible Chat Completions POST request via stdlib urllib."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = dict(body)
    payload["stream"] = False
    payload.pop("stream_options", None)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


class LiveReplayJournal:
    """Thread-safe OpenAI-compatible dispatch adapter with hard Decimal spend cap."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model_override: str | None,
        max_usd: Decimal,
        price_in_per_m: Decimal,
        price_cached_per_m: Decimal,
        price_out_per_m: Decimal,
        disable_reasoning_param: bool = False,
        max_retries: int = 2,
    ):
        self.base_url = base_url
        self.api_key = api_key
        self.model_override = model_override
        self.max_usd = max_usd
        self.price_in_per_m = price_in_per_m
        self.price_cached_per_m = price_cached_per_m
        self.price_out_per_m = price_out_per_m
        self.disable_reasoning_param = disable_reasoning_param
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self.spent_usd = Decimal("0")
        self.records: list[dict] = []

    def _estimate_cost(self, usage: dict) -> tuple[Decimal, str]:
        if "cost" in usage and usage["cost"] is not None:
            return Decimal(str(usage["cost"])), "metered"
        p_tok = int(usage.get("prompt_tokens") or 0)
        details = usage.get("prompt_tokens_details") or {}
        c_tok = int(details.get("cached_tokens") or usage.get("cached_tokens") or 0)
        o_tok = int(usage.get("completion_tokens") or 0)
        uncached = max(0, p_tok - c_tok)
        est = (
            Decimal(uncached) * self.price_in_per_m
            + Decimal(c_tok) * self.price_cached_per_m
            + Decimal(o_tok) * self.price_out_per_m
        ) / Decimal("1000000")
        return est, "estimated"

    def dispatch(
        self,
        *,
        group: str,
        tag: str,
        role: str,
        body: dict,
        validator_fn,
        approx_input_tokens: int | None = None,
    ) -> tuple[dict, object]:
        req_body = dict(body)
        if self.model_override:
            req_body["model"] = self.model_override
        if self.disable_reasoning_param:
            req_body.pop("reasoning", None)

        est_reserve = (
            Decimal(approx_input_tokens or 2000) * self.price_in_per_m / Decimal("1000000")
            + Decimal(int(req_body.get("max_tokens") or 2048)) * self.price_out_per_m / Decimal("1000000")
        )

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 2):
            with self._lock:
                if self.spent_usd >= self.max_usd:
                    raise RuntimeError(
                        f"Budget cap reached (${self.spent_usd:.6f} >= ${self.max_usd}) before {group}/{tag}"
                    )
            t0 = time.monotonic()
            try:
                http_status, resp = _post_chat_completion(self.base_url, self.api_key, req_body)
                wall_s = round(time.monotonic() - t0, 4)
                choice = (resp.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                usage_raw = resp.get("usage") or {}
                details = usage_raw.get("prompt_tokens_details") or {}
                comp_details = usage_raw.get("completion_tokens_details") or {}
                usd, cost_source = self._estimate_cost(usage_raw)

                rec = {
                    "group": group,
                    "tag": tag,
                    "role": role,
                    "model": req_body["model"],
                    "attempt": attempt,
                    "http_status": http_status,
                    "wall_s": wall_s,
                    "message": msg,
                    "usage": {
                        "prompt_tokens": int(usage_raw.get("prompt_tokens") or 0),
                        "cached_tokens": int(details.get("cached_tokens") or usage_raw.get("cached_tokens") or 0),
                        "cache_write_tokens": int(details.get("cache_write_tokens") or 0),
                        "completion_tokens": int(usage_raw.get("completion_tokens") or 0),
                        "reasoning_tokens": int(comp_details.get("reasoning_tokens") or 0),
                        "metered_usd": str(usd) if cost_source == "metered" else None,
                    },
                    "reserve_usd": str(est_reserve.quantize(Decimal("0.000001"))),
                    "accounted_usd": str(usd),
                    "cost_source": cost_source,
                }
                with self._lock:
                    self.spent_usd += usd
                    self.records.append(rec)

                parsed = validator_fn(msg)
                if parsed is not None:
                    return rec, parsed
                last_err = ValueError(f"Validator rejected response on {group}/{tag} (attempt {attempt})")
            except Exception as exc:
                last_err = exc
                if attempt > self.max_retries:
                    raise
                time.sleep(min(2.0 * attempt, 5.0))
        raise RuntimeError(f"Dispatch failed on {group}/{tag}: {last_err}")


def select_queries(workload: dict, query_ids: list[str] | None, limit: int | None) -> list[dict]:
    by_uid = {q["stream_id"]: q for q in workload["unlabeled_stream"]}
    if query_ids:
        selected = []
        for qid in query_ids:
            if qid not in by_uid:
                raise SystemExit(f"Unknown stream_id {qid!r}; expected U01..U36.")
            selected.append(by_uid[qid])
        return selected
    if limit is not None:
        return workload["unlabeled_stream"][:limit]
    # Default representative trio: U01 (Stratum L), U05 (Stratum S), U04 (Stratum A)
    return [by_uid["U01"], by_uid["U05"], by_uid["U04"]]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Self-contained Gate D replay & dry-run runner for Staged Prefix Fusion (SPxF)"
    )
    parser.add_argument("--dry-run", action="store_true", help="Verify corpus, run Stage 1 local indexing, and exit ($0.00)")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Optional path to RFC corpus dir or .tar.gz")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1", help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY", help="Env var holding the API key")
    parser.add_argument("--allow-empty-key", action="store_true", help="Allow empty API key (e.g. local vLLM)")
    parser.add_argument("--model", default="openai/gpt-6.1-terra", help="Model slug to evaluate")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["Unified_SPxF_5Stage"],
        choices=("Unified_SPxF_5Stage", "Unstaged_AlwaysWarm_SPxF", "Python_Search_Terra"),
        help="Systems to execute",
    )
    parser.add_argument("--queries", nargs="+", default=None, help="Stream IDs to run (e.g., U01 U05 U04)")
    parser.add_argument("--limit", type=int, default=None, help="Run first N queries of U01..U36")
    parser.add_argument("--reasoning-effort", default="low", help="Reasoning effort for Python_Search_Terra (default: low)")
    parser.add_argument("--no-reasoning-param", action="store_true", help="Omit OpenRouter `reasoning` param for vanilla endpoints")
    parser.add_argument("--max-usd", type=Decimal, default=Decimal("1.00"), help="Hard cumulative spend cap in USD")
    parser.add_argument("--price-in-per-m", type=Decimal, default=Decimal("1.00"), help="Fallback uncached input USD/1M")
    parser.add_argument("--price-cached-per-m", type=Decimal, default=Decimal("0.10"), help="Fallback cached input USD/1M")
    parser.add_argument("--price-out-per-m", type=Decimal, default=Decimal("5.00"), help="Fallback output USD/1M")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    t0 = time.monotonic()
    estate = PinnedRFCEstate(verify_hashes=True, corpus_source=args.corpus_dir)
    cat_index = DeterministicCatalogIndex(estate)
    workload = build_shuffled_workload()
    uid_to_meta = {x["stream_id"]: x for x in workload["stream"]}
    selected = select_queries(workload, args.queries, args.limit)

    if args.dry_run:
        print(
            f"DRY RUN ($0.00): Loaded {len(estate.banks)} banks, {len(estate.corpus_rfcs)} RFCs, "
            f"{len(estate.errata_catalog['rows'])} errata, {len(estate.sections):,} sections, "
            f"{estate.inventory['total']:,} tokens in {time.monotonic() - t0:.2f}s"
        )
        try:
            display_source = str(estate.corpus_source.relative_to(HERE))
        except ValueError:
            display_source = str(estate.corpus_source)
        print(f"  Corpus source:  {display_source}")
        print(f"  Corpus SHA-256: {estate.version_sha256}")
        print(f"  Stage 1 index:  {cat_index.num_docs:,} docs built in {cat_index.build_s:.3f}s")
        print(f"  Endpoint/Model: {args.base_url} | {args.model} | Systems: {', '.join(args.systems)} | Cap: ${args.max_usd}")
        print()
        print("  Selected unlabeled queries (Stage 1 local discovery preview):")
        for q in selected:
            cands, views, meta = cat_index.discover(q["prompt"])
            st = uid_to_meta[q["stream_id"]]["stratum"]
            oid = uid_to_meta[q["stream_id"]]["orig_id"]
            print(
                f"    {q['stream_id']} ({oid}, Stratum {st}): "
                f"stage1_candidates={len(cands)} ({meta['candidate_bytes']:,} B across "
                f"{len({c['bank'] for c in cands})}/19 banks), bound_views={meta['bound_views'] or 'none'}"
            )
        print()
        toks = [estate.bank_token_estimates[b] for b in sorted(estate.banks)]
        print(
            f"  19-bank prefix token estimates: min={min(toks):,}, max={max(toks):,}, sum={sum(toks):,} tokens"
        )
        return 0

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key and not args.allow_empty_key:
        raise SystemExit(
            f"Missing API key in env var {args.api_key_env}. Set it, pass --dry-run, or pass --allow-empty-key."
        )

    if "Python_Search_Terra" in args.systems and sys.platform != "darwin":
        raise SystemExit(
            "Python_Search_Terra uses macOS libsandbox/libproc in gate_d/sandbox_worker.py. "
            "Run Unified_SPxF_5Stage / Unstaged_AlwaysWarm_SPxF on Linux/Windows, or run Python_Search_Terra on macOS."
        )

    journal = LiveReplayJournal(
        base_url=args.base_url,
        api_key=api_key,
        model_override=args.model,
        max_usd=args.max_usd,
        price_in_per_m=args.price_in_per_m,
        price_cached_per_m=args.price_cached_per_m,
        price_out_per_m=args.price_out_per_m,
        disable_reasoning_param=args.no_reasoning_param,
    )

    session_salt = hashlib.sha256(f"spxf-replay:{args.model}:{time.time_ns()}".encode()).hexdigest()[:24]
    pre_serialized = (
        json.dumps(estate.virtual_files, ensure_ascii=False).encode("utf-8")
        if "Python_Search_Terra" in args.systems
        else None
    )

    all_results: dict[str, list[dict]] = {}
    for sname in args.systems:
        res_state = ResidentWorkspaceState(session_salt=f"{session_salt}-{sname[:4].lower()}")
        sys_rows: list[dict] = []
        for q in selected:
            if sname == "Unified_SPxF_5Stage":
                row = run_unified_spxf_query(journal, estate, cat_index, res_state, q)
            elif sname == "Unstaged_AlwaysWarm_SPxF":
                row = run_direct_stage4_only_query(journal, estate, res_state, sname, "unstaged", q)
            else:
                row = run_python_search_query(
                    journal,
                    estate,
                    pre_serialized,
                    sname,
                    "search",
                    session_salt,
                    args.reasoning_effort,
                    q,
                )
            item = uid_to_meta[q["stream_id"]]
            grade = None
            if item["stratum"] == "L":
                grade = grade_stratum_l(item, row.get("answer"), row.get("citations"))
            elif item["stratum"] == "S":
                grade = grade_stratum_s(item, row.get("answer"))
            row["live_grade"] = grade
            sys_rows.append(row)
            q_usd = sum((Decimal(str(c["accounted_usd"])) for c in row.get("calls", [])), Decimal("0"))
            grade_str = (
                f"correct={grade['answer_correct']}"
                if grade is not None
                else f"kept={len(row.get('sections_kept') or [])} sections"
            )
            print(
                f"[{sname:24s}] {q['stream_id']} ({item['orig_id']}/{item['stratum']}) "
                f"stage={row.get('stage_resolved') or 'search':>6s} | {grade_str:18s} | "
                f"{row['wall_s']:6.2f}s | ${q_usd:.5f}",
                flush=True,
            )
        all_results[sname] = sys_rows

    print(f"\nCompleted replay. Total accounted spend: ${journal.spent_usd:.6f} USD across {len(journal.records)} calls.")
    if args.out:
        args.out.write_text(
            json.dumps(
                {
                    "corpus_version_sha256": estate.version_sha256,
                    "model": args.model,
                    "base_url": args.base_url,
                    "total_accounted_usd": str(journal.spent_usd),
                    "systems": all_results,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Saved replay output -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
