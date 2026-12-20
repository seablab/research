#!/usr/bin/env python3
"""spxf_probe.py - OpenAI-Compatible Live Self-Probe for Staged Prefix Fusion (SPxF).

Zero-dependency Python 3 tool for OpenAI-compatible /v1/chat/completions endpoints
(OpenAI, Subquadratic, OpenRouter, or local vLLM; does not implement Anthropic's
native Messages API) allowing any developer to measure:
  1. Message-boundary canary (system_prefix vs. multi_turn caching)
  2. Multi-bank Disjoint Prefix Residency (K disjoint banks with distinct 512-char
     leading prefixes across BOTH raw corpora AND framed system prompts)
  3. Optional cached-token ITPM burst check (--burst-count N against Bank B01)

Supports --dry-run for $0 offline verification of request layouts and Capacity Law math.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

PROVIDER_DEFAULTS = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
        "model": "gpt-6-luna",
        "default_layout": "system_prefix",
    },
    "subquadratic": {
        "base_url": "https://api.subq.ai/v1",
        "env_key": "SUBQ_API_KEY",
        "model": "subq-savant-1.4",
        "default_layout": "multi_turn",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "env_key": "OPENROUTER_API_KEY",
        "model": "openai/gpt-6-luna",
        "default_layout": "system_prefix",
    },
    "local": {
        "base_url": "http://localhost:8000/v1",
        "env_key": "LOCAL_API_KEY",
        "model": "qwen3.6-35b-a3b-fp8",
        "default_layout": "multi_turn",
    },
}


def make_disjoint_corpus(bank_id: str, nonce: str, target_tokens: int, needle_code: str) -> str:
    """Deterministically generate a 100%-disjoint text corpus with distinct leading
    512-character bank headers and a unique midpoint verification beacon."""
    target_bytes = int(target_tokens * 4.0)
    header = (
        f"[SPXF_BANK={bank_id} RUN={nonce} EPOCH=1]\n"
        f"=== STRUCTURAL CAPABILITY CARD ===\n"
        f"BANK_ID: {bank_id}\n"
        f"PURPOSE: Disjoint prefix residency verification corpus\n"
        f"=== END CAPABILITY CARD ===\n\n"
    )
    chunks: list[str] = []
    acc = 0
    i = 1
    while acc < target_bytes:
        h = hashlib.sha256(f"{nonce}:{bank_id}:{i}".encode("utf-8")).hexdigest()
        line = (
            f"[{bank_id}-{i:05d}] Record digest={h[:16]} sector={int(h[16:18],16)%12} "
            f"metric_a={int(h[18:22],16)%9000} metric_b={int(h[22:26],16)%500} "
            f"status=NOMINAL calibration_pass={int(h[26:28],16)%64}.\n"
        )
        chunks.append(line)
        acc += len(line.encode("utf-8"))
        i += 1
    mid = len(chunks) // 2
    needle = (
        f"\n=== SPXF_BEACON [{bank_id}] ===\n"
        f"BEACON_KEY_{bank_id} = {needle_code}\n"
        f"=== END_SPXF_BEACON ===\n\n"
    )
    return header + "".join(chunks[:mid]) + needle + "".join(chunks[mid:])


def build_messages(layout: str, bank_id: str, nonce: str, corpus: str, query: str) -> list[dict[str, str]]:
    """Place [SPXF_BANK=...] at the start of the framed system prompt so banks diverge
    within the leading 512-character prefix hash window."""
    instr = (
        f"[SPXF_BANK={bank_id} RUN={nonce} EPOCH=1] "
        f"You are isolated warm prefix bank `{bank_id}`. "
        f"Answer strictly from your loaded prefix; return the exact verbatim beacon value only."
    )
    if layout == "system_prefix":
        return [
            {"role": "system", "content": f"{instr}\n\n{corpus}"},
            {"role": "user", "content": query},
        ]
    return [
        {"role": "system", "content": instr},
        {"role": "user", "content": corpus},
        {"role": "assistant", "content": f"Bank {bank_id} indexed and ready."},
        {"role": "user", "content": query},
    ]


def call_chat(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 128,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if model.startswith("subq-savant"):
        payload["reasoning_effort"] = "low"
    elif "gpt-6" in model:
        payload["reasoning"] = {"effort": "low"}

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}" if api_key else "Bearer none",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    wall_s = round(time.monotonic() - t0, 3)
    usage = data.get("usage") or {}
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    txt = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    return {
        "wall_s": wall_s,
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "cache_pct": round(100.0 * ct / pt, 3) if pt else 0.0,
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "content": txt.strip(),
    }


def predict_capacity_law(t_tpm: float, tau_keep: float, alpha: float, u: float = 0.35, k_max: int = 40, w_eff: float = 4_000_000) -> dict[str, Any]:
    if alpha <= 0:
        c_rate = float("inf")
        c_sust = k_max * w_eff
    else:
        c_rate = ((1.0 - u) * t_tpm * tau_keep) / alpha
        c_sust = min(k_max * w_eff, c_rate)
    return {
        "T_TPM": t_tpm,
        "tau_keep_min": tau_keep,
        "alpha": alpha,
        "u": u,
        "K_max_held_constant": k_max,
        "W_eff": w_eff,
        "C_rate_upper_bound_tokens": None if alpha <= 0 else round(c_rate),
        "C_sustainable_upper_bound_tokens": round(c_sust),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI-compatible Staged Prefix Fusion (SPxF) self-probe")
    ap.add_argument("--provider", choices=list(PROVIDER_DEFAULTS.keys()), default="openai")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--banks", type=int, default=3, help="Number of disjoint warm banks K (default 3)")
    ap.add_argument("--tokens-per-bank", type=int, default=32_000, help="Approx tokens per bank (default 32K)")
    ap.add_argument("--layout", choices=["auto", "system_prefix", "multi_turn"], default="auto")
    ap.add_argument("--burst-count", type=int, default=0, help="Optional sequential cached burst requests against B01 (0=disabled)")
    ap.add_argument("--dry-run", action="store_true", help="Verify distinct 512-char leading prefix divergence and Capacity Law offline ($0)")
    ap.add_argument("--out", default="spxf_probe_receipt.json")
    args = ap.parse_args()

    pdef = PROVIDER_DEFAULTS[args.provider]
    base_url = args.base_url or pdef["base_url"]
    model = args.model or pdef["model"]
    api_key = os.environ.get(pdef["env_key"], "")
    nonce = f"PROBE-{int(time.time())}"

    banks = []
    for i in range(1, args.banks + 1):
        bid = f"B{i:02d}"
        code = f"SPXF-{bid}-{hashlib.sha256(f'{nonce}:{bid}'.encode()).hexdigest()[:6].upper()}"
        corpus = make_disjoint_corpus(bid, nonce, args.tokens_per_bank, code)
        banks.append({"bank_id": bid, "needle_code": code, "corpus": corpus, "bytes": len(corpus.encode("utf-8"))})

    # Verify distinct 512-char leading prefixes across BOTH raw corpora AND framed system prompts
    check_layout = pdef["default_layout"] if args.layout == "auto" else args.layout
    framed_heads = {
        build_messages(check_layout, b["bank_id"], nonce, b["corpus"], "Reply OK")[0]["content"][:512]
        for b in banks
    }
    raw_heads = {b["corpus"][:512] for b in banks}
    assert len(raw_heads) == len(banks) and len(framed_heads) == len(banks), "Distinct 512-char leading prefix check failed!"

    if args.dry_run:
        report = {
            "mode": "dry_run",
            "provider": args.provider,
            "model": model,
            "banks": args.banks,
            "tokens_per_bank_est": args.tokens_per_bank,
            "burst_count": args.burst_count,
            "distinct_512char_raw_and_framed_prefixes_verified": True,
            "unique_framed_512char_prefixes": len(framed_heads),
            "sample_law_predictions": {
                "alpha_1_0_4_5M_itpm_4_25m": predict_capacity_law(4_500_000, 4.25, 1.0, k_max=40),
                "alpha_0_1_4_5M_itpm_4_25m": predict_capacity_law(4_500_000, 4.25, 0.1, k_max=40),
            },
        }
        print(json.dumps(report, indent=2))
        return

    if not api_key and args.provider != "local":
        raise SystemExit(f"Set {pdef['env_key']} to run live probe (or pass --dry-run).")

    layout = args.layout
    canary_results: dict[str, Any] = {}
    if layout == "auto":
        print(f"[Canary] Testing system_prefix vs multi_turn on {model}...", flush=True)
        can_corpus = make_disjoint_corpus("CANARY", nonce, 4_500, "CAN-OK")
        best_layout, best_pct = pdef["default_layout"], -1.0
        for cand in ("system_prefix", "multi_turn"):
            r1 = call_chat(base_url, api_key, model, build_messages(cand, f"CAN_{cand}", nonce, can_corpus, "Reply OK1"))
            time.sleep(1.5)
            r2 = call_chat(base_url, api_key, model, build_messages(cand, f"CAN_{cand}", nonce, can_corpus, "Reply OK2"))
            canary_results[cand] = {"call1_cache_pct": r1["cache_pct"], "call2_cache_pct": r2["cache_pct"]}
            print(f"  {cand:14s}: call2 cached = {r2['cache_pct']}%", flush=True)
            if r2["cache_pct"] > best_pct:
                best_pct = r2["cache_pct"]
                best_layout = cand
        layout = best_layout
        print(f"[Canary] Selected layout: {layout} ({best_pct}% cached)", flush=True)

    print(f"[Prime] Priming {len(banks)} disjoint banks ({layout}) on {model}...", flush=True)
    primes = []
    for b in banks:
        r = call_chat(base_url, api_key, model, build_messages(layout, b["bank_id"], nonce, b["corpus"], "Reply OK"))
        primes.append({"bank_id": b["bank_id"], **r})
        print(f"  prime {b['bank_id']}: {r['prompt_tokens']:,} tok | wall={r['wall_s']}s | cache={r['cache_pct']}%", flush=True)

    time.sleep(2.0)
    print(f"[Sweep] Round-robin needle sweep across all {len(banks)} banks...", flush=True)
    sweeps = []
    hits = 0
    needles_ok = 0
    for b in banks:
        q = f"What is the exact value of BEACON_KEY_{b['bank_id']}? Reply strictly with the exact code only."
        r = call_chat(base_url, api_key, model, build_messages(layout, b["bank_id"], nonce, b["corpus"], q))
        cleaned = r["content"].strip().strip("`\"' .")
        ok = (cleaned == b["needle_code"])
        if r["cache_pct"] >= 90.0:
            hits += 1
        if ok:
            needles_ok += 1
        sweeps.append({"bank_id": b["bank_id"], "expected": b["needle_code"], "needle_exact_match": ok, **r})
        print(f"  sweep {b['bank_id']}: cache={r['cache_pct']}% | needle_exact={ok} | wall={r['wall_s']}s", flush=True)

    burst_results: list[dict[str, Any]] = []
    if args.burst_count > 0 and banks:
        b0 = banks[0]
        print(f"[Burst] Sending {args.burst_count} sequential cached calls against {b0['bank_id']}...", flush=True)
        for bi in range(1, args.burst_count + 1):
            try:
                rb = call_chat(base_url, api_key, model, build_messages(layout, b0["bank_id"], nonce, b0["corpus"], f"Burst {bi}: reply OK"))
                burst_results.append({"burst": bi, "status": 200, **rb})
            except urllib.error.HTTPError as exc:
                burst_results.append({"burst": bi, "status": exc.code, "error": str(exc)})
                break

    warm_sweeps = [s for s in sweeps if s["cache_pct"] >= 90.0]
    receipt = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provider": args.provider,
        "model": model,
        "selected_layout": layout,
        "canary_results": canary_results,
        "warm_sweep_prompt_tokens": sum(s["prompt_tokens"] for s in warm_sweeps),
        "warm_sweep_cached_tokens": sum(s["cached_tokens"] for s in warm_sweeps),
        "banks_warm_ge_90pct": f"{hits}/{len(banks)}",
        "needles_exact": f"{needles_ok}/{len(banks)}",
        "primes": primes,
        "sweeps": sweeps,
        "burst_results": burst_results,
    }
    Path(args.out).write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\nSaved receipt -> {args.out} ({receipt['warm_sweep_cached_tokens']:,} warm cached tok, {receipt['banks_warm_ge_90pct']} warm, {receipt['needles_exact']} exact needles)")


if __name__ == "__main__":
    main()
