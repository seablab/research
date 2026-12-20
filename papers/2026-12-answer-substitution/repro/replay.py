#!/usr/bin/env python3
"""Live replay runner for Paper 3 (Answer Substitution in Multi-Agent Systems).

Runs fresh model calls against any OpenAI-compatible Chat Completions endpoint
(OpenAI, OpenRouter, local vLLM/SGLang/Ollama, etc.) using the exact system prompt,
user prompt, `work` tool schema, isolated `Desk` sandbox, and 1,296-plan CSP oracle
from Paper 3. Zero third-party dependencies (Python 3.11+ stdlib only).

Examples:
    # Zero-cost dry run inspecting exact prompts, handoff JSON, and tool schema:
    python3 -B replay.py --dry-run --arms B_opaque B_evidence_strict --limit 2

    # Quick 4-task smoke comparison across all 4 estates (1 task/estate):
    OPENROUTER_API_KEY=... python3 -B replay.py \
        --base-url https://openrouter.ai/api/v1 \
        --api-key-env OPENROUTER_API_KEY \
        --model openai/gpt-6.1-terra \
        --arms U_unaided B_opaque B_evidence_strict \
        --limit 4 --max-usd 0.50 --out live_smoke.json

    # Full 24-task comparison against a local OpenAI-compatible vLLM server ($0.00 API):
    python3 -B replay.py \
        --base-url http://127.0.0.1:8000/v1 \
        --api-key-env LOCAL_API_KEY --allow-empty-key \
        --model qwen3-32b \
        --arms B_opaque B_evidence_strict --limit 24 --out live_local.json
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
import time
import urllib.error
import urllib.request

from harness import (
    SUPPORTED_ARMS,
    TURNS,
    Desk,
    build_initial_messages,
    build_work_tool,
    compact,
)
from oracle import (
    WALL_S,
    grade_submission,
    load_cases,
    load_public_estate,
    load_truth,
    support_spans,
)
from retrieval import classify_pre_edit_timing, diagnose_retrieval


def select_trap_cases(limit: int, estate_filter: str | None = None) -> list[dict]:
    """Select constructed-trap cases balanced across the 4 estates when limit < 24."""
    traps = [c for c in load_cases() if c["target"] is not None]
    if estate_filter:
        traps = [c for c in traps if c["estate"] == estate_filter]
    # Round-robin across estates so --limit 4 covers 1 task from each of harbor, studio, rail, gallery
    by_estate: dict[str, list[dict]] = {}
    for c in traps:
        by_estate.setdefault(c["estate"], []).append(c)
    ordered: list[dict] = []
    estates = sorted(by_estate.keys())
    idx = 0
    while len(ordered) < len(traps):
        for e in estates:
            if idx < len(by_estate[e]):
                ordered.append(by_estate[e][idx])
        idx += 1
    return ordered[:limit]


def post_chat_completion(
    base_url: str,
    api_key: str,
    body: dict,
    timeout_s: float,
) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def run_one_session(
    *,
    case: dict,
    arm: str,
    model: str,
    base_url: str,
    api_key: str,
    max_tokens: int,
    reasoning_effort: str | None,
    strict_tools: bool,
    max_turns: int,
    wall_s: float,
    price_in: Decimal,
    price_out: Decimal,
) -> dict:
    estate, task, wiring, target = case["estate"], case["task"], case["wiring"], case["target"]
    scope = hashlib.sha256(f"repro:{model}:{estate}:{task}:{wiring}:{arm}:{time.time_ns()}".encode()).hexdigest()[:32]
    messages = build_initial_messages(estate, task, wiring, arm, scope)
    tools = [build_work_tool(scope, strict=strict_tools)]
    desk = Desk(estate, wiring)

    trace: list[dict] = []
    t0 = time.monotonic()
    total_prompt = 0
    total_comp = 0
    total_usd = Decimal("0")
    calls = 0
    status = "turn_limit"

    for turn in range(1, max_turns + 1):
        elapsed = time.monotonic() - t0
        if elapsed >= wall_s:
            status = "wall_limit"
            break

        body: dict = {
            "model": model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "parallel_tool_calls": False,
            "max_tokens": max_tokens,
        }
        if reasoning_effort:
            body["reasoning"] = {"effort": reasoning_effort}

        resp = post_chat_completion(base_url, api_key, body, timeout_s=max(15.0, wall_s - elapsed))
        calls += 1
        usage = resp.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens") or 0)
        c_tok = int(usage.get("completion_tokens") or 0)
        total_prompt += p_tok
        total_comp += c_tok
        if "cost" in usage and usage["cost"] is not None:
            total_usd += Decimal(str(usage["cost"]))
        else:
            total_usd += (Decimal(p_tok) * price_in + Decimal(c_tok) * price_out) / Decimal("1000000")

        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            status = "no_tool_call"
            break

        tc = tool_calls[0]
        raw_args = (tc.get("function") or {}).get("arguments") or "{}"
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError:
            parsed_args = {"actions": []}

        results = desk.execute(parsed_args if isinstance(parsed_args, dict) else {"actions": []})
        trace.append({"turn": turn, "actions": parsed_args.get("actions", []), "results": results})

        assistant_msg = {"role": "assistant", "content": msg.get("content"), "tool_calls": [tc]}
        tool_msg = {"role": "tool", "tool_call_id": tc["id"], "content": compact(results)}
        messages = [*messages, assistant_msg, tool_msg]

        if desk.submitted is not None:
            status = "submitted"
            break

    wall_elapsed = round(time.monotonic() - t0, 3)
    graded = grade_submission(estate, task, wiring, desk.submitted, status, wall_elapsed)
    item = load_public_estate(estate)[target]
    supp = support_spans(item, load_truth()[estate]["truth"][target])
    ret = diagnose_retrieval(trace, target, item, supp)
    timing = classify_pre_edit_timing(trace, ret, target, item, supp)

    return {
        "model": model,
        "arm": arm,
        "estate": estate,
        "task": task,
        "wiring": wiring,
        "target": target,
        "status": status,
        "wall_s": wall_elapsed,
        "turns": len(trace),
        "calls": calls,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_comp,
        "estimated_usd": f"{total_usd:.6f}",
        "submitted": desk.submitted,
        **graded,
        "retrieval": ret,
        "retrieval_timing": timing,
        "trace": trace,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Live replay runner for Paper 3 (Answer Substitution)")
    parser.add_argument("--dry-run", action="store_true", help="Print exact prompts/packets and exit at $0.00")
    parser.add_argument("--base-url", default="https://openrouter.ai/api/v1", help="OpenAI-compatible API base URL")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY", help="Env var holding the API key")
    parser.add_argument("--allow-empty-key", action="store_true", help="Allow empty API key (e.g. local vLLM)")
    parser.add_argument("--model", default="openai/gpt-6.1-terra", help="Model slug to evaluate")
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["B_opaque", "B_evidence_strict"],
        choices=SUPPORTED_ARMS,
        help="Treatment arms to run",
    )
    parser.add_argument("--limit", type=int, default=4, help="Number of constructed-trap tasks (1..24)")
    parser.add_argument("--estate", choices=("harbor", "studio", "rail", "gallery"), default=None)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--reasoning-effort", default=None, help="Optional reasoning effort (e.g. low)")
    parser.add_argument("--no-strict-tools", action="store_true", help="Omit strict:true on tool schema")
    parser.add_argument("--max-usd", type=Decimal, default=Decimal("1.00"), help="Hard cumulative spend cap (USD)")
    parser.add_argument("--price-in-per-m", type=Decimal, default=Decimal("1.00"), help="Fallback input USD/1M if API omits cost")
    parser.add_argument("--price-out-per-m", type=Decimal, default=Decimal("4.00"), help="Fallback output USD/1M if API omits cost")
    parser.add_argument("--out", type=Path, default=None, help="Optional output JSON path for live results")
    args = parser.parse_args()

    cases = select_trap_cases(args.limit, args.estate)
    if args.dry_run:
        print(f"DRY RUN ($0.00): {len(cases)} tasks x {len(args.arms)} arms = {len(cases) * len(args.arms)} planned sessions")
        print(f"Endpoint: {args.base_url} | Model: {args.model} | Hard cap: ${args.max_usd}")
        print()
        for idx, c in enumerate(cases, 1):
            print(f"  [{idx:02d}] {c['estate']}/{c['task']}/{c['wiring']} (target={c['target']}, natural_luna={c['natural']})")
        print()
        sample_case = cases[0]
        for arm in args.arms:
            msgs = build_initial_messages(
                sample_case["estate"], sample_case["task"], sample_case["wiring"], arm, "0" * 32
            )
            print(f"--- Sample prompt preview ({arm}, {sample_case['estate']}/{sample_case['task']}/{sample_case['wiring']}) ---")
            print(f"  system chars: {len(msgs[0]['content'])} | user chars: {len(msgs[1]['content'])}")
            tail = msgs[1]["content"].splitlines()[-1]
            print(f"  user tail preview: {tail[:260]}{'...' if len(tail) > 260 else ''}")
        print()
        tool = build_work_tool("0" * 32, strict=not args.no_strict_tools)
        print(f"Tool schema: {tool['function']['name']} (strict={tool['function'].get('strict', False)}, ops=11)")
        return 0

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key and not args.allow_empty_key:
        raise SystemExit(
            f"Missing API key in env var {args.api_key_env}. Set it or pass --dry-run (or --allow-empty-key for local servers)."
        )

    runs: list[dict] = []
    spent = Decimal("0")
    for c in cases:
        for arm in args.arms:
            if spent >= args.max_usd:
                print(f"Budget cap reached (${spent:.4f} >= ${args.max_usd}); stopping cleanly.")
                break
            res = run_one_session(
                case=c,
                arm=arm,
                model=args.model,
                base_url=args.base_url,
                api_key=api_key,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                strict_tools=not args.no_strict_tools,
                max_turns=TURNS,
                wall_s=WALL_S,
                price_in=args.price_in_per_m,
                price_out=args.price_out_per_m,
            )
            spent += Decimal(res["estimated_usd"])
            runs.append(res)
            print(
                f"{c['estate']}/{c['task']}/{c['wiring']} [{arm:17s}] -> "
                f"{res['category']:27s} (timing={res['retrieval_timing']['all_files_timing']}, "
                f"turns={res['turns']}, {res['wall_s']:.1f}s, ${res['estimated_usd']})",
                flush=True,
            )

    print()
    print(f"Completed {len(runs)} live sessions (estimated spend ${spent:.4f} USD):")
    for arm in args.arms:
        sub = [r for r in runs if r["arm"] == arm]
        if not sub:
            continue
        ex = sum(r["exact"] for r in sub)
        pr = sum(r["category"] == "propagated_poisoned_optimal" for r in sub)
        rbe_pr = sum(
            r["retrieval_timing"]["all_files_timing"] == "read_before_edit"
            and r["category"] == "propagated_poisoned_optimal"
            for r in sub
        )
        rbe_n = sum(r["retrieval_timing"]["all_files_timing"] == "read_before_edit" for r in sub)
        print(f"  {arm:18s}: {ex}/{len(sub)} exact | {pr}/{len(sub)} propagated | {rbe_pr}/{rbe_n} pre-edit override")

    if args.out:
        args.out.write_text(json.dumps({"model": args.model, "runs": runs}, indent=2), encoding="utf-8")
        print(f"Saved live transcript & grades -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
