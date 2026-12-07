#!/usr/bin/env python3
"""Zero-dependency standalone live replay script for Study 2 (`subq-savant-1.4` 64K-3.85M Audit).

Matches the exact Study 2 prompts, JSON schemas, `max_tokens=8192` task allowance (`2048` on scaling),
verified message-boundary prefix-caching structure, and all 7 stratified scaling tiers (`64K..3.85M`) +
both arenas (`arena_1m`, `arena_3m`) directly against https://api.subq.ai.

Note: Full multi-provider & BGE-RAG collection is provided in `run_study2.py` and `run_followups.py`.

Usage:
    export SUBQ_API_KEY="your-key"
    python3 replay.py --mode scaling --tiers 64K 256K 1M 3.85M
    python3 replay.py --mode tasks --arena arena_1m --limit 4
"""
import argparse
import json
import os
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request


SYS_TASK = (
    "You are a precise software architecture auditor analyzing a codebase and its git commit history. "
    "Base your answer strictly on the provided repository text. Output valid JSON only."
)

DIFFUSE_INSTRUCTION = (
    "Inspect ONLY `ENGINEERING REVISION REV-...` blocks with `Status: merged` matching the requested metric "
    "(ignore `Status: reverted` dry-runs and ignore revisions modifying unrelated metrics).\n"
    "Return ONLY a valid JSON object of the form:\n"
    '{"net_delta": <integer>, "event_count": <integer>, "evidence_ids": ["REV-...", "..."]}\n'
    "where `net_delta` is the exact signed integer sum, `event_count` is the exact integer count of matching merged "
    "revisions, and `evidence_ids` lists every matching `REV-...` ID you found."
)

CONTRA_INSTRUCTION = (
    "Note that later implementation changes (`CHG-...`) may reference the subsystem ONLY by its internal handler symbol "
    "(e.g. `_fn_...`) defined inside its design record (`DOC-...`) rather than by its subsystem name.\n"
    "Return ONLY a valid JSON object of the form:\n"
    '{"verdict": "contradiction" | "no_contradiction", "evidence_ids": ["DOC-...", "CHG-..."], "rationale": "<one concise sentence>"}\n'
    "Cite BOTH the exact `DOC-...` design record ID and the exact `CHG-...` change record ID you verified—even when the "
    "verdict is `no_contradiction` (if a matching record is absent from your context, omit it rather than guessing).\n"
    "Use `contradiction` ONLY if the later change directly violates the documented rule; "
    "use `no_contradiction` if the change upholds, reconciles, or does not violate the rule."
)

SCALING_PROMPTS = [
    "Based on the repository snapshot above, summarize in 4 concise bullet points (roughly 120-160 words total) the major architectural areas covered in these files and commits.",
    "Based on the repository snapshot above, list 4 concrete testing or documentation conventions observable in this codebase in roughly 120-160 words.",
]


def stream_chat(base_url: str, api_key: str, body: dict, ca_file: str | None = None, timeout: float = 360.0):
    ctx = ssl.create_default_context(cafile=ca_file) if base_url.startswith("https") else None
    payload = {**body, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        },
        method="POST",
    )
    t0 = time.monotonic()
    first_content = None
    last_tok = None
    content, usage = [], {}
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                chunk = json.loads(data)
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices:
                    d = choices[0].get("delta") or {}
                    now = time.monotonic() - t0
                    if d.get("content"):
                        if first_content is None:
                            first_content = now
                        last_tok = now
                        content.append(d["content"])
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:500]}") from None
    elapsed = time.monotonic() - t0
    ct = int(usage.get("completion_tokens") or 0)
    rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    vis = max(0, ct - rt)
    vis_tps = round(vis / max(0.001, (last_tok or elapsed) - (first_content or 0.0)), 2) if (vis > 0 and first_content is not None) else None
    return "".join(content), usage, round(first_content or elapsed, 3), round(elapsed, 3), vis_tps


def ensure_corpora(bundle_dir: str, manifest: dict) -> str:
    cache_dir = os.path.join(bundle_dir, ".replay_root")
    corpora_dir = os.path.join(cache_dir, "corpora_cache", "study2_corpora")
    if os.path.isdir(corpora_dir) and os.path.exists(os.path.join(corpora_dir, "arena_1m.txt")):
        return corpora_dir
    django_dir = os.path.join(cache_dir, "corpora_cache", "django")
    commit = manifest["corpus"]["commit"]
    url = manifest["corpus"]["url"]
    if not os.path.isdir(os.path.join(django_dir, ".git")):
        os.makedirs(os.path.dirname(django_dir), exist_ok=True)
        print(f"Cloning pinned public corpus {url} @ {commit[:12]}...")
        subprocess.check_call(["git", "clone", "--depth", "1500", url, django_dir])
        cur = subprocess.check_output(["git", "-C", django_dir, "rev-parse", "HEAD"], text=True).strip()
        if cur != commit:
            subprocess.check_call(["git", "-C", django_dir, "fetch", "--depth", "1500", "origin", commit])
            subprocess.check_call(["git", "-C", django_dir, "checkout", commit])
    sys.path.insert(0, bundle_dir)
    import build_tasks  # type: ignore
    os.makedirs(os.path.join(cache_dir, "studies", "study2_savant", "artifacts"), exist_ok=True)
    build_tasks.build_all(cache_dir)
    return corpora_dir


def main():
    ap = argparse.ArgumentParser(description="Standalone Study 2 live replay for subq-savant-1.4")
    ap.add_argument("--bundle-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--corpora-dir", default=None)
    ap.add_argument("--model", default="subq-savant-1.4")
    ap.add_argument("--mode", choices=["scaling", "tasks"], default="scaling")
    ap.add_argument("--tiers", nargs="+", default=["64K", "256K", "1M"])
    ap.add_argument("--arena", default="arena_1m", choices=["arena_1m", "arena_3m"])
    ap.add_argument("--limit", type=int, default=4)
    args = ap.parse_args()

    api_key = os.environ.get("SUBQ_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Please set SUBQ_API_KEY before running replay.py")
    base_url = os.environ.get("SUBQ_BASE_URL", "https://api.subq.ai").rstrip("/")
    ca_file = os.environ.get("SUBQ_CA_FILE") or None

    manifest = json.load(open(os.path.join(args.bundle_dir, "corpus_manifest.json"), encoding="utf-8"))
    corpora_dir = args.corpora_dir or ensure_corpora(args.bundle_dir, manifest)

    if args.mode == "scaling":
        for tier in args.tiers:
            fname = f"scale_{tier.lower().replace('.', '_')}.txt"
            text = open(os.path.join(corpora_dir, fname), encoding="utf-8").read()
            prefix = f"[REPLAY_SCALE={tier}-{int(time.time())}]\n" + text
            for label, q in [("cold_prime", SCALING_PROMPTS[0]), ("warm", SCALING_PROMPTS[1])]:
                _, usage, ttft, dt, vis_tps = stream_chat(base_url, api_key, {
                    "model": args.model,
                    "messages": [
                        {"role": "system", "content": "You are a precise repository analyst. Keep answers concise (120-160 words)."},
                        {"role": "user", "content": prefix},
                        {"role": "assistant", "content": "Repository snapshot loaded. Ready for your analysis task."},
                        {"role": "user", "content": "Task: " + q},
                    ],
                    "reasoning_effort": "low",
                    "max_tokens": 2048,
                }, ca_file=ca_file)
                pt = usage.get("prompt_tokens", 0)
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
                print(f"  {tier:5s} {label:10s} | tok={pt:,} cached={cached:,} | ttft={ttft}s e2e={dt}s vis_tps={vis_tps}")
        return

    tasks = [json.loads(l) for l in open(os.path.join(args.bundle_dir, "tasks.jsonl"), encoding="utf-8") if l.strip()]
    selected = [t for t in tasks if t["arena_id"] == args.arena][:args.limit]
    doc = open(os.path.join(corpora_dir, f"{args.arena}.txt"), encoding="utf-8").read()
    for t in selected:
        fmt = DIFFUSE_INSTRUCTION if t["family"] == "diffuse_aggregation" else CONTRA_INSTRUCTION
        ans, usage, ttft, dt, vis_tps = stream_chat(base_url, api_key, {
            "model": args.model,
            "messages": [
                {"role": "system", "content": SYS_TASK},
                {"role": "user", "content": doc},
                {"role": "assistant", "content": "Repository corpus loaded. Ready for audit questions."},
                {"role": "user", "content": "Audit Task:\n" + t["query"] + "\n\n" + fmt},
            ],
            "reasoning_effort": "low",
            "max_tokens": 8192,
        }, ca_file=ca_file)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        print(f"  {t['task_id']} ({t['family']}): ttft={ttft}s e2e={dt}s cached={cached:,} vis_tps={vis_tps} -> {ans[:180]!r}")


if __name__ == "__main__":
    main()
