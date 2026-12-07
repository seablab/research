#!/usr/bin/env python3
"""Zero-dependency standalone live replay script for Study 1 (`subq-snap-1.3` /v1/systemone).

Reproduces the exact Study 1 SystemOne prompts, option rotations, mixed batching slices
(20 choice + 20 noul + 10 score), and held-out fresh-dossier triage calls directly against
https://api.subq.ai (or any SystemOne-compatible endpoint).

Note: Full multi-provider collection (OpenRouter frontier baselines + local vLLM) is provided in
`run_study1.py`. This script is a zero-dependency live verification runner for Subquadratic endpoints.

Usage:
    export SUBQ_API_KEY="your-key"
    python3 replay.py --mode choice --tier 16K --limit 5
    python3 replay.py --mode batching --batch-sizes 1 5 20 50 --reps 3
    python3 replay.py --mode fresh --limit 5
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


def post_systemone(base_url: str, api_key: str, body: dict, ca_file: str | None = None, timeout: float = 180.0):
    ctx = ssl.create_default_context(cafile=ca_file) if base_url.startswith("https") else None
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/systemone",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return json.loads(resp.read().decode("utf-8")), round(time.monotonic() - t0, 4)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:500]}") from None


def ensure_peps_corpus(manifest: dict, cache_dir: str) -> str:
    peps_dir = os.path.join(cache_dir, "peps")
    commit = manifest["corpus"]["commit"]
    url = manifest["corpus"]["url"]
    if not os.path.isdir(os.path.join(peps_dir, ".git")):
        os.makedirs(cache_dir, exist_ok=True)
        print(f"Cloning pinned public corpus {url} @ {commit[:12]}...")
        subprocess.check_call(["git", "clone", "--depth", "1", url, peps_dir])
        cur = subprocess.check_output(["git", "-C", peps_dir, "rev-parse", "HEAD"], text=True).strip()
        if cur != commit:
            subprocess.check_call(["git", "-C", peps_dir, "fetch", "--depth", "1", "origin", commit])
            subprocess.check_call(["git", "-C", peps_dir, "checkout", commit])
    return peps_dir


def main():
    ap = argparse.ArgumentParser(description="Standalone Decision Models Audit live replay for Subquadratic /v1/systemone")
    ap.add_argument("--bundle-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--dossiers-dir", default=None)
    ap.add_argument("--model", default="subq-snap-1.3")
    ap.add_argument("--mode", choices=["choice", "batching", "fresh"], default="choice")
    ap.add_argument("--tier", default="16K", choices=["16K", "64K", "128K", "224K", "352K"])
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 5, 20, 50])
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    api_key = os.environ.get("SUBQ_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("Please set SUBQ_API_KEY before running replay.py")
    base_url = os.environ.get("SUBQ_BASE_URL", "https://api.subq.ai").rstrip("/")
    ca_file = os.environ.get("SUBQ_CA_FILE") or None

    with open(os.path.join(args.bundle_dir, "corpus_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    tasks = [json.loads(line) for line in open(os.path.join(args.bundle_dir, "tasks.jsonl"), encoding="utf-8") if line.strip()]

    dossiers_dir = args.dossiers_dir
    if dossiers_dir is None:
        build_script = os.path.join(args.bundle_dir, "build_tasks.py")
        if os.path.exists(build_script):
            cache_dir = os.path.join(args.bundle_dir, ".replay_cache")
            ensure_peps_corpus(manifest, cache_dir)
            sys.path.insert(0, args.bundle_dir)
            import build_tasks  # type: ignore
            fake_root = os.path.join(args.bundle_dir, ".replay_root")
            os.makedirs(os.path.join(fake_root, "corpora_cache"), exist_ok=True)
            link_peps = os.path.join(fake_root, "corpora_cache", "peps")
            if not os.path.exists(link_peps):
                os.symlink(os.path.join(cache_dir, "peps"), link_peps)
            os.makedirs(os.path.join(fake_root, "studies", "study1_snap", "artifacts"), exist_ok=True)
            build_tasks.build_all(fake_root)
            dossiers_dir = os.path.join(fake_root, "corpora_cache", "study1_dossiers")
        else:
            raise SystemExit("Pass --dossiers-dir pointing to built dossier .txt files.")

    if args.mode == "choice":
        selected = [t for t in tasks if t["kind"] == "choice" and t["tier"] == args.tier][:args.limit]
        print(f"Replaying {len(selected)} decisions (x4 permutations) at {args.tier} on {args.model}...")
        flips = correct = total = 0
        for t in selected:
            state = open(os.path.join(dossiers_dir, f"{t['dossier_id']}.txt"), encoding="utf-8").read()
            preds = []
            for p in t["permutations"]:
                reply, dt = post_systemone(base_url, api_key, {
                    "model": args.model, "state": state,
                    "questions": {"q": {"type": "choice", "instructions": t["instructions"], "criteria": p["criteria"]}},
                }, ca_file=ca_file)
                ans = reply["answers"]["q"]
                pred_cid = p["label_to_canonical"].get(ans["choice"])
                preds.append(pred_cid)
                total += 1
                correct += int(pred_cid == t["correct_canonical"])
            flipped = len(set(preds)) > 1
            flips += int(flipped)
            print(f"  {t['task_id']} ({t['family']}): preds={preds} truth={t['correct_canonical']} flipped={flipped}")
        print(f"\nSummary: accuracy={correct}/{total} ({100*correct/max(1,total):.1f}%), any_flip={flips}/{len(selected)}")
        return

    if args.mode == "fresh":
        selected = [t for t in tasks if t["kind"] == "fresh_cascade"][:args.limit]
        print(f"Replaying {len(selected)} held-out fresh dossiers on {args.model} (tau=0.90 triage check)...")
        for fr in selected:
            state = open(os.path.join(dossiers_dir, f"{fr['fresh_id']}.txt"), encoding="utf-8").read()
            reply, dt = post_systemone(base_url, api_key, {
                "model": args.model, "state": state,
                "questions": {"q": {"type": "choice", "instructions": fr["instructions"], "criteria": fr["criteria"]}},
            }, ca_file=ca_file)
            ans = reply["answers"]["q"]
            p_top = (ans.get("probabilities") or {}).get(ans.get("choice"), 0.0)
            pred_cid = fr["label_to_canonical"].get(ans.get("choice"))
            print(f"  {fr['fresh_id']} ({fr['family']}): p={p_top:.3f} conf={ans.get('confidence'):.3f} esc={p_top < 0.90} ok={pred_cid == fr['correct_canonical']} dt={dt:.3f}s")
        return

    # Mixed-type batching replay (exact same balanced choice/noul/score slices as study!)
    bstate = open(os.path.join(dossiers_dir, "batch_240k.txt"), encoding="utf-8").read()
    bqs = [t for t in tasks if t["kind"] == "batch_question"]
    print(f"Replaying mixed-type multi-question batching ({args.reps} reps/size) on {args.model}...")
    for bsize in args.batch_sizes:
        if bsize == 1:
            qslice = bqs[:1]
        elif bsize == 5:
            qslice = bqs[:2] + bqs[20:22] + bqs[40:41]
        elif bsize == 20:
            qslice = bqs[:8] + bqs[20:28] + bqs[40:44]
        else:
            qslice = bqs[:bsize]
        qmap = {}
        for q in qslice:
            if q["type"] == "choice":
                qmap[q["qid"]] = {"type": "choice", "instructions": q["instructions"], "criteria": q["criteria"]}
            elif q["type"] == "noul":
                qmap[q["qid"]] = {"type": "noul", "instructions": q["instructions"]}
            else:
                qmap[q["qid"]] = {"type": "score", "instructions": q["instructions"], "criteria": q["criteria"]}
        for rep in range(1, args.reps + 1):
            reply, dt = post_systemone(base_url, api_key, {"model": args.model, "state": bstate, "questions": qmap}, ca_file=ca_file, timeout=300.0)
            toks = reply["usage"]["input_tokens"]
            cost = (toks / 1e6) * 0.04
            print(f"  B={bsize:2d} rep={rep} | input_tokens={toks:,} | total={dt:.3f}s | {1000*dt/bsize:.1f} ms/dec | ${cost*1000/bsize:.4f}/1K")


if __name__ == "__main__":
    main()
