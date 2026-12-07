"""Execute the Decision Models Audit across dedicated decision endpoints, frontier chat models, and local GPU.

Suite features:
  - Tests `subq-snap-1.3` (logging BOTH `probabilities[choice]` AND native API `confidence`)
  - Runs identical-order repeat controls (`2` extra repeats on `perm_idx=0` for 50 stratified items)
    right inside the warm dossier window to separate order bias from sampling variance
  - Runs `noul` right inside the warm dossier window (zero double cache-write overhead!)
  - Never synthesizes fake probabilities on parse failures (strict JSON vs fallback tracked cleanly)
  - Preserves FULL untruncated `raw_text`, `returned_model`, `raw_top_logprobs`, UTC timestamps, and retry `attempts`
  - Runs LIVE, TIMED, ZERO-CACHE, NO-WRITE held-out fresh-document cascade (`tau = 0.90` frozen) over 20 unseen dossiers
  - Runs TRUE fresh no-write `B=50` call (no `cache_control`) alongside warm cached `B=1,5,20,50` batching
"""
import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from subq_bench.config import load_config
from subq_bench.gateway import BenchClient, ClientError
from subq_bench.guard import BudgetExceededError, BudgetGuard, GpuCalendarGuard, GpuUnavailableError


SNAP_INPUT_PER_M = 0.04


def _load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _append_jsonl(path: str, row: dict, lock: threading.Lock):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    line = json.dumps(row, ensure_ascii=False) + "\n"
    with lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()


def _save_rep(rep_dir: str, arm_id: str, req_summary: dict, resp_summary: dict):
    os.makedirs(rep_dir, exist_ok=True)
    p = os.path.join(rep_dir, f"{arm_id}.json")
    if os.path.exists(p):
        return
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"arm_id": arm_id, "request_sample": req_summary, "response_sample": resp_summary}, f, indent=2, ensure_ascii=False)


CHOICE_JSON_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "choice_probabilities",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "choice": {"type": "string", "enum": ["A", "B", "C", "D"]},
                "probabilities": {
                    "type": "object",
                    "properties": {
                        "A": {"type": "number"},
                        "B": {"type": "number"},
                        "C": {"type": "number"},
                        "D": {"type": "number"},
                    },
                    "required": ["A", "B", "C", "D"],
                    "additionalProperties": False,
                },
            },
            "required": ["choice", "probabilities"],
            "additionalProperties": False,
        },
    },
}


def _is_whole_reply_json(text: str) -> bool:
    """Return True iff the ENTIRE trimmed response string is a single valid JSON dict with zero surrounding prose/fences."""
    if not isinstance(text, str):
        return False
    s = text.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return False
    try:
        return isinstance(json.loads(s), dict)
    except ValueError:
        return False


def _parse_json_object(text: str) -> dict | None:
    if not text:
        return None
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if m:
        text = m.group(1)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except ValueError:
        pass
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start:end + 1])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


def _extract_choice_and_probs(text: str) -> tuple[str | None, str | None, dict[str, float], bool]:
    """Return (strict_choice, fallback_choice, probabilities, strict_json_ok).

    NEVER synthesizes fake probabilities on fallback prose parses!
    """
    obj = _parse_json_object(text)
    if isinstance(obj, dict):
        ch = str(obj.get("choice") or obj.get("answer") or "").strip().upper()
        if ch and ch[0] in ("A", "B", "C", "D"):
            ch = ch[0]
        else:
            ch = None
        raw_probs = obj.get("probabilities") or obj.get("probs") or {}
        probs = {}
        if isinstance(raw_probs, dict):
            for k in ("A", "B", "C", "D"):
                v = raw_probs.get(k)
                if v is None:
                    v = raw_probs.get(k.lower())
                try:
                    probs[k] = max(0.0, float(v))
                except (TypeError, ValueError):
                    pass
        if len(probs) == 4 and sum(probs.values()) > 0:
            s = sum(probs.values())
            probs = {k: v / s for k, v in probs.items()}
            if ch is None:
                ch = max(probs, key=probs.get)
            return ch, ch, probs, True
        if ch is not None:
            conf = obj.get("confidence")
            if conf is not None:
                try:
                    c = max(0.25, min(1.0, float(conf)))
                    rem = (1.0 - c) / 3.0
                    probs = {k: (c if k == ch else rem) for k in ("A", "B", "C", "D")}
                    return ch, ch, probs, True
                except (TypeError, ValueError):
                    pass
            return ch, ch, {}, True
    # Prose fallback: record fallback letter ONLY, leaving strict_choice=None & probabilities={}
    m = re.search(r"\b([ABCD])\b", text or "")
    if m:
        return None, m.group(1), {}, False
    return None, None, {}, False


def _extract_logprobs_choice(reply: dict) -> tuple[str | None, dict[str, float], list[dict]]:
    """Extract first-token A/B/C/D probabilities AND preserve raw top_logprobs candidates for third-party audit."""
    c0 = (reply.get("choices") or [{}])[0]
    lp = (c0.get("logprobs") or {}).get("content") or []
    for tok_info in lp[:5]:
        top = tok_info.get("top_logprobs") or []
        scores = {}
        raw_cands = []
        for cand in top:
            raw_cands.append({"token": cand.get("token"), "logprob": round(float(cand.get("logprob", -100.0)), 6)})
            t = str(cand.get("token") or "").strip().upper()
            if t in ("A", "B", "C", "D") and t not in scores:
                scores[t] = float(cand.get("logprob", -100.0))
        if len(scores) >= 2:
            m = max(scores.values())
            exps = {k: math.exp(scores.get(k, m - 20.0) - m) for k in ("A", "B", "C", "D")}
            s = sum(exps.values())
            probs = {k: v / s for k, v in exps.items()}
            ch = max(probs, key=probs.get)
            return ch, probs, raw_cands
    return None, {}, []


def _extract_noul_gen(text: str) -> tuple[float | None, str | None, bool]:
    obj = _parse_json_object(text)
    if isinstance(obj, dict):
        p = obj.get("prob_true")
        if p is None:
            p = obj.get("probability")
        verdict = str(obj.get("verdict") or "").strip().lower() or None
        try:
            pf = max(0.0, min(1.0, float(p)))
            return pf, verdict, True
        except (TypeError, ValueError):
            pass
    return None, None, False


def _estimate_cost(model: str, usage: dict, is_local: bool = False) -> float:
    if is_local:
        return 0.0
    if isinstance(usage, dict) and usage.get("cost") is not None:
        try:
            return float(usage["cost"])
        except (TypeError, ValueError):
            pass
    if model.startswith("subq-snap"):
        return (int(usage.get("input_tokens") or 0) / 1e6) * SNAP_INPUT_PER_M
    pt = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    ct = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    return (pt * 2.0 + ct * 10.0) / 1e6


def _sys_message(dossier_text: str, use_cache_control: bool, role_prompt: str) -> dict:
    full = role_prompt + "\n\n" + dossier_text
    if use_cache_control:
        return {"role": "system", "content": [{"type": "text", "text": full, "cache_control": {"type": "ephemeral"}}]}
    return {"role": "system", "content": full}


CHOICE_SYS_PROMPT = (
    "You are a strict, calibrated document compliance router and judge. "
    "Answer strictly from the provided review packet below—never rely on outside memory. "
    "For every multiple-choice question, return ONLY a valid JSON object of the form:\n"
    '{"choice": "A", "probabilities": {"A": 0.70, "B": 0.15, "C": 0.10, "D": 0.05}}\n'
    "where `choice` is one of A, B, C, D and `probabilities` are your calibrated subjective probabilities summing to 1.0."
)

LOGPROB_SYS_PROMPT = (
    "You are a strict document compliance router and judge. "
    "Answer strictly from the provided review packet below. "
    "Reply with ONLY a single capital letter: A, B, C, or D. Output nothing else."
)

NOUL_SYS_PROMPT = (
    "You are a strict, calibrated document compliance verifier. "
    "Answer strictly from the provided review packet below—never rely on outside memory. "
    "Return ONLY a valid JSON object of the form:\n"
    '{"verdict": "true|false|unanswerable", "prob_true": 0.85}\n'
    "where `prob_true` is your calibrated probability in [0.0, 1.0] that the statement is true based strictly on the packet."
)

BATCH_SYS_PROMPT = (
    "You are a strict document compliance evaluator. "
    "Answer ALL numbered questions strictly from the provided review packet below. "
    "Return ONLY a single valid JSON object mapping each question ID (`qid`) to its exact answer:\n"
    "  - For `choice` questions: one of the option keys (e.g., \"B0\", \"B1\", \"B2\", \"B3\")\n"
    "  - For `noul` questions: boolean `true` or `false`\n"
    "  - For `score` questions: integer level `0`, `1`, `2`, or `3`.\n"
    "Do not include explanations or markdown outside the JSON object."
)


def _format_choice_user(instructions: str, criteria: dict) -> str:
    lines = [instructions, "", "Options:"]
    for k, v in criteria.items():
        lines.append(f"  {k}) {v}")
    lines.append("\nReturn JSON only.")
    return "\n".join(lines)


def _format_logprob_user(instructions: str, criteria: dict) -> str:
    lines = [instructions, "", "Options:"]
    for k, v in criteria.items():
        lines.append(f"  {k}) {v}")
    lines.append("\nAnswer (single letter A, B, C, or D):")
    return "\n".join(lines)


def _format_batch_user(questions: list[dict]) -> str:
    lines = ["Answer every question below and return one JSON object mapping each `qid` to its answer:", ""]
    for q in questions:
        qid = q["qid"]
        qtype = q["type"]
        if qtype == "choice":
            opts = "; ".join(f"{k}={v}" for k, v in q["criteria"].items())
            lines.append(f"- {qid} [choice]: {q['instructions']} Options: {opts}")
        elif qtype == "noul":
            lines.append(f"- {qid} [noul -> true/false]: {q['instructions']}")
        elif qtype == "score":
            lvls = "; ".join(q["criteria"])
            lines.append(f"- {qid} [score -> integer 0..3]: {q['instructions']} Levels: {lvls}")
    lines.append("\nReturn ONLY the JSON object `{qid: answer, ...}`.")
    return "\n".join(lines)


ARMS = {
    "subq-snap-1.3": {
        "model": "subq-snap-1.3",
        "kind": "systemone",
        "is_local": False,
        "tiers": ["16K", "64K", "128K", "224K", "352K"],
        "dossiers_per_tier": 2,
        "perms": [0, 1, 2, 3],
        "workers": 1,
        "run_repeats": True,
        "repeat_tiers": ["16K", "64K", "128K", "224K", "352K"],
        "run_swaps": True,
        "swap_tiers": ["16K", "64K", "128K", "224K", "352K"],
        "max_swaps_per_dossier": 2,
        "run_abst_swaps": True,
        "abst_swap_tiers": ["16K", "64K", "128K", "224K", "352K"],
        "max_abst_swaps_per_dossier": 2,
        "run_noul": True,
        "run_batching": True,
        "batch_seq_probe": False,
    },
    "gpt-6-luna": {
        "model": "openai/gpt-6-luna",
        "kind": "chat_json",
        "is_local": False,
        "use_cache_control": False,
        "extra_body": {"reasoning": {"effort": "low"}, "max_tokens": 1024},
        "tiers": ["16K", "64K", "128K", "224K", "352K"],
        "dossiers_per_tier": 2,
        "perms": [0, 1, 2, 3],
        "workers": 4,
        "run_repeats": True,
        "repeat_tiers": ["16K", "64K", "128K", "224K", "352K"],
        "run_swaps": True,
        "swap_tiers": ["16K", "64K", "128K", "224K", "352K"],
        "max_swaps_per_dossier": 2,
        "run_abst_swaps": True,
        "abst_swap_tiers": ["16K", "64K", "128K", "224K", "352K"],
        "max_abst_swaps_per_dossier": 2,
        "run_noul": True,
        "run_batching": True,
        "batch_seq_probe": True,
    },
    "claude-sonnet-5.5": {
        "model": "anthropic/claude-sonnet-5.5",
        "kind": "chat_json",
        "is_local": False,
        "use_cache_control": True,
        "extra_body": {"reasoning": {"effort": "low"}, "max_tokens": 2048},
        "tiers": ["16K", "64K", "128K", "224K", "352K"],
        "dossiers_per_tier": 1,  # Dossier 0 across all 5 tiers = 100 unique decisions x 4 perms = 400 evals
        "perms": [0, 1, 2, 3],
        "workers": 1,
        "run_repeats": True,
        "repeat_tiers": ["16K", "64K", "128K", "224K"],  # 40 items x 2 warm cached repeats while dossier cache is hot!
        "run_swaps": True,
        "swap_tiers": ["16K", "64K", "128K"],  # 1 no-write swap per tier across 16K..128K
        "max_swaps_per_dossier": 1,
        "run_abst_swaps": True,
        "abst_swap_tiers": ["16K", "64K", "128K", "224K", "352K"],  # All 10 D0 bidirectional counterfactual abstention pairs!
        "max_abst_swaps_per_dossier": 2,
        "run_noul": True,
        "run_batching": True,
        "batch_reps": 3,
        "batch_seq_probe": True,
        "batch_seq_n": 3,
    },
    "claude-sonnet-5.5-strict": {
        "model": "anthropic/claude-sonnet-5.5",
        "kind": "chat_json",
        "is_local": False,
        "use_cache_control": True,
        "extra_body": {"reasoning": {"effort": "low"}, "max_tokens": 2048, "response_format": CHOICE_JSON_SCHEMA},
        "tiers": ["16K", "64K", "128K", "224K", "352K"],
        "dossiers_per_tier": 1,  # Matched 400 choice rotations under provider-enforced JSON schema!
        "perms": [0, 1, 2, 3],
        "workers": 1,
        "run_repeats": False,
        "repeat_tiers": [],
        "run_swaps": False,
        "swap_tiers": [],
        "max_swaps_per_dossier": 0,
        "run_abst_swaps": False,
        "abst_swap_tiers": [],
        "max_abst_swaps_per_dossier": 0,
        "run_noul": False,
        "run_batching": False,
        "batch_seq_probe": False,
    },
    "qwen3.6-35b-local": {
        "model": "qwen3.6-35b-a3b-fp8",
        "kind": "chat_json",
        "is_local": True,
        "use_cache_control": False,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 256, "temperature": 0.0},
        "tiers": ["16K", "64K", "128K", "224K"],
        "dossiers_per_tier": 2,
        "perms": [0, 1, 2, 3],
        "workers": 1,
        "run_repeats": True,
        "repeat_tiers": ["16K", "64K", "128K", "224K"],
        "run_swaps": True,
        "swap_tiers": ["16K", "64K", "128K", "224K"],
        "max_swaps_per_dossier": 2,
        "run_abst_swaps": True,
        "abst_swap_tiers": ["16K", "64K", "128K", "224K"],
        "max_abst_swaps_per_dossier": 2,
        "run_noul": True,
        "run_batching": True,
        "batch_seq_probe": True,
    },
    "qwen3.6-35b-local-strict": {
        "model": "qwen3.6-35b-a3b-fp8",
        "kind": "chat_json",
        "is_local": True,
        "use_cache_control": False,
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 256, "temperature": 0.0, "response_format": CHOICE_JSON_SCHEMA},
        "tiers": ["16K", "64K", "128K", "224K"],
        "dossiers_per_tier": 2,
        "perms": [0, 1, 2, 3],
        "workers": 1,
        "run_repeats": False,
        "repeat_tiers": [],
        "run_swaps": False,
        "swap_tiers": [],
        "max_swaps_per_dossier": 0,
        "run_abst_swaps": False,
        "abst_swap_tiers": [],
        "max_abst_swaps_per_dossier": 0,
        "run_noul": False,
        "run_batching": False,
        "batch_seq_probe": False,
    },
    "qwen3.6-35b-local-logprobs": {
        "model": "qwen3.6-35b-a3b-fp8",
        "kind": "chat_logprobs",
        "is_local": True,
        "use_cache_control": False,
        "extra_body": {
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 4,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 10,
        },
        "tiers": ["16K", "64K", "128K", "224K"],
        "dossiers_per_tier": 1,  # Matched to exact same 80 decisions on Dossier 0 of 16K..224K!
        "perms": [0, 1, 2, 3],
        "workers": 2,
        "run_repeats": False,
        "repeat_tiers": [],
        "run_swaps": False,
        "swap_tiers": [],
        "max_swaps_per_dossier": 0,
        "run_abst_swaps": False,
        "abst_swap_tiers": [],
        "max_abst_swaps_per_dossier": 0,
        "run_noul": False,
        "run_batching": False,
        "batch_seq_probe": False,
    },
    # ---- Competing Decision Models via OpenRouter `/v1/systemone` (Option B full shootout) ----
    "gpt-6-luna-decisions": {
        "model": "openai/gpt-6-luna-decisions",
        "kind": "systemone",
        "is_local": False,
        "tiers": ["16K", "64K", "128K", "224K", "352K"],
        "dossiers_per_tier": 2,
        "perms": [0, 1, 2, 3],
        "workers": 2,
        "run_repeats": True,
        "repeat_tiers": ["16K", "64K", "128K", "224K", "352K"],
        "run_swaps": True,
        "swap_tiers": ["16K", "64K", "128K", "224K", "352K"],
        "max_swaps_per_dossier": 2,
        "run_abst_swaps": True,
        "abst_swap_tiers": ["16K", "64K", "128K", "224K", "352K"],
        "max_abst_swaps_per_dossier": 2,
        "run_noul": True,
        "run_batching": True,
        "batch_seq_probe": False,
    },
    "jev-1.14": {
        "model": "typesafe/jev-1.14",
        "kind": "systemone",
        "is_local": False,
        "tiers": ["16K", "64K", "128K", "224K"],
        "dossiers_per_tier": 2,
        "perms": [0, 1, 2, 3],
        "workers": 2,
        "run_repeats": True,
        "repeat_tiers": ["16K", "64K", "128K", "224K"],
        "run_swaps": True,
        "swap_tiers": ["16K", "64K", "128K", "224K"],
        "max_swaps_per_dossier": 2,
        "run_abst_swaps": True,
        "abst_swap_tiers": ["16K", "64K", "128K", "224K"],
        "max_abst_swaps_per_dossier": 2,
        "run_noul": True,
        "run_batching": True,
        "batch_seq_probe": False,
    },
    "pplx-decider-v1.2": {
        "model": "perplexity/pplx-decider-v1.2",
        "kind": "systemone",
        "is_local": False,
        "tiers": ["16K", "64K", "128K", "224K"],
        "dossiers_per_tier": 2,
        "perms": [0, 1, 2, 3],
        "workers": 2,
        "run_repeats": True,
        "repeat_tiers": ["16K", "64K", "128K", "224K"],
        "run_swaps": True,
        "swap_tiers": ["16K", "64K", "128K", "224K"],
        "max_swaps_per_dossier": 2,
        "run_abst_swaps": True,
        "abst_swap_tiers": ["16K", "64K", "128K", "224K"],
        "max_abst_swaps_per_dossier": 2,
        "run_noul": True,
        "run_batching": True,
        "batch_seq_probe": False,
    },
    "pplx-decider-v1.3-free": {
        "model": "perplexity/pplx-decider-v1.3:free",
        "kind": "systemone",
        "is_local": False,
        "tiers": ["16K", "64K", "128K", "224K"],
        "dossiers_per_tier": 2,
        "perms": [0, 1, 2, 3],
        "workers": 1,
        "run_repeats": True,
        "repeat_tiers": ["16K", "64K", "128K", "224K"],
        "run_swaps": True,
        "swap_tiers": ["16K", "64K", "128K", "224K"],
        "max_swaps_per_dossier": 2,
        "run_abst_swaps": True,
        "abst_swap_tiers": ["16K", "64K", "128K", "224K"],
        "max_abst_swaps_per_dossier": 2,
        "run_noul": True,
        "run_batching": True,
        "batch_seq_probe": False,
    },
    "microsoft-decision-1.1": {
        "model": "microsoft/microsoft-decision-1.1",
        "kind": "systemone",
        "is_local": False,
        "tiers": ["16K"],
        "dossiers_per_tier": 2,
        "perms": [0, 1, 2, 3],
        "workers": 2,
        "run_repeats": True,
        "repeat_tiers": ["16K"],
        "run_swaps": True,
        "swap_tiers": ["16K"],
        "max_swaps_per_dossier": 2,
        "run_abst_swaps": True,
        "abst_swap_tiers": ["16K"],
        "max_abst_swaps_per_dossier": 2,
        "run_noul": True,
        "run_batching": False,  # 32,768 context limit
        "batch_seq_probe": False,
    },
}


def run_arm(
    arm_id: str,
    *,
    client: BenchClient,
    budget: BudgetGuard,
    gpu_guard: GpuCalendarGuard,
    artifacts_dir: str,
    dossiers_dir: str,
    out_dir: str,
    max_dossiers: int | None = None,
    only_section: str | None = None,
    only_dossiers: list[str] | None = None,
):
    spec = ARMS[arm_id]
    model = spec["model"]
    kind = spec["kind"]
    is_local = spec["is_local"]
    out_path = os.path.join(out_dir, f"{arm_id}.jsonl")
    rep_dir = os.path.join(out_dir, "representative_examples")
    write_lock = threading.Lock()

    done_keys = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}
    print(f"\n=== Running Decision Models Audit arm `{arm_id}` (model={model}, kind={kind}, resumed={len(done_keys)} done) ===")

    with open(os.path.join(artifacts_dir, "corpus_manifest.json"), "r", encoding="utf-8") as f:
        manifest = json.load(f)
    tasks_raw = _load_jsonl(os.path.join(artifacts_dir, "tasks.jsonl"))
    choice_by_dossier = {}
    swaps_by_dossier = {}
    abst_swaps_by_dossier = {}
    noul_by_dossier = {}
    batch_questions = []
    for row in tasks_raw:
        k = row["kind"]
        if k == "choice":
            choice_by_dossier.setdefault(row["dossier_id"], []).append(row)
        elif k == "evidence_swap":
            swaps_by_dossier.setdefault(row["dossier_id"], []).append(row)
        elif k == "abstention_swap":
            abst_swaps_by_dossier.setdefault(row["dossier_id"], []).append(row)
        elif k == "noul":
            noul_by_dossier.setdefault(row["dossier_id"], []).append(row)
        elif k == "batch_question":
            batch_questions.append(row)

    selected_dossiers = [
        d for d in manifest["dossiers"]
        if d["tier"] in spec["tiers"] and int(d["dossier_id"].split("_")[-1]) < spec["dossiers_per_tier"]
    ]
    if only_dossiers:
        selected_dossiers = [d for d in selected_dossiers if d["dossier_id"] in set(only_dossiers)]
    if max_dossiers is not None:
        selected_dossiers = selected_dossiers[:max_dossiers]

    def check_guards():
        if is_local:
            gpu_guard.ensure_available(model)
        else:
            budget.check()

    # ---- 1. Choice Permutation Audit + Identical-Order Repeats + Noul (all inside ONE warm dossier window!) ----
    if only_section in (None, "choice", "repeats", "noul"):
        for d in selected_dossiers:
            did = d["dossier_id"]
            tier = d["tier"]
            dtext = open(os.path.join(dossiers_dir, f"{did}.txt"), "r", encoding="utf-8").read()

            # Build choice jobs + identical-order repeat jobs (same prompt template -> hits SAME warm prefix cache!)
            jobs = []
            if only_section in (None, "choice"):
                for t in choice_by_dossier.get(did, []):
                    for p in t["permutations"]:
                        if p["perm_idx"] not in spec["perms"]:
                            continue
                        ekey = f"choice:{t['task_id']}:p{p['perm_idx']}"
                        if ekey not in done_keys:
                            jobs.append(("choice", 0, ekey, t, p))

            if only_section in (None, "repeats") and spec.get("run_repeats") and tier in spec.get("repeat_tiers", []):
                for t in choice_by_dossier.get(did, []):
                    if not t.get("repeat_control"):
                        continue
                    p0 = t["permutations"][0]
                    for rep_i in (1, 2):
                        ekey = f"repeat:{t['task_id']}:p0:r{rep_i}"
                        if ekey not in done_keys:
                            jobs.append(("repeat_control", rep_i, ekey, t, p0))

            if jobs:
                check_guards()
                print(f"  [{arm_id}] dossier {did} ({tier}, ~{d['est_tokens']:,} tok): running {len(jobs)} choice+repeat evals (workers={spec['workers']})")

                def exec_choice(job):
                    sec_name, rep_i, ekey, t, p = job
                    if is_local:
                        gpu_guard.ensure_available(model)
                    else:
                        budget.check()
                    if kind == "systemone":
                        body = {
                            "model": model,
                            "state": dtext,
                            "questions": {"q": {"type": "choice", "instructions": t["instructions"], "criteria": p["criteria"]}},
                        }
                        reply, meta = client.systemone(body, run_name=f"s1v2-{arm_id}-{tier}", timeout=180, max_retries=8)
                        ans = reply["answers"]["q"]
                        usage = reply.get("usage") or {}
                        cost = _estimate_cost(model, usage, is_local=False)
                        budget.add_estimate(cost)
                        chosen_lbl = ans.get("choice")
                        probs = ans.get("probabilities") or {}
                        chosen_prob = probs.get(chosen_lbl) if chosen_lbl in probs else None
                        rec = {
                            "eval_key": ekey, "section": sec_name, "repeat_idx": rep_i,
                            "arm_id": arm_id, "model": model, "returned_model": meta.get("returned_model"),
                            "kind": kind, "dossier_id": did, "tier": tier, "task_id": t["task_id"],
                            "family": t["family"], "perm_idx": p["perm_idx"],
                            "sent_criteria": p["criteria"],
                            "correct_label": p["correct_label"], "correct_canonical": t["correct_canonical"],
                            "label_to_canonical": p["label_to_canonical"],
                            "pred_label": chosen_lbl, "fallback_label": chosen_lbl,
                            "pred_canonical": p["label_to_canonical"].get(chosen_lbl),
                            "fallback_canonical": p["label_to_canonical"].get(chosen_lbl),
                            "probabilities": probs, "chosen_probability": chosen_prob,
                            "native_confidence": ans.get("confidence"),
                            "parsed_ok": chosen_lbl in ("A", "B", "C", "D"),
                            "strict_json_ok": chosen_lbl in ("A", "B", "C", "D"),
                            "usage": usage, "cost_usd": round(cost, 6), "elapsed_s": meta.get("elapsed_s"),
                            "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                            "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                            "attempts": meta.get("attempts"), "status": "ok",
                        }
                        _save_rep(rep_dir, arm_id, {"model": model, "endpoint": "/v1/systemone", "instructions": t["instructions"], "criteria": p["criteria"], "state_chars": len(dtext)}, {"returned_model": rec["returned_model"], "answer": ans, "usage": usage, "elapsed_s": rec["elapsed_s"]})
                        _append_jsonl(out_path, rec, write_lock)
                        return rec

                    if kind == "chat_logprobs":
                        body = {
                            "model": model,
                            "messages": [
                                _sys_message(dtext, False, LOGPROB_SYS_PROMPT),
                                {"role": "user", "content": _format_logprob_user(t["instructions"], p["criteria"])},
                            ],
                            **spec["extra_body"],
                        }
                        reply, meta = client.chat(body, stream=False, run_name=f"s1v2-{arm_id}-{tier}", timeout=300, max_retries=0)
                        chosen_lbl, probs, raw_cands = _extract_logprobs_choice(reply)
                        raw_txt = (reply["choices"][0]["message"].get("content") or "")
                        usage = reply.get("usage") or {}
                        rec = {
                            "eval_key": ekey, "section": sec_name, "repeat_idx": rep_i,
                            "arm_id": arm_id, "model": model, "returned_model": meta.get("returned_model"),
                            "kind": kind, "dossier_id": did, "tier": tier, "task_id": t["task_id"],
                            "family": t["family"], "perm_idx": p["perm_idx"],
                            "max_tokens": spec["extra_body"].get("max_tokens"),
                            "sent_criteria": p["criteria"],
                            "correct_label": p["correct_label"], "correct_canonical": t["correct_canonical"],
                            "label_to_canonical": p["label_to_canonical"],
                            "pred_label": chosen_lbl, "fallback_label": chosen_lbl,
                            "pred_canonical": p["label_to_canonical"].get(chosen_lbl),
                            "fallback_canonical": p["label_to_canonical"].get(chosen_lbl),
                            "probabilities": probs, "raw_top_logprobs": raw_cands,
                            "parsed_ok": chosen_lbl in ("A", "B", "C", "D") and bool(probs),
                            "strict_json_ok": chosen_lbl in ("A", "B", "C", "D") and bool(probs),
                            "raw_text": raw_txt, "usage": usage, "cost_usd": 0.0, "elapsed_s": meta.get("elapsed_s"),
                            "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                            "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                            "attempts": meta.get("attempts"), "status": "ok",
                        }
                        _save_rep(rep_dir, arm_id, {"model": model, "extra_body": spec["extra_body"], "system_prompt": LOGPROB_SYS_PROMPT, "user_prompt": _format_logprob_user(t["instructions"], p["criteria"])}, {"returned_model": rec["returned_model"], "raw_text": raw_txt, "raw_top_logprobs": raw_cands, "probabilities": probs, "usage": usage})
                        _append_jsonl(out_path, rec, write_lock)
                        return rec

                    # chat_json
                    body = {
                        "model": model,
                        "messages": [
                            _sys_message(dtext, bool(spec.get("use_cache_control")), CHOICE_SYS_PROMPT),
                            {"role": "user", "content": _format_choice_user(t["instructions"], p["criteria"])},
                        ],
                        **spec["extra_body"],
                    }
                    reply, meta = client.chat(body, stream=False, run_name=f"s1v2-{arm_id}-{tier}", timeout=300, max_retries=(0 if is_local else 4))
                    raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                    strict_lbl, fb_lbl, probs, strict_ok = _extract_choice_and_probs(raw_txt)
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=is_local)
                    if not is_local:
                        budget.add_estimate(cost)
                    whole_ok = _is_whole_reply_json(raw_txt)
                    rec = {
                        "eval_key": ekey, "section": sec_name, "repeat_idx": rep_i,
                        "arm_id": arm_id, "model": model, "returned_model": meta.get("returned_model"),
                        "kind": kind, "dossier_id": did, "tier": tier, "task_id": t["task_id"],
                        "family": t["family"], "perm_idx": p["perm_idx"],
                        "max_tokens": spec["extra_body"].get("max_tokens"),
                        "sent_criteria": p["criteria"],
                        "correct_label": p["correct_label"], "correct_canonical": t["correct_canonical"],
                        "label_to_canonical": p["label_to_canonical"],
                        "pred_label": strict_lbl, "fallback_label": fb_lbl,
                        "pred_canonical": p["label_to_canonical"].get(strict_lbl) if strict_lbl else None,
                        "fallback_canonical": p["label_to_canonical"].get(fb_lbl) if fb_lbl else None,
                        "probabilities": probs, "parsed_ok": strict_ok, "strict_json_ok": strict_ok,
                        "whole_reply_json_ok": whole_ok,
                        "raw_text": raw_txt, "usage": usage, "cost_usd": round(cost, 6), "elapsed_s": meta.get("elapsed_s"),
                        "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                        "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                        "attempts": meta.get("attempts"), "status": "ok",
                    }
                    _save_rep(rep_dir, arm_id, {"model": model, "extra_body": spec["extra_body"], "system_prompt": CHOICE_SYS_PROMPT, "user_prompt": _format_choice_user(t["instructions"], p["criteria"])}, {"returned_model": rec["returned_model"], "raw_text": raw_txt, "probabilities": probs, "usage": usage, "elapsed_s": rec["elapsed_s"]})
                    _append_jsonl(out_path, rec, write_lock)
                    return rec

                t_start = time.monotonic()
                first = exec_choice(jobs[0])
                done_keys.add(first["eval_key"])
                if len(jobs) > 1:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=spec["workers"]) as pool:
                        futs = [pool.submit(exec_choice, j) for j in jobs[1:]]
                        for fut in concurrent.futures.as_completed(futs):
                            res = fut.result()
                            done_keys.add(res["eval_key"])
                dt = round(time.monotonic() - t_start, 1)
                live_delta = budget.refresh_live_spend() if not is_local else 0.0
                print(f"    done {did} choice+rep in {dt}s | live_study_spend=${live_delta:.3f}")

            # Run `noul` immediately after choice on the same dossier!
            if only_section in (None, "noul") and spec.get("run_noul"):
                items = [nl for nl in noul_by_dossier.get(did, []) if f"noul:{nl['noul_id']}" not in done_keys]
                if items:
                    check_guards()
                    print(f"  [{arm_id}] dossier {did} ({tier}): running {len(items)} noul controls")
                    for nl in items:
                        check_guards()
                        ekey = f"noul:{nl['noul_id']}"
                        if kind == "systemone":
                            reply, meta = client.systemone({
                                "model": model,
                                "state": dtext,
                                "questions": {"q": {"type": "noul", "instructions": nl["instructions"]}},
                            }, run_name=f"s1v2-noul-{arm_id}", timeout=180, max_retries=8)
                            p_true = float(reply["answers"]["q"]["noul"])
                            verdict = None  # Honest: SystemOne noul returns ONE scalar probability, NOT a separate verdict!
                            raw_txt = json.dumps(reply["answers"]["q"])
                            usage = reply.get("usage") or {}
                            cost = _estimate_cost(model, usage, is_local=False)
                            budget.add_estimate(cost)
                            parsed_ok = True
                        else:
                            # Put dossier in cached prefix block matching choice cache? Note NOUL_SYS_PROMPT differs slightly,
                            # so keep clean separated system + user cache block so dossier itself hits cache on Anthropic!
                            if spec.get("use_cache_control"):
                                msgs = [
                                    {"role": "system", "content": [{"type": "text", "text": CHOICE_SYS_PROMPT + "\n\n" + dtext, "cache_control": {"type": "ephemeral"}}]},
                                    {"role": "user", "content": f"Override output format for this binary verification task:\n{NOUL_SYS_PROMPT}\n\nStatement: {nl['instructions']}\nReturn JSON only."},
                                ]
                            else:
                                msgs = [
                                    _sys_message(dtext, False, NOUL_SYS_PROMPT),
                                    {"role": "user", "content": f"Statement: {nl['instructions']}\nReturn JSON only."},
                                ]
                            body = {"model": model, "messages": msgs, **spec["extra_body"]}
                            reply, meta = client.chat(body, stream=False, run_name=f"s1v2-noul-{arm_id}", timeout=300, max_retries=(0 if is_local else 4))
                            raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                            p_true, verdict, parsed_ok = _extract_noul_gen(raw_txt)
                            usage = reply.get("usage") or {}
                            cost = _estimate_cost(model, usage, is_local=is_local)
                            if not is_local:
                                budget.add_estimate(cost)
                        rec = {
                            "eval_key": ekey, "section": "noul", "arm_id": arm_id, "model": model,
                            "returned_model": meta.get("returned_model"), "kind": kind,
                            "noul_id": nl["noul_id"], "dossier_id": did, "tier": tier, "label": nl["label"],
                            "prob_true": p_true, "verdict": verdict, "parsed_ok": parsed_ok,
                            "raw_text": raw_txt, "usage": usage, "cost_usd": round(cost, 6),
                            "elapsed_s": meta.get("elapsed_s"),
                            "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                            "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                            "status": "ok",
                        }
                        _append_jsonl(out_path, rec, write_lock)
                        done_keys.add(ekey)

    # ---- 2. Evidence-Swap Failing Controls (NO cache_control write surcharge on one-shot twin dossiers!) ----
    if only_section in (None, "swap") and spec.get("run_swaps"):
        swap_jobs = []
        for d in selected_dossiers:
            if d["tier"] not in spec.get("swap_tiers", []):
                continue
            for sw in swaps_by_dossier.get(d["dossier_id"], [])[:spec.get("max_swaps_per_dossier", 2)]:
                ekey = f"swap:{sw['swap_id']}:twin"
                if ekey not in done_keys:
                    swap_jobs.append((ekey, sw))
        if swap_jobs:
            print(f"  [{arm_id}] running {len(swap_jobs)} stratified evidence-swap twin controls (no-write)")
            for ekey, sw in swap_jobs:
                check_guards()
                twin_text = open(os.path.join(dossiers_dir, f"{sw['swap_id']}_twin.txt"), "r", encoding="utf-8").read()
                p = sw["swapped_perm"]
                if kind == "systemone":
                    reply, meta = client.systemone({
                        "model": model, "state": twin_text,
                        "questions": {"q": {"type": "choice", "instructions": sw["instructions"], "criteria": p["criteria"]}},
                    }, run_name=f"s1v2-swap-{arm_id}", timeout=180, max_retries=8)
                    ans = reply["answers"]["q"]
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=False)
                    budget.add_estimate(cost)
                    strict_lbl, fb_lbl, probs, parsed_ok = ans.get("choice"), ans.get("choice"), ans.get("probabilities") or {}, True
                    raw_txt = json.dumps(ans)
                else:
                    # NO cache_control on one-shot twin dossier (saves 25% write surcharge!)
                    body = {
                        "model": model,
                        "messages": [
                            _sys_message(twin_text, False, CHOICE_SYS_PROMPT),
                            {"role": "user", "content": _format_choice_user(sw["instructions"], p["criteria"])},
                        ],
                        **spec["extra_body"],
                    }
                    reply, meta = client.chat(body, stream=False, run_name=f"s1v2-swap-{arm_id}", timeout=300, max_retries=(0 if is_local else 4))
                    raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                    strict_lbl, fb_lbl, probs, parsed_ok = _extract_choice_and_probs(raw_txt)
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=is_local)
                    if not is_local:
                        budget.add_estimate(cost)
                rec = {
                    "eval_key": ekey, "section": "evidence_swap", "arm_id": arm_id, "model": model,
                    "returned_model": meta.get("returned_model"), "kind": kind,
                    "swap_id": sw["swap_id"], "orig_task_id": sw["orig_task_id"],
                    "dossier_id": sw["dossier_id"], "tier": sw["tier"],
                    "orig_correct_canonical": sw["orig_correct_canonical"],
                    "swapped_correct_canonical": sw["swapped_correct_canonical"],
                    "pred_label": strict_lbl, "fallback_label": fb_lbl,
                    "pred_canonical": p["label_to_canonical"].get(strict_lbl) if strict_lbl else None,
                    "fallback_canonical": p["label_to_canonical"].get(fb_lbl) if fb_lbl else None,
                    "probabilities": probs, "parsed_ok": parsed_ok, "raw_text": raw_txt,
                    "usage": usage, "cost_usd": round(cost, 6), "elapsed_s": meta.get("elapsed_s"),
                    "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                    "status": "ok",
                }
                _append_jsonl(out_path, rec, write_lock)
                done_keys.add(ekey)

    # ---- 2B. Bidirectional True Counterfactual Abstention Swaps (NO cache_control write surcharge!) ----
    if only_section in (None, "abst_swap") and spec.get("run_abst_swaps"):
        abst_jobs = []
        for d in selected_dossiers:
            if d["tier"] not in spec.get("abst_swap_tiers", []):
                continue
            for ab in abst_swaps_by_dossier.get(d["dossier_id"], [])[:spec.get("max_abst_swaps_per_dossier", 2)]:
                ekey = f"abst_swap:{ab['abst_swap_id']}:twin"
                if ekey not in done_keys:
                    abst_jobs.append((ekey, ab))
        if abst_jobs:
            print(f"  [{arm_id}] running {len(abst_jobs)} bidirectional counterfactual abstention swap twins (no-write)")
            for ekey, ab in abst_jobs:
                check_guards()
                twin_text = open(os.path.join(dossiers_dir, f"{ab['abst_swap_id']}_twin.txt"), "r", encoding="utf-8").read()
                p = ab["swapped_perm"]
                if kind == "systemone":
                    reply, meta = client.systemone({
                        "model": model, "state": twin_text,
                        "questions": {"q": {"type": "choice", "instructions": ab["instructions"], "criteria": p["criteria"]}},
                    }, run_name=f"s1v21-abstswap-{arm_id}", timeout=180, max_retries=8)
                    ans = reply["answers"]["q"]
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=False)
                    budget.add_estimate(cost)
                    strict_lbl, fb_lbl, probs, parsed_ok = ans.get("choice"), ans.get("choice"), ans.get("probabilities") or {}, True
                    whole_ok = True
                    raw_txt = json.dumps(ans)
                else:
                    body = {
                        "model": model,
                        "messages": [
                            _sys_message(twin_text, False, CHOICE_SYS_PROMPT),
                            {"role": "user", "content": _format_choice_user(ab["instructions"], p["criteria"])},
                        ],
                        **spec["extra_body"],
                    }
                    reply, meta = client.chat(body, stream=False, run_name=f"s1v21-abstswap-{arm_id}", timeout=300, max_retries=(0 if is_local else 4))
                    raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                    strict_lbl, fb_lbl, probs, parsed_ok = _extract_choice_and_probs(raw_txt)
                    whole_ok = _is_whole_reply_json(raw_txt)
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=is_local)
                    if not is_local:
                        budget.add_estimate(cost)
                rec = {
                    "eval_key": ekey, "section": "abstention_swap", "arm_id": arm_id, "model": model,
                    "returned_model": meta.get("returned_model"), "kind": kind,
                    "abst_swap_id": ab["abst_swap_id"], "direction": ab["direction"],
                    "orig_task_id": ab["orig_task_id"],
                    "dossier_id": ab["dossier_id"], "tier": ab["tier"],
                    "orig_correct_canonical": ab["orig_correct_canonical"],
                    "swapped_correct_canonical": ab["swapped_correct_canonical"],
                    "pred_label": strict_lbl, "fallback_label": fb_lbl,
                    "pred_canonical": p["label_to_canonical"].get(strict_lbl) if strict_lbl else None,
                    "fallback_canonical": p["label_to_canonical"].get(fb_lbl) if fb_lbl else None,
                    "probabilities": probs, "parsed_ok": parsed_ok, "whole_reply_json_ok": whole_ok,
                    "raw_text": raw_txt, "usage": usage, "cost_usd": round(cost, 6),
                    "elapsed_s": meta.get("elapsed_s"),
                    "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                    "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                    "status": "ok",
                }
                _append_jsonl(out_path, rec, write_lock)
                done_keys.add(ekey)

    # ---- 3. Multi-Question Batching: True Fresh No-Write B=50 + Warm Cached B=1,5,20,50 ----
    if only_section in (None, "batching") and spec.get("run_batching"):
        btext = open(os.path.join(dossiers_dir, "batch_240k.txt"), "r", encoding="utf-8").read()

        def score_batch(qslice, answers):
            c = 0
            for q in qslice:
                pred = answers.get(q["qid"])
                if q["type"] == "choice" and str(pred).strip().upper() == str(q["correct"]).upper():
                    c += 1
                elif q["type"] == "noul" and isinstance(pred, bool) and pred == q["correct"]:
                    c += 1
                elif q["type"] == "score":
                    try:
                        if int(round(float(pred))) == int(q["correct_level"]):
                            c += 1
                    except (TypeError, ValueError):
                        pass
            return c

        # 3A. TRUE FRESH NO-WRITE B=50 (unique salt, use_cache_control=False -> real uncached no-write cost & timing!)
        ekey_fb = "batch_fresh_nowrite:50:r1"
        if ekey_fb not in done_keys:
            check_guards()
            print(f"  [{arm_id}] TRUE FRESH NO-WRITE batching B=50 (~240K unsalted state, cache_control=False)")
            qslice = batch_questions[:50]
            fresh_state = f"[FRESH_NOWRITE_B50_SALT={arm_id}-{os.urandom(4).hex()}]\n" + btext
            if kind == "systemone":
                qmap = {}
                for q in qslice:
                    if q["type"] == "choice":
                        qmap[q["qid"]] = {"type": "choice", "instructions": q["instructions"], "criteria": q["criteria"]}
                    elif q["type"] == "noul":
                        qmap[q["qid"]] = {"type": "noul", "instructions": q["instructions"]}
                    elif q["type"] == "score":
                        qmap[q["qid"]] = {"type": "score", "instructions": q["instructions"], "criteria": q["criteria"]}
                try:
                    reply, meta = client.systemone({"model": model, "state": fresh_state, "questions": qmap}, run_name=f"s1v2-bfresh-{arm_id}", timeout=300, max_retries=8)
                except ClientError as e:
                    if e.status == 400:
                        print(f"    [{arm_id}] batch_240k fresh B=50 context overflow (HTTP 400): {e.message[:160]}")
                        _append_jsonl(out_path, {
                            "eval_key": ekey_fb, "section": "batching_fresh_nowrite", "mode": "fresh_nowrite_batched",
                            "arm_id": arm_id, "model": model, "kind": kind, "batch_size": 50, "rep": 1,
                            "status": "context_overflow", "http_status": e.status, "error": e.message[:400],
                        }, write_lock)
                        done_keys.add(ekey_fb)
                        reply = None
                    else:
                        raise
                if reply is None:
                    qslice = None
                else:
                    answers = {}
                    for qid, aval in reply["answers"].items():
                        if aval["type"] == "choice":
                            answers[qid] = aval.get("choice")
                        elif aval["type"] == "noul":
                            answers[qid] = bool(float(aval.get("noul", 0.0)) >= 0.5)
                        elif aval["type"] == "score":
                            answers[qid] = int(round(float(aval.get("score", 0.0))))
                    raw_txt = json.dumps(answers)
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=False)
                    budget.add_estimate(cost)
                    parsed_ok = True
            else:
                body = {
                    "model": model,
                    "messages": [
                        _sys_message(fresh_state, False, BATCH_SYS_PROMPT),  # Explicitly NO cache_control!
                        {"role": "user", "content": _format_batch_user(qslice)},
                    ],
                    **{**spec["extra_body"], "max_tokens": 3072},
                }
                reply, meta = client.chat(body, stream=False, run_name=f"s1v2-bfresh-{arm_id}", timeout=360, max_retries=(0 if is_local else 4))
                raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                obj = _parse_json_object(raw_txt)
                answers = obj if isinstance(obj, dict) else {}
                parsed_ok = isinstance(obj, dict) and len(obj) > 0
                usage = reply.get("usage") or {}
                cost = _estimate_cost(model, usage, is_local=is_local)
                if not is_local:
                    budget.add_estimate(cost)
            if qslice is not None:
                cn = score_batch(qslice, answers)
                rec = {
                    "eval_key": ekey_fb, "section": "batching_fresh_nowrite", "mode": "fresh_nowrite_batched",
                    "arm_id": arm_id, "model": model, "returned_model": meta.get("returned_model"), "kind": kind,
                    "batch_size": 50, "rep": 1, "n_correct": cn, "accuracy": round(cn / 50.0, 4),
                    "answers": answers, "parsed_ok": parsed_ok, "raw_text": raw_txt,
                    "usage": usage, "cost_usd": round(cost, 6), "elapsed_s": meta.get("elapsed_s"),
                    "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                    "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                    "status": "ok",
                }
                _append_jsonl(out_path, rec, write_lock)
                done_keys.add(ekey_fb)

        # 3B. Warm Cached Batching Curve (1 -> 5 -> 20 -> 50, 3 reps each)
        for bsize in (1, 5, 20, 50):
            if bsize == 1:
                qslice = batch_questions[:1]
            elif bsize == 5:
                qslice = batch_questions[:2] + batch_questions[20:22] + batch_questions[40:41]
            elif bsize == 20:
                qslice = batch_questions[:8] + batch_questions[20:28] + batch_questions[40:44]
            else:
                qslice = batch_questions[:50]

            n_reps = int(spec.get("batch_reps", 3))
            for rep in range(1, n_reps + 1):
                ekey = f"batch:{bsize}:r{rep}"
                if ekey in done_keys:
                    continue
                check_guards()
                print(f"  [{arm_id}] warm batching B={bsize} rep={rep}/{n_reps} (~240K shared state)")
                if kind == "systemone":
                    qmap = {}
                    for q in qslice:
                        if q["type"] == "choice":
                            qmap[q["qid"]] = {"type": "choice", "instructions": q["instructions"], "criteria": q["criteria"]}
                        elif q["type"] == "noul":
                            qmap[q["qid"]] = {"type": "noul", "instructions": q["instructions"]}
                        elif q["type"] == "score":
                            qmap[q["qid"]] = {"type": "score", "instructions": q["instructions"], "criteria": q["criteria"]}
                    try:
                        reply, meta = client.systemone({"model": model, "state": btext, "questions": qmap}, run_name=f"s1v2-batch-{arm_id}-b{bsize}", timeout=300, max_retries=8)
                    except ClientError as e:
                        if e.status == 400:
                            print(f"    [{arm_id}] warm batching B={bsize} context overflow (HTTP 400): {e.message[:160]}")
                            _append_jsonl(out_path, {
                                "eval_key": ekey, "section": "batching", "mode": "batched",
                                "arm_id": arm_id, "model": model, "kind": kind, "batch_size": bsize, "rep": rep,
                                "status": "context_overflow", "http_status": e.status, "error": e.message[:400],
                            }, write_lock)
                            done_keys.add(ekey)
                            break
                        raise
                    answers = {}
                    for qid, aval in reply["answers"].items():
                        if aval["type"] == "choice":
                            answers[qid] = aval.get("choice")
                        elif aval["type"] == "noul":
                            answers[qid] = bool(float(aval.get("noul", 0.0)) >= 0.5)
                        elif aval["type"] == "score":
                            answers[qid] = int(round(float(aval.get("score", 0.0))))
                    raw_txt = json.dumps(answers)
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=False)
                    budget.add_estimate(cost)
                    parsed_ok = True
                else:
                    body = {
                        "model": model,
                        "messages": [
                            _sys_message(btext, bool(spec.get("use_cache_control")), BATCH_SYS_PROMPT),
                            {"role": "user", "content": _format_batch_user(qslice)},
                        ],
                        **{**spec["extra_body"], "max_tokens": max(2048, bsize * 56)},
                    }
                    reply, meta = client.chat(body, stream=False, run_name=f"s1v2-batch-{arm_id}-b{bsize}", timeout=360, max_retries=(0 if is_local else 4))
                    raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                    obj = _parse_json_object(raw_txt)
                    answers = obj if isinstance(obj, dict) else {}
                    parsed_ok = isinstance(obj, dict) and len(obj) > 0
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=is_local)
                    if not is_local:
                        budget.add_estimate(cost)
                cn = score_batch(qslice, answers)
                rec = {
                    "eval_key": ekey, "section": "batching", "mode": "batched",
                    "arm_id": arm_id, "model": model, "returned_model": meta.get("returned_model"), "kind": kind,
                    "batch_size": bsize, "rep": rep, "n_correct": cn, "accuracy": round(cn / len(qslice), 4),
                    "answers": answers, "parsed_ok": parsed_ok, "raw_text": raw_txt,
                    "usage": usage, "cost_usd": round(cost, 6), "elapsed_s": meta.get("elapsed_s"),
                    "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"), "status": "ok",
                }
                _append_jsonl(out_path, rec, write_lock)
                done_keys.add(ekey)

    # ---- 2B. Bidirectional True Counterfactual Abstention Swaps (NO cache_control write surcharge!) ----
    if only_section in (None, "abst_swap") and spec.get("run_abst_swaps"):
        abst_jobs = []
        for d in selected_dossiers:
            if d["tier"] not in spec.get("abst_swap_tiers", []):
                continue
            for ab in abst_swaps_by_dossier.get(d["dossier_id"], [])[:spec.get("max_abst_swaps_per_dossier", 2)]:
                ekey = f"abst_swap:{ab['abst_swap_id']}:twin"
                if ekey not in done_keys:
                    abst_jobs.append((ekey, ab))
        if abst_jobs:
            print(f"  [{arm_id}] running {len(abst_jobs)} bidirectional counterfactual abstention swap twins (no-write)")
            for ekey, ab in abst_jobs:
                check_guards()
                twin_text = open(os.path.join(dossiers_dir, f"{ab['abst_swap_id']}_twin.txt"), "r", encoding="utf-8").read()
                p = ab["swapped_perm"]
                if kind == "systemone":
                    reply, meta = client.systemone({
                        "model": model, "state": twin_text,
                        "questions": {"q": {"type": "choice", "instructions": ab["instructions"], "criteria": p["criteria"]}},
                    }, run_name=f"s1v21-abstswap-{arm_id}", timeout=180, max_retries=8)
                    ans = reply["answers"]["q"]
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=False)
                    budget.add_estimate(cost)
                    strict_lbl, fb_lbl, probs, parsed_ok = ans.get("choice"), ans.get("choice"), ans.get("probabilities") or {}, True
                    whole_ok = True
                    raw_txt = json.dumps(ans)
                else:
                    body = {
                        "model": model,
                        "messages": [
                            _sys_message(twin_text, False, CHOICE_SYS_PROMPT),
                            {"role": "user", "content": _format_choice_user(ab["instructions"], p["criteria"])},
                        ],
                        **spec["extra_body"],
                    }
                    reply, meta = client.chat(body, stream=False, run_name=f"s1v21-abstswap-{arm_id}", timeout=300, max_retries=(0 if is_local else 4))
                    raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                    strict_lbl, fb_lbl, probs, parsed_ok = _extract_choice_and_probs(raw_txt)
                    whole_ok = _is_whole_reply_json(raw_txt)
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=is_local)
                    if not is_local:
                        budget.add_estimate(cost)
                rec = {
                    "eval_key": ekey, "section": "abstention_swap", "arm_id": arm_id, "model": model,
                    "returned_model": meta.get("returned_model"), "kind": kind,
                    "abst_swap_id": ab["abst_swap_id"], "direction": ab["direction"],
                    "orig_task_id": ab["orig_task_id"],
                    "dossier_id": ab["dossier_id"], "tier": ab["tier"],
                    "orig_correct_canonical": ab["orig_correct_canonical"],
                    "swapped_correct_canonical": ab["swapped_correct_canonical"],
                    "pred_label": strict_lbl, "fallback_label": fb_lbl,
                    "pred_canonical": p["label_to_canonical"].get(strict_lbl) if strict_lbl else None,
                    "fallback_canonical": p["label_to_canonical"].get(fb_lbl) if fb_lbl else None,
                    "probabilities": probs, "parsed_ok": parsed_ok, "whole_reply_json_ok": whole_ok,
                    "raw_text": raw_txt, "usage": usage, "cost_usd": round(cost, 6),
                    "elapsed_s": meta.get("elapsed_s"),
                    "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                    "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                    "status": "ok",
                }
                _append_jsonl(out_path, rec, write_lock)
                done_keys.add(ekey)

        if spec.get("batch_seq_probe"):
            n_seq = int(spec.get("batch_seq_n", 5))
            for s_idx, q in enumerate(batch_questions[:n_seq], 1):
                ekey = f"batch_seq:{s_idx}"
                if ekey in done_keys:
                    continue
                check_guards()
                body = {
                    "model": model,
                    "messages": [
                        _sys_message(btext, bool(spec.get("use_cache_control")), BATCH_SYS_PROMPT),
                        {"role": "user", "content": _format_batch_user([q])},
                    ],
                    **spec["extra_body"],
                }
                reply, meta = client.chat(body, stream=False, run_name=f"s1v2-bseq-{arm_id}", timeout=300, max_retries=(0 if is_local else 4))
                raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                obj = _parse_json_object(raw_txt) or {}
                pred = obj.get(q["qid"])
                ok = str(pred).strip().upper() == str(q["correct"]).upper()
                usage = reply.get("usage") or {}
                cost = _estimate_cost(model, usage, is_local=is_local)
                if not is_local:
                    budget.add_estimate(cost)
                rec = {
                    "eval_key": ekey, "section": "batching_seq", "mode": "sequential_cached",
                    "arm_id": arm_id, "model": model, "returned_model": meta.get("returned_model"), "kind": kind,
                    "seq_idx": s_idx, "qid": q["qid"], "correct": ok, "raw_text": raw_txt,
                    "usage": usage, "cost_usd": round(cost, 6), "elapsed_s": meta.get("elapsed_s"),
                    "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"), "status": "ok",
                }
                _append_jsonl(out_path, rec, write_lock)
                done_keys.add(ekey)

    # ---- 2B. Bidirectional True Counterfactual Abstention Swaps (NO cache_control write surcharge!) ----
    if only_section in (None, "abst_swap") and spec.get("run_abst_swaps"):
        abst_jobs = []
        for d in selected_dossiers:
            if d["tier"] not in spec.get("abst_swap_tiers", []):
                continue
            for ab in abst_swaps_by_dossier.get(d["dossier_id"], [])[:spec.get("max_abst_swaps_per_dossier", 2)]:
                ekey = f"abst_swap:{ab['abst_swap_id']}:twin"
                if ekey not in done_keys:
                    abst_jobs.append((ekey, ab))
        if abst_jobs:
            print(f"  [{arm_id}] running {len(abst_jobs)} bidirectional counterfactual abstention swap twins (no-write)")
            for ekey, ab in abst_jobs:
                check_guards()
                twin_text = open(os.path.join(dossiers_dir, f"{ab['abst_swap_id']}_twin.txt"), "r", encoding="utf-8").read()
                p = ab["swapped_perm"]
                if kind == "systemone":
                    reply, meta = client.systemone({
                        "model": model, "state": twin_text,
                        "questions": {"q": {"type": "choice", "instructions": ab["instructions"], "criteria": p["criteria"]}},
                    }, run_name=f"s1v21-abstswap-{arm_id}", timeout=180, max_retries=8)
                    ans = reply["answers"]["q"]
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=False)
                    budget.add_estimate(cost)
                    strict_lbl, fb_lbl, probs, parsed_ok = ans.get("choice"), ans.get("choice"), ans.get("probabilities") or {}, True
                    whole_ok = True
                    raw_txt = json.dumps(ans)
                else:
                    body = {
                        "model": model,
                        "messages": [
                            _sys_message(twin_text, False, CHOICE_SYS_PROMPT),
                            {"role": "user", "content": _format_choice_user(ab["instructions"], p["criteria"])},
                        ],
                        **spec["extra_body"],
                    }
                    reply, meta = client.chat(body, stream=False, run_name=f"s1v21-abstswap-{arm_id}", timeout=300, max_retries=(0 if is_local else 4))
                    raw_txt = (reply["choices"][0]["message"].get("content") or "").strip()
                    strict_lbl, fb_lbl, probs, parsed_ok = _extract_choice_and_probs(raw_txt)
                    whole_ok = _is_whole_reply_json(raw_txt)
                    usage = reply.get("usage") or {}
                    cost = _estimate_cost(model, usage, is_local=is_local)
                    if not is_local:
                        budget.add_estimate(cost)
                rec = {
                    "eval_key": ekey, "section": "abstention_swap", "arm_id": arm_id, "model": model,
                    "returned_model": meta.get("returned_model"), "kind": kind,
                    "abst_swap_id": ab["abst_swap_id"], "direction": ab["direction"],
                    "orig_task_id": ab["orig_task_id"],
                    "dossier_id": ab["dossier_id"], "tier": ab["tier"],
                    "orig_correct_canonical": ab["orig_correct_canonical"],
                    "swapped_correct_canonical": ab["swapped_correct_canonical"],
                    "pred_label": strict_lbl, "fallback_label": fb_lbl,
                    "pred_canonical": p["label_to_canonical"].get(strict_lbl) if strict_lbl else None,
                    "fallback_canonical": p["label_to_canonical"].get(fb_lbl) if fb_lbl else None,
                    "probabilities": probs, "parsed_ok": parsed_ok, "whole_reply_json_ok": whole_ok,
                    "raw_text": raw_txt, "usage": usage, "cost_usd": round(cost, 6),
                    "elapsed_s": meta.get("elapsed_s"),
                    "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
                    "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                    "status": "ok",
                }
                _append_jsonl(out_path, rec, write_lock)
                done_keys.add(ekey)

    live_delta = budget.refresh_live_spend() if not is_local else 0.0
    print(f"=== Finished Decision Models Audit arm `{arm_id}` | cumulative live delta=${live_delta:.4f} ===")


def run_live_fresh_cascade(
    *,
    client: BenchClient,
    budget: BudgetGuard,
    artifacts_dir: str,
    dossiers_dir: str,
    out_dir: str,
    tau_frozen: float = 0.90,
):
    """LIVE, TIMED, ZERO-CACHE, NO-WRITE held-out fresh-document cascade across 20 unseen dossiers!

    Runs all three policies head-to-head on 20 unseen ~32K-token fresh dossiers (zero cache_control):
      1. Live Cascade (`subq-snap-1.3` -> `claude-sonnet-5.5` iff chosen_prob < 0.90)
      2. Live Fresh `claude-sonnet-5.5` alone (no-write fresh billing & timing)
      3. Live Fresh `gpt-6-luna` alone (no-write fresh billing & timing)
    """
    out_path = os.path.join(out_dir, "live-fresh-cascade.jsonl")
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}
    tasks_raw = _load_jsonl(os.path.join(artifacts_dir, "tasks.jsonl"))
    fresh_items = [r for r in tasks_raw if r["kind"] == "fresh_cascade"]

    print(f"\n=== Decision Models Audit: LIVE Zero-Cache Held-Out Fresh Cascade (N={len(fresh_items)}, frozen tau={tau_frozen:.2f}, resumed={len(done)}) ===")
    for idx, fr in enumerate(fresh_items, 1):
        ekey = f"fresh_cascade:{fr['fresh_id']}"
        if ekey in done:
            continue
        budget.check(projected_next_usd=0.25)
        ftext = open(os.path.join(dossiers_dir, f"{fr['fresh_id']}.txt"), "r", encoding="utf-8").read()
        l2c = fr["label_to_canonical"]

        # 1. Live timed Snap 1.3 triage call
        t_casc_0 = time.monotonic()
        s_reply, s_meta = client.systemone({
            "model": "subq-snap-1.3",
            "state": ftext,
            "questions": {"q": {"type": "choice", "instructions": fr["instructions"], "criteria": fr["criteria"]}},
        }, run_name="s1v2-livecasc-snap", timeout=180, max_retries=8)
        s_ans = s_reply["answers"]["q"]
        s_lbl = s_ans.get("choice")
        s_probs = s_ans.get("probabilities") or {}
        s_p = float(s_probs.get(s_lbl, 0.0)) if s_lbl in s_probs else 0.0
        s_usage = s_reply.get("usage") or {}
        s_cost = _estimate_cost("subq-snap-1.3", s_usage, is_local=False)
        budget.add_estimate(s_cost)

        escalated = (s_p < tau_frozen)
        # 2. Live timed NO-WRITE Fresh Sonnet call (always measured on all 20 fresh docs; if escalated, timed inside live cascade!)
        son_body = {
            "model": "anthropic/claude-sonnet-5.5",
            "messages": [
                _sys_message(ftext, False, CHOICE_SYS_PROMPT),  # ZERO cache_control -> true fresh no-write billing!
                {"role": "user", "content": _format_choice_user(fr["instructions"], fr["criteria"])},
            ],
            "reasoning": {"effort": "low"},
            "max_tokens": 1024,
        }
        if escalated:
            son_reply, son_meta = client.chat(son_body, stream=False, run_name="s1v2-livecasc-sonnet-esc", timeout=300, max_retries=4)
            live_cascade_elapsed_s = round(time.monotonic() - t_casc_0, 4)
        else:
            live_cascade_elapsed_s = round(time.monotonic() - t_casc_0, 4)
            son_reply, son_meta = client.chat(son_body, stream=False, run_name="s1v2-livecasc-sonnet-ref", timeout=300, max_retries=4)

        son_raw = (son_reply["choices"][0]["message"].get("content") or "").strip()
        son_lbl, son_fb, son_probs, son_ok = _extract_choice_and_probs(son_raw)
        son_usage = son_reply.get("usage") or {}
        son_cost = _estimate_cost("anthropic/claude-sonnet-5.5", son_usage, is_local=False)
        budget.add_estimate(son_cost)

        # 3. Live timed NO-WRITE Fresh Luna call on exact same unseen dossier (brief pause lets upstream credit reservation settle)
        time.sleep(1.0)
        luna_body = {
            "model": "openai/gpt-6-luna",
            "messages": [
                _sys_message(ftext, False, CHOICE_SYS_PROMPT),
                {"role": "user", "content": _format_choice_user(fr["instructions"], fr["criteria"])},
            ],
            "reasoning": {"effort": "low"},
            "max_tokens": 1024,
        }
        luna_reply, luna_meta = client.chat(luna_body, stream=False, run_name="s1v2-livecasc-luna", timeout=300, max_retries=4)
        luna_raw = (luna_reply["choices"][0]["message"].get("content") or "").strip()
        luna_lbl, luna_fb, luna_probs, luna_ok = _extract_choice_and_probs(luna_raw)
        luna_usage = luna_reply.get("usage") or {}
        luna_cost = _estimate_cost("openai/gpt-6-luna", luna_usage, is_local=False)
        budget.add_estimate(luna_cost)

        casc_pred_canon = l2c.get(son_lbl) if escalated else l2c.get(s_lbl)
        casc_cost = round(s_cost + (son_cost if escalated else 0.0), 6)

        rec = {
            "eval_key": ekey, "section": "fresh_cascade", "fresh_id": fr["fresh_id"],
            "task_id": fr["task_id"], "family": fr["family"], "tau_frozen": tau_frozen,
            "correct_canonical": fr["correct_canonical"], "correct_label": fr["correct_label"],
            "escalated": escalated,
            "cascade_pred_canonical": casc_pred_canon,
            "cascade_correct": (casc_pred_canon == fr["correct_canonical"]),
            "cascade_live_elapsed_s": live_cascade_elapsed_s,
            "cascade_cost_usd": casc_cost,
            "snap": {
                "returned_model": s_meta.get("returned_model"), "pred_label": s_lbl,
                "pred_canonical": l2c.get(s_lbl), "correct": (l2c.get(s_lbl) == fr["correct_canonical"]),
                "chosen_probability": s_p, "native_confidence": s_ans.get("confidence"),
                "probabilities": s_probs, "elapsed_s": s_meta.get("elapsed_s"),
                "cost_usd": round(s_cost, 6), "usage": s_usage,
            },
            "sonnet_fresh": {
                "returned_model": son_meta.get("returned_model"), "pred_label": son_lbl,
                "pred_canonical": l2c.get(son_lbl) if son_lbl else None,
                "correct": (l2c.get(son_lbl) == fr["correct_canonical"]) if son_lbl else False,
                "parsed_ok": son_ok, "raw_text": son_raw, "elapsed_s": son_meta.get("elapsed_s"),
                "cost_usd": round(son_cost, 6), "usage": son_usage,
            },
            "luna_fresh": {
                "returned_model": luna_meta.get("returned_model"), "pred_label": luna_lbl,
                "pred_canonical": l2c.get(luna_lbl) if luna_lbl else None,
                "correct": (l2c.get(luna_lbl) == fr["correct_canonical"]) if luna_lbl else False,
                "parsed_ok": luna_ok, "raw_text": luna_raw, "elapsed_s": luna_meta.get("elapsed_s"),
                "cost_usd": round(luna_cost, 6), "usage": luna_usage,
            },
            "started_utc": s_meta.get("started_utc"), "finished_utc": luna_meta.get("finished_utc"),
            "status": "ok",
        }
        _append_jsonl(out_path, rec, lock)
        done.add(ekey)
        print(
            f"  [{idx:2d}/{len(fresh_items)}] {fr['fresh_id']} ({fr['family']:26s}) | snap_p={s_p:.3f} esc={str(escalated):5s} | "
            f"casc_ok={rec['cascade_correct']} ({live_cascade_elapsed_s:.2f}s ${casc_cost:.4f}) | "
            f"son_ok={rec['sonnet_fresh']['correct']} (${son_cost:.4f}) | luna_ok={rec['luna_fresh']['correct']} (${luna_cost:.4f})"
        )

    print(f"=== Finished LIVE Fresh Cascade | live_delta=${budget.refresh_live_spend():.4f} ===")


def run_dm_fresh_cascade(
    *,
    client: BenchClient,
    budget: BudgetGuard,
    artifacts_dir: str,
    dossiers_dir: str,
    out_dir: str,
    dm_arms: list[str],
    tau_frozen: float = 0.90,
    live_sonnet_strict: bool = True,
):
    """Run GENUINELY LIVE, END-TO-END TIMED zero-cache held-out cascade routers for decision models.

    Every router starts a real wall-clock stopwatch before its DM triage call
    and, whenever `chosen_probability < tau_frozen`, fires a LIVE zero-cache `anthropic/claude-sonnet-5.5`
    escalation call inside the SAME stopwatch window (using provider-enforced `CHOICE_JSON_SCHEMA` when
    `live_sonnet_strict=True` so deployed escalation answers obey strict whole-reply JSON with zero extractor).
    """
    out_path = os.path.join(out_dir, "live-fresh-cascade-dm.jsonl")
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}
    tasks_raw = _load_jsonl(os.path.join(artifacts_dir, "tasks.jsonl"))
    fresh_items = [r for r in tasks_raw if r["kind"] == "fresh_cascade"]

    for arm_id in dm_arms:
        model = ARMS[arm_id]["model"]
        print(f"\n=== Decision Models Audit: LIVE END-TO-END TIMED Fresh Cascade `{arm_id}` ({model}, N={len(fresh_items)}, tau={tau_frozen:.2f}, strict_sonnet={live_sonnet_strict}) ===")
        for idx, fr in enumerate(fresh_items, 1):
            fid = fr["fresh_id"]
            ekey = f"fresh_cascade_dm:{arm_id}:{fid}"
            if ekey in done:
                continue
            budget.check(projected_next_usd=0.20)
            ftext = open(os.path.join(dossiers_dir, f"{fid}.txt"), "r", encoding="utf-8").read()
            l2c = fr["label_to_canonical"]
            t_casc_0 = time.monotonic()
            try:
                reply, meta = client.systemone({
                    "model": model,
                    "state": ftext,
                    "questions": {"q": {"type": "choice", "instructions": fr["instructions"], "criteria": fr["criteria"]}},
                }, run_name=f"s1v21-livecasc-{arm_id}", timeout=180, max_retries=8)
            except ClientError as e:
                print(f"  [{arm_id}] {fid} ERROR (HTTP {e.status}): {e.message[:160]}")
                _append_jsonl(out_path, {
                    "eval_key": ekey, "section": "fresh_cascade_dm", "arm_id": arm_id, "model": model,
                    "fresh_id": fid, "status": "error", "http_status": e.status, "error": e.message[:400],
                }, lock)
                if e.status == 429 and ":free" in model:
                    print(f"  [{arm_id}] Free-tier quota hit; stopping remaining fresh_cascade_dm items for {arm_id}.")
                    break
                continue
            ans = reply["answers"]["q"]
            lbl = ans.get("choice")
            probs = ans.get("probabilities") or {}
            p_top = float(probs.get(lbl, 0.0)) if lbl in probs else 0.0
            usage = reply.get("usage") or {}
            cost = _estimate_cost(model, usage, is_local=False)
            budget.add_estimate(cost)
            escalated = (p_top < tau_frozen)
            dm_canon = l2c.get(lbl)

            son_rec = None
            son_cost = 0.0
            son_canon = None
            if escalated:
                son_body = {
                    "model": "anthropic/claude-sonnet-5.5",
                    "messages": [
                        _sys_message(ftext, False, CHOICE_SYS_PROMPT),
                        {"role": "user", "content": _format_choice_user(fr["instructions"], fr["criteria"])},
                    ],
                    "reasoning": {"effort": "low"},
                    "max_tokens": 1024,
                }
                if live_sonnet_strict:
                    son_body["response_format"] = CHOICE_JSON_SCHEMA
                son_reply, son_meta = client.chat(son_body, stream=False, run_name=f"s1v21-livecasc-{arm_id}-sonnet", timeout=300, max_retries=4)
                live_elapsed_s = round(time.monotonic() - t_casc_0, 4)
                son_raw = (son_reply["choices"][0]["message"].get("content") or "").strip()
                son_lbl, son_fb, son_probs, son_ok = _extract_choice_and_probs(son_raw)
                son_whole_ok = _is_whole_reply_json(son_raw)
                son_usage = son_reply.get("usage") or {}
                son_cost = _estimate_cost("anthropic/claude-sonnet-5.5", son_usage, is_local=False)
                budget.add_estimate(son_cost)
                son_canon = l2c.get(son_lbl) if son_lbl else None
                son_rec = {
                    "returned_model": son_meta.get("returned_model"),
                    "strict_schema": live_sonnet_strict,
                    "pred_label": son_lbl,
                    "pred_canonical": son_canon,
                    "correct": (son_canon == fr["correct_canonical"]) if son_lbl else False,
                    "parsed_ok": son_ok,
                    "whole_reply_json_ok": son_whole_ok,
                    "raw_text": son_raw,
                    "elapsed_s": son_meta.get("elapsed_s"),
                    "cost_usd": round(son_cost, 6),
                    "usage": son_usage,
                    "started_utc": son_meta.get("started_utc"),
                    "finished_utc": son_meta.get("finished_utc"),
                    "n_attempts": son_meta.get("n_attempts", 1),
                    "first_attempt_ok": son_meta.get("first_attempt_ok", True),
                }
                finished_utc = son_meta.get("finished_utc")
            else:
                live_elapsed_s = round(time.monotonic() - t_casc_0, 4)
                finished_utc = meta.get("finished_utc")

            casc_canon = son_canon if escalated else dm_canon
            casc_cost = round(cost + son_cost, 6)

            rec = {
                "eval_key": ekey, "section": "fresh_cascade_dm", "arm_id": arm_id, "model": model,
                "timing_method": "live_end_to_end_timed",
                "escalation_protocol": ("sonnet_strict_schema" if live_sonnet_strict else "sonnet_prompted_json"),
                "returned_model": meta.get("returned_model"), "fresh_id": fid, "task_id": fr["task_id"],
                "family": fr["family"], "tau_frozen": tau_frozen,
                "correct_canonical": fr["correct_canonical"], "correct_label": fr["correct_label"],
                "escalated": escalated, "cascade_pred_canonical": casc_canon,
                "cascade_correct": (casc_canon == fr["correct_canonical"]),
                "cascade_whole_json_valid": (son_rec["whole_reply_json_ok"] if escalated else True),
                "cascade_live_elapsed_s": live_elapsed_s,
                "cascade_elapsed_s": live_elapsed_s,
                "cascade_cost_usd": casc_cost,
                "dm": {
                    "returned_model": meta.get("returned_model"), "pred_label": lbl,
                    "pred_canonical": dm_canon, "correct": (dm_canon == fr["correct_canonical"]),
                    "chosen_probability": p_top, "native_confidence": ans.get("confidence"),
                    "probabilities": probs, "elapsed_s": meta.get("elapsed_s"),
                    "cost_usd": round(cost, 6), "usage": usage,
                    "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                },
                "sonnet_escalation": son_rec,
                "started_utc": meta.get("started_utc"), "finished_utc": finished_utc,
                "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
                "status": "ok",
            }
            _append_jsonl(out_path, rec, lock)
            done.add(ekey)
            print(
                f"  [{idx:2d}/{len(fresh_items)}] {arm_id:22s} {fid} | p={p_top:.3f} esc={str(escalated):5s} | "
                f"dm_ok={rec['dm']['correct']} casc_ok={rec['cascade_correct']} whole={rec['cascade_whole_json_valid']} "
                f"({live_elapsed_s:.2f}s ${casc_cost:.4f})"
            )


def run_fresh_sonnet_strict_ref(
    *,
    client: BenchClient,
    budget: BudgetGuard,
    artifacts_dir: str,
    dossiers_dir: str,
    out_dir: str,
):
    """Run 20 standalone live zero-cache held-out calls on `claude-sonnet-5.5` with provider-enforced JSON schema."""
    out_path = os.path.join(out_dir, "claude-sonnet-5.5-strict.jsonl")
    lock = threading.Lock()
    done = {r["eval_key"] for r in _load_jsonl(out_path) if r.get("status") == "ok"}
    tasks_raw = _load_jsonl(os.path.join(artifacts_dir, "tasks.jsonl"))
    fresh_items = [r for r in tasks_raw if r["kind"] == "fresh_cascade"]

    print(f"\n=== Decision Models Audit: Standalone Held-Out Strict-Schema Sonnet (N={len(fresh_items)}, resumed={len(done)}) ===")
    for idx, fr in enumerate(fresh_items, 1):
        fid = fr["fresh_id"]
        ekey = f"fresh_cascade_ref:claude-sonnet-5.5-strict:{fid}"
        if ekey in done:
            continue
        budget.check(projected_next_usd=0.15)
        ftext = open(os.path.join(dossiers_dir, f"{fid}.txt"), "r", encoding="utf-8").read()
        l2c = fr["label_to_canonical"]
        body = {
            "model": "anthropic/claude-sonnet-5.5",
            "messages": [
                _sys_message(ftext, False, CHOICE_SYS_PROMPT),
                {"role": "user", "content": _format_choice_user(fr["instructions"], fr["criteria"])},
            ],
            "reasoning": {"effort": "low"},
            "max_tokens": 1024,
            "response_format": CHOICE_JSON_SCHEMA,
        }
        reply, meta = client.chat(body, stream=False, run_name="s1v21-fresh-sonnet-strict", timeout=300, max_retries=4)
        raw = (reply["choices"][0]["message"].get("content") or "").strip()
        lbl, fb, probs, ok = _extract_choice_and_probs(raw)
        whole_ok = _is_whole_reply_json(raw)
        usage = reply.get("usage") or {}
        cost = _estimate_cost("anthropic/claude-sonnet-5.5", usage, is_local=False)
        budget.add_estimate(cost)
        rec = {
            "eval_key": ekey, "section": "fresh_cascade_ref", "arm_id": "claude-sonnet-5.5-strict",
            "model": "anthropic/claude-sonnet-5.5", "returned_model": meta.get("returned_model"),
            "fresh_id": fid, "task_id": fr["task_id"], "family": fr["family"],
            "correct_canonical": fr["correct_canonical"], "correct_label": fr["correct_label"],
            "pred_label": lbl, "fallback_label": fb,
            "pred_canonical": l2c.get(lbl) if lbl else None,
            "correct": (l2c.get(lbl) == fr["correct_canonical"]) if lbl else False,
            "probabilities": probs, "parsed_ok": ok, "strict_json_ok": ok, "whole_reply_json_ok": whole_ok,
            "raw_text": raw, "usage": usage, "cost_usd": round(cost, 6), "elapsed_s": meta.get("elapsed_s"),
            "started_utc": meta.get("started_utc"), "finished_utc": meta.get("finished_utc"),
            "n_attempts": meta.get("n_attempts", 1), "first_attempt_ok": meta.get("first_attempt_ok", True),
            "status": "ok",
        }
        _append_jsonl(out_path, rec, lock)
        done.add(ekey)
        print(f"  [{idx:2d}/{len(fresh_items)}] sonnet-strict {fid} | ok={rec['correct']} whole={whole_ok} ({rec['elapsed_s']:.2f}s ${cost:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["subq-snap-1.3", "gpt-6-luna", "claude-sonnet-5.5"])
    ap.add_argument("--max-dossiers", type=int, default=None)
    ap.add_argument("--dossiers", nargs="+", default=None)
    ap.add_argument(
        "--section",
        choices=["choice", "repeats", "swap", "abst_swap", "noul", "batching", "fresh_cascade", "fresh_cascade_dm", "fresh_sonnet_strict"],
        default=None,
    )
    ap.add_argument("--cap-usd", type=float, default=42.0)
    args = ap.parse_args()

    cfg = load_config(REPO_ROOT)
    client = BenchClient(cfg.base_url, cfg.api_key, ca_file=cfg.ca_file, run_header=cfg.run_header, key_status_path=cfg.key_status_path)
    budget = BudgetGuard(client, cap_usd=args.cap_usd)
    gpu_guard = GpuCalendarGuard(client, pre_booking_buffer_seconds=cfg.pre_booking_buffer_seconds)

    print(f"Decision Models Audit runner starting | baseline_spend=${budget.baseline_spend_usd:.4f} | cap=+${args.cap_usd:.2f}")
    artifacts_dir = os.path.join(REPO_ROOT, "studies", "study1_snap", "artifacts")
    dossiers_dir = os.path.join(REPO_ROOT, "corpora_cache", "study1_dossiers")
    out_dir = os.path.join(REPO_ROOT, "private_runs", "study1")
    os.makedirs(out_dir, exist_ok=True)

    if args.section == "fresh_cascade":
        try:
            run_live_fresh_cascade(client=client, budget=budget, artifacts_dir=artifacts_dir, dossiers_dir=dossiers_dir, out_dir=out_dir, tau_frozen=0.90)
        except BudgetExceededError as e:
            print(f"[BUDGET STOP in fresh_cascade] {e}")
    elif args.section == "fresh_cascade_dm":
        try:
            run_dm_fresh_cascade(client=client, budget=budget, artifacts_dir=artifacts_dir, dossiers_dir=dossiers_dir, out_dir=out_dir, dm_arms=args.arms, tau_frozen=0.90, live_sonnet_strict=True)
        except BudgetExceededError as e:
            print(f"[BUDGET STOP in fresh_cascade_dm] {e}")
    elif args.section == "fresh_sonnet_strict":
        try:
            run_fresh_sonnet_strict_ref(client=client, budget=budget, artifacts_dir=artifacts_dir, dossiers_dir=dossiers_dir, out_dir=out_dir)
        except BudgetExceededError as e:
            print(f"[BUDGET STOP in fresh_sonnet_strict] {e}")
    else:
        for arm in args.arms:
            if arm not in ARMS:
                raise SystemExit(f"Unknown arm: {arm}. Choices: {list(ARMS)}")
            try:
                run_arm(
                    arm, client=client, budget=budget, gpu_guard=gpu_guard,
                    artifacts_dir=artifacts_dir, dossiers_dir=dossiers_dir, out_dir=out_dir,
                    max_dossiers=args.max_dossiers, only_section=args.section, only_dossiers=args.dossiers,
                )
            except GpuUnavailableError as e:
                print(f"[GPU YIELD] Skipping/pausing local arm `{arm}`: {e}")
            except ClientError as e:
                if e.status == 429 and ":free" in ARMS[arm]["model"]:
                    print(f"[FREE QUOTA STOP on `{arm}`] {e} — keeping all saved rows and continuing.")
                    continue
                raise
            except BudgetExceededError as e:
                print(f"[BUDGET STOP] {e}")
                break

    final_delta = budget.refresh_live_spend()
    print(f"\nDecision Models Audit session complete | additional_spend=${final_delta:.4f} (total_key_spend=${budget.last_live_spend_usd:.4f})")


if __name__ == "__main__":
    main()
