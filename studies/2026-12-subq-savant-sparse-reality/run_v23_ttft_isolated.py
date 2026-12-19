"""Study 2 v2.3: Isolated Zero-Contention TTFT, Socket-Phase & Visible Output Throughput Probe.

Runs strictly in a quiet window with zero concurrent traffic on the Subquadratic API key.
Produces sanitized, independently auditable JSONL rows (`savant-1.4-ttft-isolated.jsonl`) with:
  1. Exact socket-phase timestamps (`connect_s`, `send_s`, `wait_headers_s`) via `http.client`
     (no private host/proxy headers archived).
  2. Per-SSE-event sanitized timestamp log (`t_s`, `has_reasoning`, `content_chars`) so any
     third party can inspect streaming behavior vs. co-delivery directly.
  3. Direct visible output throughput measurement (`visible_output_tokens / (last_content_s - first_content_s)`)
     on long (~1,200-1,800 visible token) generations at both 64K and 1M context, directly comparable
     to Subquadratic's published output tokens/sec metric.
  4. Clean isolated 1M cold + 3 warm calls on the exact unsalted `arena_1m` corpus.
"""
import argparse
import hashlib
import http.client
import json
import os
import ssl
import sys
import time
from urllib.parse import urlparse

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from subq_bench.config import load_config
from studies.study2_savant.run_study2 import _estimate_cost
from studies.study2_savant.run_followups import SYS_INSTR


def _timed_sse_call(
    *,
    base_url: str,
    api_key: str,
    ca_file: str | None,
    run_header: str | None,
    run_name: str,
    body: dict,
    timeout_s: float = 240.0,
) -> dict:
    parsed_url = urlparse(base_url + "/v1/chat/completions")
    payload_bytes = json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode("utf-8")
    payload_sha = hashlib.sha256(payload_bytes).hexdigest()[:16]

    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/json",
        "Authorization": f"Bearer {api_key}",
        "Content-Length": str(len(payload_bytes)),
    }
    if run_header:
        headers[run_header] = run_name

    ctx = ssl.create_default_context(cafile=ca_file) if (parsed_url.scheme == "https" and ca_file) else ssl.create_default_context()
    t0 = time.monotonic()
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    if parsed_url.scheme == "https":
        conn = http.client.HTTPSConnection(parsed_url.hostname, parsed_url.port or 443, timeout=timeout_s, context=ctx)
    else:
        conn = http.client.HTTPConnection(parsed_url.hostname, parsed_url.port or 80, timeout=timeout_s)

    try:
        conn.connect()
        t_connect = time.monotonic() - t0

        conn.putrequest("POST", parsed_url.path or "/v1/chat/completions")
        for k, v in headers.items():
            conn.putheader(k, v)
        conn.endheaders()
        conn.send(payload_bytes)
        t_send_done = time.monotonic() - t0

        resp = conn.getresponse()
        t_headers = time.monotonic() - t0
        status = resp.status
        if status != 200:
            err_body = resp.read(2000).decode("utf-8", errors="replace")
            return {
                "status": "error",
                "http_status": status,
                "error_message": err_body[:400],
                "payload_bytes": len(payload_bytes),
                "payload_sha256": payload_sha,
                "connect_s": round(t_connect, 4),
                "send_s": round(t_send_done - t_connect, 4),
                "wait_headers_s": round(t_headers - t_send_done, 4),
                "started_utc": started_utc,
            }

        events = []
        usage = {}
        finish_reason = None
        returned_model = None
        content_parts = []
        reasoning_chunks = 0
        content_chunks = 0
        ttft_s = None
        first_reasoning_s = None
        first_content_s = None
        last_content_s = None
        data_buf = []

        def consume(raw_data: str):
            nonlocal usage, finish_reason, returned_model, reasoning_chunks, content_chunks
            nonlocal ttft_s, first_reasoning_s, first_content_s, last_content_s
            txt = raw_data.strip()
            if not txt or txt == "[DONE]":
                return
            obj = json.loads(txt)
            if not isinstance(obj, dict):
                return
            if obj.get("model"):
                returned_model = obj["model"]
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if not choices:
                return
            c0 = choices[0]
            if c0.get("finish_reason") is not None:
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            now_s = round(time.monotonic() - t0, 4)
            rc = delta.get("reasoning") or delta.get("reasoning_content")
            cc = delta.get("content")
            has_r = bool(rc)
            c_len = len(cc) if cc else 0
            if has_r:
                reasoning_chunks += 1
                if ttft_s is None:
                    ttft_s = now_s
                if first_reasoning_s is None:
                    first_reasoning_s = now_s
            if cc:
                content_chunks += 1
                content_parts.append(cc)
                if ttft_s is None:
                    ttft_s = now_s
                if first_content_s is None:
                    first_content_s = now_s
                last_content_s = now_s
            if has_r or c_len > 0 or finish_reason is not None:
                # Keep first 12, every 10th, and last 6 events compactly if long; full if <= 100
                events.append({
                    "t_s": now_s,
                    "r": has_r,
                    "r_len": len(rc) if rc else 0,
                    "c_len": c_len,
                    "fr": finish_reason,
                })

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("data:"):
                data_buf.append(line[5:].lstrip())
            elif not line and data_buf:
                consume("\n".join(data_buf))
                data_buf = []
        if data_buf:
            consume("\n".join(data_buf))

        total_s = round(time.monotonic() - t0, 4)
        finished_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        pt = int(usage.get("prompt_tokens") or 0)
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        rt = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
        vis_tok = max(0, ct - rt)
        stream_span_s = round(last_content_s - first_content_s, 4) if (first_content_s is not None and last_content_s is not None) else 0.0
        vis_tps = round(vis_tok / stream_span_s, 2) if stream_span_s >= 0.05 and vis_tok > 0 else None
        cost = round(_estimate_cost(body["model"], usage, is_local=False), 6)

        # Compact event trace if very large (>120 chunks) while keeping full head + tail + decimated middle
        if len(events) > 120:
            compact_events = events[:20] + events[20:-20:10] + events[-20:]
        else:
            compact_events = events

        return {
            "status": "ok",
            "http_status": 200,
            "model": body["model"],
            "returned_model": returned_model,
            "finish_reason": finish_reason,
            "payload_bytes": len(payload_bytes),
            "payload_sha256": payload_sha,
            "prompt_tokens": pt,
            "cached_tokens": cached,
            "completion_tokens": ct,
            "reasoning_tokens": rt,
            "visible_output_tokens": vis_tok,
            "connect_s": round(t_connect, 4),
            "send_s": round(t_send_done - t_connect, 4),
            "wait_headers_s": round(t_headers - t_send_done, 4),
            "ttft_s": ttft_s,
            "first_reasoning_s": first_reasoning_s,
            "first_content_s": first_content_s,
            "last_content_s": last_content_s,
            "content_stream_span_s": stream_span_s,
            "visible_output_tps": vis_tps,
            "wall_e2e_s": total_s,
            "reasoning_chunks": reasoning_chunks,
            "content_chunks": content_chunks,
            "content_chars": len("".join(content_parts)),
            "usage": usage,
            "cost_usd": cost,
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "sse_event_trace": compact_events,
            "sse_event_total": len(events),
        }
    finally:
        conn.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "private_runs", "study2", "savant-1.4-ttft-isolated.jsonl"))
    args = ap.parse_args()

    cfg = load_config(REPO_ROOT)
    scaling_dir = os.path.join(REPO_ROOT, "corpora_cache", "study2_corpora")
    c64_path = os.path.join(scaling_dir, "scale_64k.txt")
    c1m_path = os.path.join(scaling_dir, "scale_1m.txt")
    c3m_path = os.path.join(scaling_dir, "scale_3m.txt")
    c64 = open(c64_path, encoding="utf-8").read()
    c1m = open(c1m_path, encoding="utf-8").read()
    c3m = open(c3m_path, encoding="utf-8").read()
    c64_sha = hashlib.sha256(c64.encode("utf-8")).hexdigest()[:16]
    c1m_sha = hashlib.sha256(c1m.encode("utf-8")).hexdigest()[:16]
    c3m_sha = hashlib.sha256(c3m.encode("utf-8")).hexdigest()[:16]

    # Prompts: short audit (for clean TTFT) and long deterministic structured output (for visible output tok/s!)
    q_short_1 = (
        "Identify the exact first Python module header in this corpus and return ONLY valid JSON: "
        '{"first_header": "<exact>", "ok": true}.'
    )
    q_short_2 = (
        "Count how many `COMMIT ` headers appear in the first 50 lines of this corpus and return ONLY valid JSON: "
        '{"count": <int>, "ok": true}.'
    )
    q_long_out = (
        "Write a thorough, detailed architectural inventory covering 30 distinct Django modules or files visible in this "
        "corpus. For each of the 30 items, provide a numbered Markdown bullet with: (1) file or commit name, "
        "(2) primary classes or functions present, and (3) a 2-sentence engineering summary. Aim for roughly 1,400 words "
        "of plain technical prose so all 30 entries are complete."
    )

    probes = [
        # 64K isolated tier: cold short + warm short + 2 warm long visible-output throughput probes
        ("iso_64k_cold_short", "64K", c64, c64_sha, q_short_1, 1024),
        ("iso_64k_warm_short", "64K", c64, c64_sha, q_short_2, 1024),
        ("iso_64k_warm_long_out_1", "64K", c64, c64_sha, q_long_out, 4096),
        ("iso_64k_warm_long_out_2", "64K", c64, c64_sha, q_long_out + " Emphasize error-handling paths.", 4096),
        # 1M isolated tier: cold short + 2 warm short + 2 warm long visible-output throughput probes
        ("iso_1m_cold_short", "1M", c1m, c1m_sha, q_short_1, 1024),
        ("iso_1m_warm_short_1", "1M", c1m, c1m_sha, q_short_2, 1024),
        ("iso_1m_warm_short_2", "1M", c1m, c1m_sha, q_short_1 + " Keep JSON compact.", 1024),
        ("iso_1m_warm_long_out_1", "1M", c1m, c1m_sha, q_long_out, 4096),
        ("iso_1m_warm_long_out_2", "1M", c1m, c1m_sha, q_long_out + " Emphasize error-handling paths.", 4096),
        # 3M isolated tier: cold short + warm short + warm long visible-output throughput probe
        ("iso_3m_cold_short", "3M", c3m, c3m_sha, q_short_1, 1024),
        ("iso_3m_warm_short", "3M", c3m, c3m_sha, q_short_2, 1024),
        ("iso_3m_warm_long_out_1", "3M", c3m, c3m_sha, q_long_out, 4096),
    ]

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    print(f"=== Isolated Zero-Contention TTFT & Visible Output TPS Probe ({len(probes)} calls) ===", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for idx, (pid, tier, ctxt, csha, q, mt) in enumerate(probes, 1):
            body = {
                "model": "subq-savant-1.4",
                "messages": [
                    {"role": "system", "content": SYS_INSTR},
                    {"role": "user", "content": ctxt},
                    {"role": "assistant", "content": "Repository corpus loaded. Ready for your audit query."},
                    {"role": "user", "content": q},
                ],
                "reasoning_effort": "low",
                "max_tokens": mt,
            }
            res = _timed_sse_call(
                base_url=cfg.base_url,
                api_key=cfg.api_key,
                ca_file=cfg.ca_file,
                run_header=cfg.run_header,
                run_name=f"s2v23-iso-{idx:02d}-{pid}",
                body=body,
                timeout_s=240.0,
            )
            rec = {"probe_id": pid, "section": "ttft_isolated_v23", "tier": tier, "corpus_sha256": csha, "max_tokens": mt, **res}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if res["status"] == "ok":
                print(
                    f"  {idx}/{len(probes)} {pid:26s} pt={res['prompt_tokens']:,} cache={res['cached_tokens']:,} "
                    f"send={res['send_s']:.3f}s hdr={res['wait_headers_s']:.2f}s ttft={res['ttft_s']}s "
                    f"fc={res['first_content_s']}s rt={res['reasoning_tokens']} vis={res['visible_output_tokens']} "
                    f"span={res['content_stream_span_s']:.2f}s vis_tps={res['visible_output_tps']} wall={res['wall_e2e_s']:.2f}s",
                    flush=True,
                )
            else:
                print(f"  {idx}/{len(probes)} {pid:26s} ERROR: {res}", flush=True)
            time.sleep(2.0)

    print(f"\nSaved isolated probe archive to {args.out}", flush=True)


if __name__ == "__main__":
    main()
