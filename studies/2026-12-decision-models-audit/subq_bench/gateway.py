"""Zero-dependency HTTP client for /v1/systemone, /v1/chat/completions, /v1/models, and optional gateway status routes."""
from datetime import datetime, timezone
import json
import random
import ssl
import time
import urllib.error
import urllib.request


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


TRANSIENT_HTTP = {429, 502, 503, 504}
TRANSIENT_CODES = {"rate_limited", "concurrency_cap", "gateway_restarting", "spend_unsettled", "overloaded", "upstream_refused"}


class ClientError(Exception):
    def __init__(self, status: int, code: str, message: str, retry_after: float | None = None, detail: dict | None = None):
        super().__init__(f"HTTP {status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.detail = detail or {}


def _extract_public_timing_headers(headers) -> dict:
    """Keep only neutral timing/location metadata; never retain private hostnames or gateway brand names."""
    if not headers:
        return {}
    out = {}
    suffix_map = {
        "-where": "serving_tier",
        "-first-token-ms": "gateway_first_token_ms",
        "-upstream-ms": "gateway_upstream_ms",
        "-wait-ms": "gateway_wait_ms",
        "-pin-check": "pin_check",
    }
    for k, v in headers.items():
        low = k.lower()
        val = str(v).strip()
        if not val:
            continue
        for suffix, clean_key in suffix_map.items():
            if low.endswith(suffix):
                if clean_key.endswith("_ms"):
                    try:
                        out[clean_key] = float(val)
                    except ValueError:
                        pass
                else:
                    out[clean_key] = val
                break
    return out


class BenchClient:
    def __init__(self, base_url: str, api_key: str, ca_file: str | None = None, run_header: str | None = None,
                 key_status_path: str | None = None, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.run_header = run_header
        self.key_status_path = key_status_path
        self.timeout = float(timeout)
        self.tls = ssl.create_default_context(cafile=ca_file) if self.base_url.startswith("https") else None

    def _headers(self, run_name: str | None = None, extra: dict | None = None) -> dict:
        h = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json", "Accept": "application/json"}
        if run_name and self.run_header:
            h[self.run_header] = str(run_name)[:128]
        if extra:
            h.update(extra)
        return h

    def _parse_http_error(self, e: urllib.error.HTTPError) -> ClientError:
        raw = e.read().decode("utf-8", errors="replace")
        e.close()
        code, message, detail = "http_error", raw[:500], {}
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict):
                    detail = err
                    code = str(err.get("code") or err.get("type") or code)
                    message = str(err.get("message") or message)
                elif isinstance(parsed.get("detail"), dict):
                    detail = parsed["detail"]
                    code = str(detail.get("error_type") or code)
                    message = str(detail.get("message") or message)
        except (ValueError, AttributeError):
            pass
        ra = e.headers.get("Retry-After")
        try:
            retry_after = float(ra) if ra is not None else None
        except ValueError:
            retry_after = None
        return ClientError(e.code, code, message, retry_after=retry_after, detail=detail)

    def _call_with_retry(self, fn, max_retries: int = 8, max_retry_wait_s: float = 60.0):
        attempt = 0
        attempts_log = []
        while True:
            t_att = time.monotonic()
            started_utc = _now_utc()
            try:
                res = fn()
                elapsed_att = round(time.monotonic() - t_att, 4)
                finished_utc = _now_utc()
                attempts_log.append({
                    "attempt": attempt + 1,
                    "started_utc": started_utc,
                    "finished_utc": finished_utc,
                    "elapsed_s": elapsed_att,
                    "status": "ok",
                })
                if isinstance(res, tuple) and len(res) == 2 and isinstance(res[1], dict):
                    res[1]["attempts"] = attempts_log
                    res[1]["n_attempts"] = len(attempts_log)
                    res[1]["first_attempt_ok"] = (len(attempts_log) == 1)
                    res[1]["started_utc"] = attempts_log[0]["started_utc"]
                    res[1]["finished_utc"] = finished_utc
                return res
            except ClientError as e:
                elapsed_att = round(time.monotonic() - t_att, 4)
                finished_utc = _now_utc()
                attempts_log.append({
                    "attempt": attempt + 1,
                    "started_utc": started_utc,
                    "finished_utc": finished_utc,
                    "elapsed_s": elapsed_att,
                    "status": "error",
                    "http_status": e.status,
                    "error_code": e.code,
                    "retry_after": e.retry_after,
                    "message": e.message[:240],
                })
                is_rate_msg = (
                    "rate limit" in e.message.lower()
                    or "too many requests" in e.message.lower()
                    or "in-flight requests settle" in e.message.lower()
                )
                is_transient = (
                    e.status in TRANSIENT_HTTP
                    or e.status == 0
                    or (e.status == 402 and "in-flight requests settle" in e.message.lower())
                    or (e.code in TRANSIENT_CODES and (e.status != 422 and (e.code != "upstream_refused" or is_rate_msg)))
                )
                if not is_transient or attempt >= max_retries:
                    e.detail = dict(e.detail or {})
                    e.detail["attempts"] = attempts_log
                    raise
                if e.retry_after is not None:
                    # Never silently sleep for 15 minutes on a long Retry-After (e.g., GPU booking); fail fast instead.
                    if e.retry_after > max_retry_wait_s:
                        e.detail = dict(e.detail or {})
                        e.detail["attempts"] = attempts_log
                        raise
                    base_wait = e.retry_after
                else:
                    base_wait = min(1.5 * (2 ** attempt), max_retry_wait_s)
                time.sleep(base_wait + random.uniform(0.2, 1.5))
                attempt += 1

    def systemone(self, body: dict, *, run_name: str | None = None, timeout: float | None = None, max_retries: int = 8) -> tuple[dict, dict]:
        def _once():
            req = urllib.request.Request(
                self.base_url + "/v1/systemone",
                data=json.dumps(body).encode("utf-8"),
                headers=self._headers(run_name),
                method="POST",
            )
            t0 = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=timeout or self.timeout, context=self.tls) as resp:
                    meta = _extract_public_timing_headers(resp.headers)
                    payload = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                raise self._parse_http_error(e) from None
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
                raise ClientError(0, "unreachable", str(e)) from None
            elapsed = round(time.monotonic() - t0, 4)
            if not isinstance(payload, dict) or not isinstance(payload.get("answers"), dict):
                raise ClientError(200, "upstream_error", "200 response missing answers map")
            meta["elapsed_s"] = elapsed
            meta["returned_model"] = payload.get("model")
            if payload.get("id"):
                meta["response_id"] = payload.get("id")
            return payload, meta
        return self._call_with_retry(_once, max_retries=max_retries)

    def chat(self, body: dict, *, stream: bool = False, run_name: str | None = None, timeout: float | None = None, max_retries: int = 8) -> tuple[dict, dict]:
        # Enforce gateway/SubQ contract: never send store; on subq-savant omit non-1 temperature and reasoning_effort="none".
        clean = {k: v for k, v in body.items() if k != "store"}
        if str(clean.get("model", "")).startswith("subq-"):
            if clean.get("temperature") is not None and clean.get("temperature") != 1:
                clean.pop("temperature", None)
            if clean.get("reasoning_effort") == "none":
                clean.pop("reasoning_effort", None)
            clean.pop("reasoning", None)

        if not stream:
            def _once():
                req = urllib.request.Request(
                    self.base_url + "/v1/chat/completions",
                    data=json.dumps(clean).encode("utf-8"),
                    headers=self._headers(run_name),
                    method="POST",
                )
                t0 = time.monotonic()
                try:
                    with urllib.request.urlopen(req, timeout=timeout or self.timeout, context=self.tls) as resp:
                        meta = _extract_public_timing_headers(resp.headers)
                        payload = json.loads(resp.read().decode("utf-8"))
                except urllib.error.HTTPError as e:
                    raise self._parse_http_error(e) from None
                except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
                    raise ClientError(0, "unreachable", str(e)) from None
                elapsed = round(time.monotonic() - t0, 4)
                if not isinstance(payload, dict) or not payload.get("choices"):
                    err = payload.get("error") if isinstance(payload, dict) else None
                    msg = err.get("message") if isinstance(err, dict) else "empty choices in 200 response"
                    raise ClientError(200, "upstream_error", str(msg)[:500])
                meta["elapsed_s"] = elapsed
                meta["returned_model"] = payload.get("model")
                if payload.get("id"):
                    meta["response_id"] = payload.get("id")
                return payload, meta
            return self._call_with_retry(_once, max_retries=max_retries)

        def _once_stream():
            payload_req = {**clean, "stream": True, "stream_options": {"include_usage": True}}
            req = urllib.request.Request(
                self.base_url + "/v1/chat/completions",
                data=json.dumps(payload_req).encode("utf-8"),
                headers=self._headers(run_name, extra={"Accept": "text/event-stream, application/json"}),
                method="POST",
            )
            eff_timeout = float(timeout or self.timeout)
            t0 = time.monotonic()
            try:
                resp = urllib.request.urlopen(req, timeout=eff_timeout, context=self.tls)
            except urllib.error.HTTPError as e:
                raise self._parse_http_error(e) from None
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
                raise ClientError(0, "unreachable", str(e)) from None

            try:
                meta = _extract_public_timing_headers(resp.headers)
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" not in ctype:
                    parsed = json.loads(resp.read().decode("utf-8"))
                    meta["elapsed_s"] = round(time.monotonic() - t0, 4)
                    meta["returned_model"] = parsed.get("model") if isinstance(parsed, dict) else None
                    return parsed, meta

                content_parts = []
                reasoning_parts = []
                finish_reason = None
                returned_model = None
                response_id = None
                usage = {}
                ttft_s = None
                first_content_s = None
                last_token_s = None
                chunk_count = 0
                saw_choice = False
                logprobs_content = []
                data_buf = []

                def consume(raw_data: str):
                    nonlocal finish_reason, returned_model, response_id, usage, ttft_s, first_content_s, last_token_s, chunk_count, saw_choice
                    text = raw_data.strip()
                    if not text or text == "[DONE]":
                        return
                    chunk = json.loads(text)
                    if not isinstance(chunk, dict):
                        return
                    if "error" in chunk and not chunk.get("choices"):
                        err = chunk["error"] if isinstance(chunk["error"], dict) else {"message": str(chunk["error"])}
                        raise ClientError(200, "upstream_error", str(err.get("message") or "stream error")[:500])
                    if chunk.get("model"):
                        returned_model = chunk["model"]
                    if chunk.get("id"):
                        response_id = chunk["id"]
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if not choices:
                        return
                    saw_choice = True
                    c0 = choices[0]
                    if c0.get("finish_reason") is not None:
                        finish_reason = c0["finish_reason"]
                    lp = c0.get("logprobs")
                    if isinstance(lp, dict) and isinstance(lp.get("content"), list):
                        logprobs_content.extend(lp["content"])
                    delta = c0.get("delta") or {}
                    now_s = time.monotonic() - t0
                    rc = delta.get("reasoning") or delta.get("reasoning_content")
                    cc = delta.get("content")
                    if rc:
                        if ttft_s is None:
                            ttft_s = now_s
                        last_token_s = now_s
                        chunk_count += 1
                        reasoning_parts.append(rc)
                    if cc:
                        if ttft_s is None:
                            ttft_s = now_s
                        if first_content_s is None:
                            first_content_s = now_s
                        last_token_s = now_s
                        chunk_count += 1
                        content_parts.append(cc)

                for raw_line in resp:
                    if (time.monotonic() - t0) >= eff_timeout:
                        raise ClientError(408, "stream_timeout", f"stream exceeded total wall-clock timeout ({eff_timeout:.0f}s)")
                    line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                    if line.startswith("data:"):
                        data_buf.append(line[5:].lstrip())
                    elif not line and data_buf:
                        consume("\n".join(data_buf))
                        data_buf = []
                if data_buf:
                    consume("\n".join(data_buf))
            except ClientError:
                raise
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
                raise ClientError(0, "unreachable", str(e)) from None
            finally:
                resp.close()

            if not saw_choice:
                raise ClientError(200, "upstream_error", "stream ended with no choices")
            elapsed = round(time.monotonic() - t0, 4)
            meta["elapsed_s"] = elapsed
            meta["ttft_s"] = round(ttft_s, 4) if ttft_s is not None else elapsed
            meta["first_content_s"] = round(first_content_s, 4) if first_content_s is not None else None
            meta["stream_chunks"] = chunk_count
            meta["reasoning_streamed"] = bool(reasoning_parts)
            meta["returned_model"] = returned_model or clean.get("model")
            if response_id:
                meta["response_id"] = response_id

            comp_tokens = int(usage.get("completion_tokens") or 0)
            reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            visible_tokens = max(0, comp_tokens - reasoning_tokens)
            decode_window = max(0.001, (last_token_s - ttft_s)) if (ttft_s is not None and last_token_s is not None and last_token_s > ttft_s) else max(0.001, elapsed - (ttft_s or 0.0))
            visible_window = max(0.001, (last_token_s - first_content_s)) if (first_content_s is not None and last_token_s is not None and last_token_s > first_content_s) else max(0.001, elapsed - (first_content_s or 0.0))
            if comp_tokens > 0:
                meta["e2e_output_tok_per_s"] = round(comp_tokens / max(0.001, elapsed), 2)
                if visible_tokens > 0 and first_content_s is not None:
                    meta["visible_stream_tok_per_s"] = round(visible_tokens / visible_window, 2)
                else:
                    meta["visible_stream_tok_per_s"] = None
                # Honest client-observed stream rate: never divide unstreamed hidden reasoning tokens by visible stream interval!
                if reasoning_parts:
                    meta["output_tok_per_s"] = round(comp_tokens / decode_window, 2)
                else:
                    meta["output_tok_per_s"] = meta["visible_stream_tok_per_s"]
            msg = {"role": "assistant", "content": "".join(content_parts)}
            if reasoning_parts:
                msg["reasoning"] = "".join(reasoning_parts)
            choice_obj = {"index": 0, "message": msg, "finish_reason": finish_reason or "stop"}
            if logprobs_content:
                choice_obj["logprobs"] = {"content": logprobs_content}
            return {"choices": [choice_obj], "usage": usage, "model": returned_model or clean.get("model")}, meta

        return self._call_with_retry(_once_stream, max_retries=max_retries)

    def models(self, timeout: float = 30.0) -> list[dict]:
        req = urllib.request.Request(self.base_url + "/v1/models", headers={"Authorization": f"Bearer {self.api_key}"}, method="GET")
        with urllib.request.urlopen(req, timeout=timeout, context=self.tls) as resp:
            return json.loads(resp.read().decode("utf-8")).get("data") or []

    def key_status(self, timeout: float = 15.0) -> dict | None:
        if not self.key_status_path:
            return None
        req = urllib.request.Request(self.base_url + self.key_status_path, headers={"Authorization": f"Bearer {self.api_key}"}, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=self.tls) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None

    def calendar(self, timeout: float = 15.0) -> dict | None:
        req = urllib.request.Request(
            self.base_url + "/admission/calendar",
            data=b"{}",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=self.tls) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            return None
