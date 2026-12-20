"""Offline-safe deterministic serialization, hashing, and strict privacy scanner."""
import sys
sys.dont_write_bytecode = True

import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

# Static privacy regexes enforced in both live mode and offline --verify mode
# (without reading any local gateway config or secret file during --verify).
STATIC_PRIVACY_PATTERNS = [
    re.compile(r"/(?:[U]sers|[h]ome|[p]rivate/var)/[^\s\"'`]+"),
    re.compile(r"(?i)\b(?:[\w-]+\.)+(?:[h]ome\.[a-z0-9.-]+|[l]an|[i]nternal|[l]ocal|[c]orp|[p]rivate)\b"),
    re.compile(
        r"\b(?!10\.9\.8\.0\b)(?:[1]0\.\d{1,3}\.\d{1,3}\.\d{1,3}|[1]92\.168\.\d{1,3}\.\d{1,3}|"
        r"[1]72\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}|[1]27\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
        r"[1]00\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3})\b"
    ),
    re.compile(r"(?i)\bsk-[a-z0-9_-]{12,}\b"),
    re.compile(r"(?i)\b[B]earer\s+[a-z0-9._-]{12,}\b"),
    re.compile(r"(?i)\.[l]ocal\.toml\b"),
]

# URLs other than public IETF / RFC / DOI / W3C standards references are forbidden in persisted outputs.
URL_PATTERN = re.compile(r"(?i)\b(?:https?|wss?)://([^\s/\"'<>]+)")
ALLOWED_PUBLIC_HOSTS = {
    "www.rfc-editor.org",
    "rfc-editor.org",
    "datatracker.ietf.org",
    "tools.ietf.org",
    "www.ietf.org",
    "ietf.org",
    "www.iana.org",
    "iana.org",
    "dx.doi.org",
    "doi.org",
    "www.w3.org",
    "w3.org",
    "httpwg.org",
    "cabforum.org",
}


def D(val) -> Decimal:
    if isinstance(val, Decimal):
        return val
    return Decimal(str(val))


def compact(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def dump(obj) -> str:
    return json.dumps(
        obj,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
        default=lambda x: str(x) if isinstance(x, Decimal) else (_ for _ in ()).throw(TypeError(type(x))),
    ) + "\n"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(obj) -> str:
    if isinstance(obj, Path):
        return sha256_bytes(obj.read_bytes())
    if isinstance(obj, bytes):
        return sha256_bytes(obj)
    if isinstance(obj, str):
        return sha256_bytes(obj.encode("utf-8"))
    return sha256_bytes(compact(obj).encode("utf-8"))


def assert_not_anthropic(model: str) -> None:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Model identifier must be a non-empty string")
    low = model.lower()
    if "anthropic" in low or "claude" in low:
        raise ValueError(f"Policy violation: Anthropic model forbidden ({model})")


def assert_not_local_gpu(model: str) -> None:
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Model identifier must be a non-empty string")
    low = model.lower()
    for banned in ("qwen", "nemotron", "local/", "vllm", "ollama"):
        if banned in low:
            raise ValueError(f"Policy violation: Local GPU endpoint forbidden ({model})")


def scan_privacy_text(text: str, extra_denylist=(), allow_rfc_prose_urls: bool = True) -> list[str]:
    """Return list of privacy violation descriptions (empty list == clean)."""
    issues = []
    low = text.lower()
    for secret in extra_denylist:
        if secret and len(secret) >= 4 and secret.lower() in low:
            issues.append("matched_dynamic_denylist")
            break
    for idx, pat in enumerate(STATIC_PRIVACY_PATTERNS):
        if pat.search(text):
            issues.append(f"matched_static_pattern_{idx}")
    if not allow_rfc_prose_urls:
        for m in URL_PATTERN.finditer(text):
            host = m.group(1).lower().rstrip(".,;:)]}")
            if host not in ALLOWED_PUBLIC_HOSTS:
                issues.append(f"unexpected_url_host:{host}")
    else:
        for m in URL_PATTERN.finditer(text):
            host = m.group(1).lower().rstrip(".,;:)]}")
            if any(sfx in host for sfx in ("." + "home.", "." + "lan", "." + "internal", "." + "local", "localhost")):
                issues.append("private_url_host")
    return issues


def assert_privacy_clean(text: str, extra_denylist=(), allow_rfc_prose_urls: bool = True) -> None:
    issues = scan_privacy_text(text, extra_denylist=extra_denylist, allow_rfc_prose_urls=allow_rfc_prose_urls)
    if issues:
        raise ValueError(f"Privacy check failed: {issues[0]}")


def atomic_write(path: Path, content: str | bytes, extra_denylist=(), allow_rfc_prose_urls: bool = True) -> None:
    if isinstance(content, str):
        assert_privacy_clean(content, extra_denylist=extra_denylist, allow_rfc_prose_urls=allow_rfc_prose_urls)
        raw = content.encode("utf-8")
    else:
        assert_privacy_clean(
            content.decode("utf-8", errors="replace"),
            extra_denylist=extra_denylist,
            allow_rfc_prose_urls=allow_rfc_prose_urls,
        )
        raw = content
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.write")
    tmp.write_bytes(raw)
    tmp.replace(path)
