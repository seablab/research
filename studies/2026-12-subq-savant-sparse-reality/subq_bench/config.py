"""Runtime configuration loader.

Reads private local gateway settings from gitignored `.local.toml` when present,
or falls back to standard environment variables (`SUBQ_BASE_URL`, `SUBQ_API_KEY`,
`SUBQ_CA_FILE`) for public standalone reproduction.
"""
from dataclasses import dataclass
import os
import tomllib


@dataclass(frozen=True)
class RuntimeConfig:
    base_url: str
    api_key: str
    ca_file: str | None = None
    run_header: str | None = None
    key_status_path: str | None = None
    max_additional_usd: float = 48.0
    study1_cap_usd: float = 24.0
    study2_cap_usd: float = 24.0
    pre_booking_buffer_seconds: int = 180
    min_window_seconds: int = 300


def load_config(repo_root=None) -> RuntimeConfig:
    root = repo_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local_path = os.path.join(root, ".local.toml")
    if os.path.exists(local_path):
        with open(local_path, "rb") as f:
            raw = tomllib.load(f)
        gw = raw["gateway"]
        with open(os.path.expanduser(gw["key_file"]), "r", encoding="utf-8") as kf:
            key = kf.read().strip()
        ca = os.path.expanduser(gw["ca_file"]) if gw.get("ca_file") else None
        budget = raw.get("budget") or {}
        gcal = raw.get("gpu_calendar") or {}
        return RuntimeConfig(
            base_url=gw["url"].rstrip("/"),
            api_key=key,
            ca_file=ca,
            run_header=gw.get("run_header"),
            key_status_path=gw.get("key_status_path"),
            max_additional_usd=float(budget.get("max_additional_usd", 48.0)),
            study1_cap_usd=float(budget.get("study1_cap_usd", 24.0)),
            study2_cap_usd=float(budget.get("study2_cap_usd", 24.0)),
            pre_booking_buffer_seconds=int(gcal.get("pre_booking_buffer_seconds", 180)),
            min_window_seconds=int(gcal.get("min_window_seconds", 300)),
        )

    base_url = os.environ.get("SUBQ_BASE_URL", "https://api.subq.ai").rstrip("/")
    api_key = os.environ.get("SUBQ_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("No .local.toml found and SUBQ_API_KEY is not set.")
    return RuntimeConfig(
        base_url=base_url,
        api_key=api_key,
        ca_file=os.environ.get("SUBQ_CA_FILE") or None,
        run_header=os.environ.get("SUBQ_RUN_HEADER") or None,
    )
