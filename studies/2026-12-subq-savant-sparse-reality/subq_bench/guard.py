"""Spend-cap and shared-GPU calendar guards."""
from datetime import datetime, timezone
import threading


class BudgetExceededError(RuntimeError):
    pass


class GpuUnavailableError(RuntimeError):
    pass


def _parse_iso(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


class BudgetGuard:
    """Tracks live settled spend from the gateway + local in-flight estimates against a hard USD cap."""

    def __init__(self, client, cap_usd: float, baseline_spend_usd: float | None = None):
        self.client = client
        self.cap_usd = float(cap_usd)
        self._lock = threading.Lock()
        self.estimated_delta_usd = 0.0
        if baseline_spend_usd is not None:
            self.baseline_spend_usd = float(baseline_spend_usd)
        else:
            st = client.key_status()
            self.baseline_spend_usd = float(st["spend_usd"]) if (st and st.get("spend_usd") is not None) else 0.0
        self.last_live_spend_usd = self.baseline_spend_usd

    def refresh_live_spend(self) -> float:
        st = self.client.key_status()
        if st and st.get("spend_usd") is not None:
            with self._lock:
                self.last_live_spend_usd = float(st["spend_usd"])
                return self.last_live_spend_usd - self.baseline_spend_usd
        with self._lock:
            return self.estimated_delta_usd

    def add_estimate(self, usd: float) -> float:
        with self._lock:
            self.estimated_delta_usd += max(0.0, float(usd))
            return max(self.estimated_delta_usd, self.last_live_spend_usd - self.baseline_spend_usd)

    def check(self, projected_next_usd: float = 0.0, refresh: bool = False) -> float:
        if refresh:
            self.refresh_live_spend()
        with self._lock:
            live_delta = max(0.0, self.last_live_spend_usd - self.baseline_spend_usd)
            used = max(live_delta, self.estimated_delta_usd)
        if used + max(0.0, float(projected_next_usd)) > self.cap_usd:
            raise BudgetExceededError(
                f"Spend cap reached: used=${used:.4f} + projected=${projected_next_usd:.4f} > cap=${self.cap_usd:.2f}"
            )
        return used


class GpuCalendarGuard:
    """Checks the shared GPU admission calendar and live model state before any local GPU request."""

    def __init__(self, client, pre_booking_buffer_seconds: int = 180):
        self.client = client
        self.pre_booking_buffer_seconds = int(pre_booking_buffer_seconds)
        self._lock = threading.Lock()
        self._cal_cache = None
        self._cal_ts = 0.0
        self._models_cache = None
        self._models_ts = 0.0

    def check_calendar_snapshot(self, cal: dict | None, models: list[dict] | None, target_model: str) -> dict:
        """Pure decision function (easily unit-tested with failing controls)."""
        if cal is None:
            return {"ok": False, "reason": "calendar_unavailable", "window_seconds": 0}
        now = _parse_iso(cal["now"])
        other_active = cal.get("other_active_requests")
        if isinstance(other_active, int) and other_active > 0:
            return {"ok": False, "reason": f"other_active_requests={other_active}", "window_seconds": 0}

        next_foreign_start = None
        for item in cal.get("items") or []:
            if item.get("mine"):
                continue
            start = _parse_iso(item["start"])
            end = _parse_iso(item["end"])
            if start <= now < end:
                remaining = int((end - now).total_seconds())
                return {
                    "ok": False,
                    "reason": f"foreign_booking_active:{item.get('model')} (ends in {remaining}s)",
                    "window_seconds": 0,
                    "busy_until": item["end"],
                }
            if start > now:
                if next_foreign_start is None or start < next_foreign_start:
                    next_foreign_start = start

        window_s = int((next_foreign_start - now).total_seconds()) if next_foreign_start else 86400
        if window_s <= self.pre_booking_buffer_seconds:
            return {
                "ok": False,
                "reason": f"foreign_booking_imminent (starts in {window_s}s <= buffer {self.pre_booking_buffer_seconds}s)",
                "window_seconds": window_s,
            }

        if models is not None:
            found = None
            for m in models:
                if m.get("id") == target_model:
                    found = m
                    break
            if found is None:
                return {"ok": False, "reason": f"model_not_listed:{target_model}", "window_seconds": window_s}
            state = None
            for v in found.values():
                if isinstance(v, dict) and "state" in v:
                    state = str(v["state"]).lower()
                    break
            if state and state not in ("running", "loaded", "ready"):
                return {"ok": False, "reason": f"local_model_state={state}", "window_seconds": window_s}

        return {"ok": True, "reason": "gpu_window_open", "window_seconds": window_s}

    def check_live(self, target_model: str) -> dict:
        import time
        now_m = time.monotonic()
        with self._lock:
            if self._cal_cache is None or (now_m - self._cal_ts) >= 10.0:
                self._cal_cache = self.client.calendar()
                self._cal_ts = now_m
            if self._models_cache is None or (now_m - self._models_ts) >= 45.0:
                self._models_cache = self.client.models()
                self._models_ts = now_m
            cal, models = self._cal_cache, self._models_cache
        return self.check_calendar_snapshot(cal, models, target_model)

    def ensure_available(self, target_model: str) -> dict:
        status = self.check_live(target_model)
        if not status["ok"]:
            raise GpuUnavailableError(status["reason"])
        return status
