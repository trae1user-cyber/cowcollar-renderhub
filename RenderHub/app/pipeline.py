"""One cow's live pipeline on the server.

samples arrive in batches -> a gap-free rolling buffer -> the last 325-sample
window -> features -> model -> smoother -> one decision saved in the database.

The window is rolling, not chopped into blocks: the collar sends a small batch
every 2 s, and each batch makes a new decision as soon as 13 s of data exist.
Overlap is wanted here. It gives a fresh answer every 2 s.

Same feature code, model and smoothing rules as CowCollar_v3 live.py.
"""

from __future__ import annotations

import datetime as dt
import threading
from collections import deque

import numpy as np

from . import settings
from .smoothing import Smoother

MODULUS = 65536


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def battery_percent(mv: int | None) -> int | None:
    """Rough 1-cell Li-ion percent from millivolts (3.3 V = 0, 4.2 V = 100)."""
    if mv is None or mv <= 0:
        return None
    share = (float(mv) - 3300.0) / (4200.0 - 3300.0)
    return max(0, min(100, int(round(share * 100.0))))


class CowPipeline:
    def __init__(self, cow_id: str, device_id: str, predictor, store) -> None:
        self.cow_id = cow_id
        self.device_id = device_id
        self.predictor = predictor
        self.store = store
        self.smoother = Smoother()
        # Rolling window: always the newest WINDOW_SAMPLES samples.
        self._rows: deque[list[float]] = deque(maxlen=settings.WINDOW_SAMPLES)
        # Newest raw samples with their collar time (last 15 s), for the live
        # signal graphs in the phone app (same graphs as the v3 live page).
        self._recent: deque[tuple[float, list[float]]] = deque(
            maxlen=settings.SAMPLE_RATE_HZ * 15)
        self._new_since_predict = 0
        self._last_t_ms: float | None = None
        self._last_t_us: float | None = None
        self._last_seq: int | None = None
        # Sample timestamps from the collar (last 5 s) to show the real sample
        # rate, even when one batch arrives in a single burst.
        self._sample_t: deque[float] = deque()
        # Clock anchor for one POST: wall time when the batch arrived and the
        # t_ms of its last sample. A window that ended earlier in the batch is
        # back-dated by the difference, so a batch uploaded later still gets
        # its real hour in the database.
        self._anchor_t_ms: float | None = None
        self._anchor_wall: dt.datetime | None = None
        self._arrivals: deque[float] = deque()
        self.total = 0
        self.gaps = 0
        self.discarded = 0
        self.windows = 0
        self.last_seen: dt.datetime | None = None
        self.last_decision: dict | None = None
        self.predict_error = ""
        self.firmware = ""
        self.rssi: int | None = None
        self.battery_mv: int | None = None
        self._cow_saved = False
        self._lock = threading.Lock()

    def note_device(self, firmware: str | None = None, rssi: int | None = None,
                    battery_mv: int | None = None) -> None:
        """Info the collar sends next to its samples (firmware, Wi-Fi, battery)."""
        with self._lock:
            if firmware:
                self.firmware = firmware[:40]
            if rssi is not None:
                self.rssi = rssi
            if battery_mv is not None:
                self.battery_mv = battery_mv

    # -- input ----------------------------------------------------------------
    def add_many(self, rows: list[tuple[int, float, list[float]]],
                 end_t_ms: float | None = None) -> list[dict]:
        """rows: (seq, t_ms, [ax, ay, az, gx, gy, gz]). Returns new decisions.

        end_t_ms is the t_ms of the last sample the collar sent in this POST
        (defaults to the last row). It is the anchor for back-dating decisions.
        """
        from time import monotonic

        made: list[dict] = []
        if not rows:
            return made
        with self._lock:
            self._anchor_t_ms = float(rows[-1][1] if end_t_ms is None else end_t_ms)
            self._anchor_wall = _now()
            for seq, t_ms, vector in rows:
                if self._last_seq is not None:
                    delta = (seq - self._last_seq) % MODULUS
                    if delta == 0:
                        continue
                    if delta < MODULUS // 2:
                        self.gaps += delta - 1
                    elif t_ms <= (self._last_t_ms or 0) + 1000.0:
                        # Old chunk sent again after a lost 200 answer. Ignore
                        # it, so duplicate rows never enter a window.
                        self.discarded += 1
                        continue

                now_mono = monotonic()
                self._arrivals.append(now_mono)
                while self._arrivals and now_mono - self._arrivals[0] > 5.0:
                    self._arrivals.popleft()
                self.last_seen = _now()
                self.total += 1
                self._last_seq = seq

                if self._last_t_ms is not None:
                    if self._last_t_ms - t_ms > 1000.0:
                        # collar rebooted
                        self._rows.clear()
                        self._recent.clear()
                        self._new_since_predict = 0
                        self._sample_t.clear()
                        self.smoother.reset()
                        self.discarded += 1
                    elif t_ms - self._last_t_ms > settings.MAX_SAMPLE_GAP_S * 1000.0:
                        if self._rows:
                            self.discarded += 1
                        self._rows.clear()
                        self._new_since_predict = 0
                        self.smoother.reset()
                self._last_t_ms = t_ms
                self._sample_t.append(t_ms)
                while self._sample_t and self._sample_t[0] < t_ms - 5000.0:
                    self._sample_t.popleft()
                self._rows.append(list(vector))
                self._recent.append((t_ms, list(vector)))
                self._new_since_predict += 1

            # Rolling window: once 13 s are buffered, decide again after every
            # PREDICT_EVERY_SAMPLES new samples. One batch -> one decision.
            if (len(self._rows) >= settings.WINDOW_SAMPLES
                    and self._new_since_predict >= settings.PREDICT_EVERY_SAMPLES):
                block = np.array(self._rows, dtype=np.float64)
                self._new_since_predict = 0
                decision = self._decide(block)
                if decision is not None:
                    made.append(decision)

            self._save_device()
        return made

    def _save_device(self) -> None:
        """Keep the devices and cows collections up to date (best effort)."""
        try:
            if not self._cow_saved and hasattr(self.store, "ensure_cow"):
                self.store.ensure_cow(self.cow_id, self.device_id)
                self._cow_saved = True
            if hasattr(self.store, "upsert_collar_device"):
                self.store.upsert_collar_device(
                    device_id=self.device_id,
                    cow_id=self.cow_id,
                    battery=battery_percent(self.battery_mv),
                    battery_mv=self.battery_mv,
                    wifi_signal=self.rssi,
                    status="ONLINE",
                    last_seen=(self.last_seen or _now()).isoformat(timespec="seconds"),
                    firmware=self.firmware or None,
                )
        except Exception as exc:  # noqa: BLE001 - never lose samples for this
            self.predict_error = f"device save failed: {type(exc).__name__}: {exc}"

    def _decide(self, block: np.ndarray) -> dict | None:
        self.windows += 1
        if not self.predictor.ready:
            self.predict_error = self.predictor.error or "model not ready"
            return None
        try:
            smoothed = self.smoother.update(self.predictor.predict(block))
        except Exception as exc:  # noqa: BLE001 - keep serving other windows
            self.predict_error = f"{type(exc).__name__}: {exc}"
            return None
        self.predict_error = ""
        now_wall = _now()
        moment = None
        # The cloud collar sends NTP UTC time in t_us (epoch ms after /1000),
        # so a batch uploaded later still gets its real time.
        if self._last_t_ms is not None and self._last_t_ms >= 1.0e12:
            try:
                real = dt.datetime.fromtimestamp(self._last_t_ms / 1000.0, dt.timezone.utc)
            except (OverflowError, OSError, ValueError):
                real = None
            if real is not None and now_wall - dt.timedelta(days=7) <= real <= now_wall + dt.timedelta(minutes=5):
                moment = real
        if moment is None:
            # Local/home collar sends time since boot: back-date inside this batch.
            lag_s = 0.0
            if (self._anchor_t_ms is not None and self._anchor_wall is not None
                    and self._last_t_ms is not None):
                lag_s = (self._anchor_t_ms - self._last_t_ms) / 1000.0
                if lag_s < 0.0 or lag_s > 7 * 24 * 3600.0:
                    lag_s = 0.0
            moment = now_wall - dt.timedelta(seconds=lag_s)
        at = moment.isoformat(timespec="seconds")
        start = (moment - dt.timedelta(seconds=settings.WINDOW_SECONDS)).isoformat(timespec="seconds")
        model_version = (self.predictor.meta.get("version")
                         or self.predictor.meta.get("saved_at")
                         or "unknown")
        doc = {
            "cow_id": self.cow_id,
            "device_id": self.device_id,
            "at": at,
            "timestamp": at,
            "ts_start": start,
            "ts_end": at,
            "behavior": smoothed.behavior,
            "behaviour": smoothed.behavior,
            "behavior_conf": round(float(smoothed.behavior_confidence), 4),
            "confidence": round(float(smoothed.behavior_confidence), 4),
            "posture": smoothed.posture,
            "posture_conf": round(float(smoothed.posture_confidence), 4),
            "behavior_probabilities": {k: round(float(v), 4)
                                       for k, v in smoothed.behavior_probabilities.items()},
            "posture_probabilities": {k: round(float(v), 4)
                                      for k, v in smoothed.posture_probabilities.items()},
            "behavior_raw": smoothed.behavior_raw,
            "posture_raw": smoothed.posture_raw,
            "changed": bool(smoothed.changed),
            "inconsistent": bool(smoothed.inconsistent),
            "window_seconds": settings.WINDOW_SECONDS,
            "model_version": model_version,
            "model_saved_at": self.predictor.meta.get("saved_at"),
        }
        try:
            self.store.save_decision(doc)
        except Exception as exc:  # noqa: BLE001
            self.predict_error = f"save failed: {type(exc).__name__}: {exc}"
        self.last_decision = doc
        return doc

    # -- readings -------------------------------------------------------------
    def reset_smoother(self) -> None:
        with self._lock:
            self.smoother.reset()

    def recent_samples(self, seconds: float = 10.0) -> list[list[float]]:
        """Raw rows for the live graphs: [[t_ms, ax, ay, az, gx, gy, gz], ...]."""
        with self._lock:
            if not self._recent:
                return []
            last_t = self._last_t_ms if self._last_t_ms is not None else self._recent[-1][0]
            since = last_t - float(seconds) * 1000.0
            return [[round(t, 1)] + [round(float(v), 4) for v in vec]
                    for t, vec in self._recent if t >= since]

    def hz(self) -> float:
        """Collar sample rate from sample time, not from when the POST arrived."""
        if len(self._sample_t) < 2:
            return 0.0
        span = (self._sample_t[-1] - self._sample_t[0]) / 1000.0
        return 0.0 if span <= 0 else (len(self._sample_t) - 1) / span

    def device_state(self) -> dict:
        now = _now()
        silence = None if self.last_seen is None else round((now - self.last_seen).total_seconds(), 1)
        return {
            "cow_id": self.cow_id,
            "device_id": self.device_id,
            "online": silence is not None and silence <= settings.DEVICE_OFFLINE_SECONDS,
            "last_seen": self.last_seen.isoformat(timespec="seconds") if self.last_seen else None,
            "silence": silence,
            "hz": round(self.hz(), 1),
            "total": self.total,
            "gaps": self.gaps,
            "discarded": self.discarded,
            "windows": self.windows,
            "fill": round(len(self._rows) / settings.WINDOW_SAMPLES, 3),
            "have": len(self._rows),
            "need": settings.WINDOW_SAMPLES,
            "predict_error": self.predict_error,
            "firmware": self.firmware or None,
            "rssi": self.rssi,
            "battery_mv": self.battery_mv,
            "battery": battery_percent(self.battery_mv),
        }
